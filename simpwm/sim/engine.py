"""Rule engine: scene state s_t -> s_{t+1} given the next robot state.

RuleEngine only uses the effector keypoints of the embodiment (tcp and the two pads of a parallel gripper) and the
object point sets, never object categories:
  grasp    the effector closes and >= min_pts object points lie between the pads -> the points follow the effector
  release  the effector opens -> the object becomes free
  gravity  free, unpinned objects fall (g = 9.81) onto a height map of the static scene and the other objects
  soft     a held soft object (cloth, cable) hangs from the jaws, or slides as a sheet when the jaws are low
  contact  per-object contact strength each frame (1 = held, (0, 0.5] = touching), exported as a proxy channel

Any engine with the same constructor and `step` can replace it (pipeline.generate's engine_cls).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from simpwm import config
from simpwm.core.state import State
from simpwm.sim import scale as sc

G = 9.81
SOFT_HALF_WIDTH = 0.12  # lateral extent (m) of a draped object along the pad axis
SOFT_SLIDE = 0.04  # jaws below this height (m) above the support: a held cloth slides as a sheet


class HeightMap:
    """Max-height grid (cell metres) over the xy plane of the static support points, plus moving objects on demand."""

    def __init__(self, pts, cell=0.01, reach=2.5):
        self.cell = cell
        # only the robot's surroundings matter; a bad depth scale can scatter support points tens of metres away and
        # the grid would then need hundreds of GB
        near = np.abs(pts[:, :2]).max(1) <= reach
        pts = pts[near] if near.any() else np.zeros((1, 3))
        self.lo = pts[:, :2].min(0) - 0.5
        ij = ((pts[:, :2] - self.lo) / cell).astype(int)
        self.shape = tuple(ij.max(0) + 2 + int(1.0 / cell))
        self.h = np.full(self.shape, -np.inf)
        np.maximum.at(self.h, (ij[:, 0], ij[:, 1]), pts[:, 2])
        self.base = self.h.copy()

    def query(self, xy):
        ij = np.clip(((xy - self.lo) / self.cell).astype(int), 0, np.array(self.shape) - 1)
        return self.h[ij[:, 0], ij[:, 1]]

    def with_points(self, pts):
        """A copy of the static map with the points `pts` (N, 3) added."""
        hm = HeightMap.__new__(HeightMap)
        hm.cell, hm.lo, hm.shape, hm.base = self.cell, self.lo, self.shape, self.base
        hm.h = self.base.copy()
        if len(pts):
            ij = np.clip(((pts[:, :2] - self.lo) / self.cell).astype(int), 0, np.array(self.shape) - 1)
            np.maximum.at(hm.h, (ij[:, 0], ij[:, 1]), pts[:, 2])
        return hm


def grasp_region(pts, kp, margin=0.012, depth=0.03):
    """Points between the pads: along the pad axis (with a margin) and within `depth` of it."""
    a, b = kp["pad_l"], kp["pad_r"]
    ab = b - a
    L = np.linalg.norm(ab) + 1e-9
    s = (pts - a) @ ab / L
    perp = np.linalg.norm((pts - a) - s[:, None] * ab[None] / L, axis=1)
    return (s > -margin) & (s < L + margin) & (perp < depth)


def grasp_key(pts, kp, o, margin=0.012, depth=0.03, max_open=0.10):
    """RuleEngine's grasp test for one object: (fits between the open jaws, number of points between the pads)."""
    ab = kp["pad_r"] - kp["pad_l"]
    ab = ab / (np.linalg.norm(ab) + 1e-9)
    n_in = int(grasp_region(pts, kp, margin, depth).sum())
    # local width across the jaws, measured on the part of the object near the grasp point
    rel = pts - o
    near = np.linalg.norm(rel - (rel @ ab)[:, None] * ab[None], axis=1) < 0.03
    span = np.ptp(pts[near] @ ab) if near.sum() >= sc.cnt(3) else np.inf
    # a preference, not a filter, so no tolerance: a cloth measuring just over the opening must not beat the one that
    # has the most points between the jaws
    return (bool(span <= max_open), n_in)


# config.cfg.jaw_inside: the jaw volume of the parallel gripper, in the effector frame of effector_frame (x = pad axis,
# z = towards the fingertips, y = across the pads' width), relative to the pad keypoints (the pads' inner contact
# surfaces; Robotiq 2F-85 pads: half-width 1.1 cm, half-length 1.9 cm along z). A point is inside the jaws iff it lies
# strictly between the two pad surfaces (inside the current opening), within the pad width (+ JAW_Y_MARGIN) and, along
# the approach axis, from JAW_TIP beyond the pad centres (fingertips) back to JAW_PALM behind them (towards the palm).
JAW_HALF_W, JAW_Y_MARGIN = 0.011, 0.005
JAW_TIP, JAW_PALM = 0.019 + 0.005, 0.019 + 0.025


def jaw_inside(pts, kp, o, R):
    """(N,) bool: points inside the jaw volume, and their approach coordinate z (effector frame)."""
    p = (pts - o) @ R
    pl, pr = (kp["pad_l"] - o) @ R, (kp["pad_r"] - o) @ R
    lo, hi = min(pl[0], pr[0]), max(pl[0], pr[0])
    zc = 0.5 * (pl[2] + pr[2])
    ins = ((p[:, 0] > lo) & (p[:, 0] < hi) & (np.abs(p[:, 1]) < JAW_HALF_W + JAW_Y_MARGIN)
           & (p[:, 2] < zc + JAW_TIP) & (p[:, 2] > zc - JAW_PALM))
    return ins, p[:, 2]


def jaw_pick(objs, kp, o, R, min_pts):
    """Grasp choice with config.cfg.jaw_inside: among the objects with >= min_pts points inside the jaw volume, the
    topmost one along the approach (smallest median approach coordinate of its inside points: nearest the palm, i.e.
    on top of a stack); ties by more points inside. Returns (object or None, {object id: (n inside, median z)})."""
    cand, info = [], {}
    for ob in objs:
        ins, z = jaw_inside(ob.pts, kp, o, R)
        n = int(ins.sum())
        if n:
            info[ob.id] = (n, float(np.median(z[ins])))
        if n >= min_pts:
            cand.append((float(np.median(z[ins])), -n, ob.id, ob))
    return (min(cand, key=lambda c: c[:3])[3] if cand else None), info


# config.cfg.carry_children: a free object is carried with the grasped (rigid) parent if its lowest points rest on the
# parent: >= CHILD_FRAC of its bottom CHILD_BOTTOM fraction (by height) lie within CHILD_DIST of the parent's points,
# and it is not below the parent (its median height is above the parent's lowest point + 1 cm: a support under the
# grasped object is never a child). Carried objects are not "held" (contact CARRIED_CONTACT < 1).
CHILD_DIST, CHILD_BOTTOM, CHILD_FRAC, CARRIED_CONTACT = 0.015, 0.2, 0.3, 0.99


def carried_children(parent, objs, plane=None):
    """Free objects resting on `parent` (see above). With the support plane given, an object whose lowest points are
    within 1 cm of the support is not carried: it stands on the table next to the parent."""
    from scipy.spatial import cKDTree

    tree, out = None, []
    zmin = parent.pts[:, 2].min()
    for ob in objs:
        if ob is parent or ob.attached or len(ob.pts) == 0:
            continue
        if np.median(ob.pts[:, 2]) <= zmin + 0.01:
            continue
        lo = ob.pts[ob.pts[:, 2] <= np.quantile(ob.pts[:, 2], CHILD_BOTTOM)]
        if plane is not None and np.median(lo @ np.asarray(plane[:3]) + plane[3]) <= 0.01:
            continue
        if tree is None:
            tree = cKDTree(parent.pts)
        d, _ = tree.query(lo, distance_upper_bound=CHILD_DIST)
        if np.mean(np.isfinite(d)) >= CHILD_FRAC:
            out.append(ob)
    return out


def effector_frame(emb):
    """Effector frame (origin, R, keypoints): origin at the tcp keypoint, x along the pad axis, z the tcp site's z
    axis made orthogonal to it."""
    kp = emb.keypoints()
    o = kp["tcp"]
    x = kp["pad_r"] - kp["pad_l"]
    x /= np.linalg.norm(x) + 1e-9
    _, Rs = emb.site_pose(emb.cfg["keypoints"]["tcp"]["site"])
    z = Rs[:, 2] - x * (Rs[:, 2] @ x)
    z /= np.linalg.norm(z) + 1e-9
    return o, np.stack([x, np.cross(z, x), z], 1), kp


def _drape_coords(pts, o, R):
    """At the grasp of a soft object: per point (offset along the pad axis, length of material to the jaws)."""
    e = (pts - o) @ R
    x = np.clip(e[:, 0], -SOFT_HALF_WIDTH, SOFT_HALF_WIDTH)
    return np.stack([x, np.hypot(np.linalg.norm(e[:, 1:], axis=1), e[:, 0] - x)], 1)


def _drape(ob, o, R, plane):
    """A held soft object hangs from the jaws: a point with material length r to the jaws hangs r below them if the
    jaws are at least r above the support, else it hangs down to the support and the rest lies on it, where it is
    dragged towards the jaws only once taut (a rope on a table)."""
    n, d = plane[:3], plane[3]
    H_tcp = max(float(o @ n + d), 0.0)
    x, r = ob.drape[:, 0], ob.drape[:, 1]
    top = o + x[:, None] * R[:, 0][None]
    top_h = top @ n + d
    top = top + np.maximum(-top_h, 0.0)[:, None] * n[None]
    H = np.maximum(top_h, 0.0)
    pts = top - np.minimum(r, H)[:, None] * n[None]
    lie = r > H
    if lie.any():
        foot = top[lie] - H[lie, None] * n[None]
        q = ob.pts[lie] - foot
        q -= (q @ n)[:, None] * n[None]
        if H_tcp < SOFT_SLIDE:
            # jaws (nearly) on the support: the cloth is dragged as a sheet (wiping, sliding), every lying point moves
            # with the jaws in the support plane
            mv = o - ob.drape_o
            mv -= (mv @ n) * n
            pts[lie] = ob.pts[lie] + mv
            below = -(pts[lie] @ n + d)
            pts[lie] = pts[lie] + np.maximum(below, 0.0)[:, None] * n[None]
        else:
            L = r[lie] - H[lie]
            dist = np.linalg.norm(q, axis=1) + 1e-9
            pts[lie] = foot + q * np.minimum(1.0, L / dist)[:, None]
    ob.drape_o = o.copy()
    ob.pts = pts


class RuleEngine:
    """close_thr / open_drop: closure above which the gripper is closing / drop from its maximum that counts as
    opening; min_pts, margin, depth: grasp test (grasp_region); max_open: jaw opening (m) for grasp_key."""

    def __init__(self, emb, background, dt, close_thr=0.12, open_drop=0.12, min_pts=6, margin=0.012, depth=0.03,
                 max_open=None):
        self.emb, self.bg, self.dt = emb, background, dt
        self.close_thr, self.open_drop, self.min_pts = close_thr, open_drop, sc.cnt(min_pts)  # points: sim/scale.py
        self.margin, self.depth = margin, depth
        self.hm = HeightMap(background.support_pts)
        self.max_open = max_open if max_open is not None else emb.cfg.get("max_open_m", 0.10)
        self.max_grip = 0.0
        self._g_eff = 0.0
        self._attach_grip = 0.0
        self._open_zero_steps = 0
        self._full_shut_steps = 0
        self._fast_open_steps = 0
        self._stall_steps = 0
        self._prev_grip = 0.0
        self._in_open = False
        self._open_min = 0.0
        self.no_grasp_steps = frozenset()  # steps of empty closures (refine.empty_closure_steps): no grasp there

    def step(self, st: State, arm_q, grip):
        emb = self.emb
        emb.set_state(arm_q, grip)
        o, R, kp = effector_frame(emb)
        # Physical opening dynamics: measured grip_obs already reflects Robotiq actuator lag (no extra software lag);
        # commanded grip_cmd leads the physical jaws by ~0.15s (~2 frames at 15 Hz).
        if grip < self.close_thr:
            self._open_zero_steps += 1
        else:
            self._open_zero_steps = 0
        if grip >= 0.989:
            self._full_shut_steps += 1
        else:
            self._full_shut_steps = 0
        if grip >= self._g_eff or config.cfg.empty_closures:
            self._g_eff = float(grip)
        elif self._open_zero_steps >= 2:
            self._g_eff = float(grip)
        else:
            alpha = min(1.0, self.dt / 0.15)
            self._g_eff = self._g_eff + alpha * (float(grip) - self._g_eff)
        closing = grip > self.close_thr
        if not closing:
            self._in_open = False
            self.max_grip = grip
            opening = True
        elif self._in_open:
            if grip > self._open_min + 0.03:
                # Re-closing after a partial release: reset peak so wider objects can be grasped.
                self._in_open = False
                self.max_grip = grip
                opening = False
            else:
                self._open_min = min(self._open_min, grip)
                opening = True
        else:
            self.max_grip = max(self.max_grip, grip)
            opening = grip < self.max_grip - self.open_drop
            if opening:
                self._in_open = True
                self._open_min = grip
        any_attached = any(x.attached for x in st.objects)
        flush_shut_now = config.cfg.empty_closures and (self._full_shut_steps >= 2)
        if any_attached:
            self._attach_grip = max(self._attach_grip, float(grip))
            # Release once effective closure drops below wide-open threshold (<0.30 / attach_grip-0.18), 2 zero
            # frames, OR fast continuous opening ramp (>0.06/frame for >=2 frames in measured mode -> crisp release!).
            if float(grip) < self._prev_grip - 0.06:
                self._fast_open_steps += 1
            else:
                self._fast_open_steps = 0
            rel_thr = max(self.close_thr, min(0.30, self._attach_grip - 0.18))
            soft_held = any(x.soft for x in st.objects if x.attached)
            flush_shut = config.cfg.empty_closures and (self._full_shut_steps >= (3 if soft_held else 2))
            fast_open = config.cfg.empty_closures and (self._fast_open_steps >= 2) and (float(grip) < self._attach_grip - 0.12)
            release = ((self._g_eff < rel_thr) or (self._open_zero_steps >= 2)
                       or (st.t + 1 in self.no_grasp_steps) or flush_shut or fast_open)
        else:
            self._fast_open_steps = 0
            release = False
        # Require jaws to have closed enough to actually pinch (grip >= 0.28, or stalled >= 2 frames above close_thr
        # for wide objects) so descending open jaws at grip=0.15 never snag passing neighboring objects.
        if closing and not opening and abs(float(grip) - self._prev_grip) < 0.015:
            self._stall_steps += 1
        else:
            self._stall_steps = 0
        self._prev_grip = float(grip)
        pinch_ready = (grip >= 0.28) or (self._stall_steps >= 2)
        contacts = {}
        # at most one primary grasp per step: objects fitting between the open jaws are preferred; a wider one
        # (cloth or lid edge) is pinched. Priority-2 rim/edge fallback catches cup rims / minor depth offsets once
        # jaws are clearly closed (grip >= 0.35).
        grab = None
        can_grasp = (closing and not opening and pinch_ready and not flush_shut_now
                     and st.t + 1 not in self.no_grasp_steps and not any_attached)
        # Only objects already active at this step can be grasped (late-discovered objects use `active_from`).
        eligible = [ob for ob in st.objects if st.t + 1 >= getattr(ob, "active_from", 0)]
        if can_grasp and config.cfg.jaw_inside:
            grab, _ = jaw_pick(eligible, kp, o, R, self.min_pts)
        elif can_grasp:
            best = (False, 0)
            for ob in eligible:
                key = grasp_key(ob.pts, kp, o, self.margin, self.depth, self.max_open)
                if key[1] >= self.min_pts and key > best:
                    grab, best = ob, key
            if grab is None and grip >= 0.35:
                m_rim = 0.018 if config.cfg.empty_closures else 0.015
                d_rim = 0.042 if config.cfg.empty_closures else 0.036
                for ob in eligible:
                    key = grasp_key(ob.pts, kp, o, max(self.margin, m_rim), max(self.depth, d_rim), self.max_open)
                    if key[1] >= self.min_pts and key > best:
                        grab, best = ob, key
        # If the grasped object was over-segmented into adjacent touching pieces inside/near the jaws, carry those
        # touching fragments together as one rigid grasp (include temporarily snap-pinned objects; exclude huge slabs).
        co_grab = set()
        if grab is not None and not (grab.soft and config.cfg.soft_objects):
            gtree = cKDTree(grab.pts)
            for ob2 in st.objects:
                if ob2 is grab or ob2.attached or not len(ob2.pts):
                    continue
                if np.ptp(ob2.pts, 0).max() > 0.28:
                    continue
                if float(gtree.query(ob2.pts)[0].min()) < 0.022:
                    if (grasp_key(ob2.pts, kp, o, max(self.margin, 0.025), max(self.depth, 0.050), self.max_open)[1] >= self.min_pts
                            or float(np.linalg.norm(ob2.pts - kp["tcp"], axis=1).min()) < 0.045):
                        co_grab.add(ob2.id)
        for ob in st.objects:
            if ob.attached:
                if release:
                    ob.attached, ob.T_rel = False, None
                    ob.carried = False
                    ob.vel = np.zeros(3)
                elif ob.drape is not None:
                    _drape(ob, o, R, self.bg.plane)
                    contacts[ob.id] = 1.0
                    continue
                else:
                    ob.pts = ob.T_rel @ R.T + o
                    contacts[ob.id] = CARRIED_CONTACT if ob.carried else 1.0
                    continue
            if ob is grab:
                ob.attached, ob.pinned = True, False
                self._attach_grip = float(grip)
                ob.T_rel = (ob.pts - o) @ R  # points in the effector frame
                if ob.soft and config.cfg.soft_objects:
                    ob.drape = _drape_coords(ob.pts, o, R)
                    ob.drape_o = o.copy()
                else:
                    for ob2 in st.objects:
                        if ob2.id in co_grab:
                            ob2.attached, ob2.pinned, ob2.carried = True, False, True
                            ob2.T_rel = (ob2.pts - o) @ R
                            contacts[ob2.id] = CARRIED_CONTACT
                    if config.cfg.carry_children:  # what rests on / in the grasped object moves with it
                        for ch in carried_children(ob, st.objects, self.bg.plane):
                            ch.attached, ch.pinned, ch.carried = True, False, True
                            ch.T_rel = (ch.pts - o) @ R
                            contacts[ch.id] = CARRIED_CONTACT
                contacts[ob.id] = 1.0
                continue
            # proximity contact (touch without grasp)
            if not len(ob.pts):
                continue
            dmin = min(np.linalg.norm(ob.pts - kp[k], axis=1).min() for k in ("pad_l", "pad_r", "tcp"))
            if dmin < 0.02:
                contacts[ob.id] = float(np.clip(1 - dmin / 0.02, 0, 1)) * 0.5
        # gravity for free objects, resting on the scene and the other objects
        for ob in st.objects:
            if ob.attached or ob.pinned or not len(ob.pts):
                continue
            others = [x.pts for x in st.objects if x is not ob and not x.attached and len(x.pts)]
            hm = self.hm.with_points(np.concatenate(others)) if others else self.hm
            n, d = self.bg.plane[:3], self.bg.plane[3]
            plane_z = -(ob.pts[:, :2] @ n[:2] + d) / max(n[2], 1e-6)
            if ob.drape is not None:  # a released soft object: every point falls on its own and settles where it lands
                # cells without support (-inf) fall back to the support plane: a point beside the table must not fall
                # forever
                h_q = hm.query(ob.pts[:, :2])
                h_q = np.where(h_q > ob.pts[:, 2] + 0.03, -np.inf, h_q)
                floor = np.maximum(h_q, plane_z)
                gap = np.maximum(ob.pts[:, 2] - floor, 0.0)
                if (gap > 0.004).any():
                    ob.vel[2] -= G * self.dt
                    ob.pts[:, 2] -= np.minimum(-ob.vel[2] * self.dt, gap)
                else:
                    ob.vel[:] = 0
                continue
            h_q = hm.query(ob.pts[:, :2])
            # Ignore overhanging static/object geometry strictly above this object (>3 cm) and fall back to the
            # support plane so objects released under shelves/faucets fall cleanly instead of teleporting upward.
            h_q = np.where(h_q > ob.pts[:, 2] + 0.03, -np.inf, h_q)
            floor = np.maximum(h_q, np.where(plane_z <= ob.pts[:, 2] + 0.03, plane_z, -np.inf))
            if not np.isfinite(floor).any():
                ob.vel[:] = 0
                continue
            gap = float((ob.pts[:, 2] - floor).min())
            if gap > 0.004 or ob.vel[2] < 0:
                ob.vel[2] -= G * self.dt
                dz = max(ob.vel[2] * self.dt, -gap)
                if dz > 0.015:
                    dz = 0.0
                ob.pts = ob.pts + np.array([0, 0, dz])
                if dz >= -gap - 1e-9:
                    ob.vel[:] = 0
        return State(t=st.t + 1, arm_q=np.asarray(arm_q), grip=float(grip), objects=st.objects, contacts=contacts)
