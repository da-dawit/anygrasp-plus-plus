"""Aim a detector grasp at a target point (the visible center on the first try, the CoM belief later).

A grasp keeps its orientation but slides sideways so its closing axis passes over the target, which makes the
lever arm about the target zero. Then, from the cloud only: re-seat it on the local top surface, measure the
opening it needs, check the fingers and the whole hand (swept along the approach) for collisions, and check that
there is something between the fingers.
"""
import numpy as np

from . import physics as P
from . import robot as RB
from . import scene as S

FINGER_W, FINGER_L = 0.01, 0.06          # graspnet's model-free collision geometry, same as the detector's check
APPROACH_DIST, VOXEL = 0.05, 0.01
COLL_HITS = 3                            # occupied 1 cm voxels in the finger/palm region that count as a collision
HAND_HALF_W, HAND_HALF_T, HAND_H = 0.102, 0.032, 0.066   # Panda hand body behind the finger base [m]
PRE = 0.10                               # approach stand-off, as in run_b0 [m]
SWEEP_VOXEL, SWEEP_HITS = 0.005, 80      # hand sweep: this many occupied 5 mm voxels counts as blocked
# thresholds set on B0's 270 logged development grasps: successes stay at 0-2 collision voxels and <= 70 sweep
# voxels, blocked approaches reach 6-12 and 100+
MARGIN = 0.02                            # opening = measured thickness + margin [m]
MAX_THICK = RB.MAX_OPEN - 0.01           # thicker than this at the grasp: doesn't fit [m]
GAP = 0.01                               # a gap this wide along the closing axis separates two parts [m]
MIN_INNER = 10                           # fewer cloud points between the fingers: it would close on air
TIP_CLEAR = 0.003                        # fingertip corners stay this far above the table [m]
MIN_DEPTH = 0.01                         # shallowest grasp kept after lowering it onto a thin part [m]
MAX_MOVE = 0.04                          # slide a grasp at most this far from where the detector put it [m]
SAME_PART = 0.01                         # and only onto a section within this of the original thickness [m]
# first development run: moves up to 10 cm onto any section gave 58% success at |d| < 1 cm vs 84% unmoved


def voxel_down(pts, v):
    """First point of every occupied voxel, in voxel order. The three voxel indices are packed into one integer that
    sorts the same way, which is several times faster than a unique over rows and gives the same points."""
    k = np.floor(pts / v).astype(np.int64)
    if not len(k):
        return pts[:0]
    k -= k.min(axis=0)
    if k.max() >= 1 << 21:
        _, idx = np.unique(k, axis=0, return_index=True)
    else:
        _, idx = np.unique((k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2], return_index=True)
    return pts[idx]



_SCENE = {}


def scene_down(pts, v):
    """voxel_down of an image's scene cloud, which every object of the image checks its grasps against. The result
    for the last cloud is kept per voxel size, keyed by the array itself (held here, so a new cloud can't match)."""
    last = _SCENE.get(v)
    if last is None or last[0] is not pts:
        _SCENE[v] = last = (pts, voxel_down(pts, v))
    return last[1]

def top_z(obj_pts, center, c_h, n_h, half_w):
    """Highest cloud point in the footprint of the closed fingers around `center` (horizontal)."""
    rel = obj_pts[:, :2] - center[:2]
    sel = (np.abs(rel @ c_h) < half_w) & (np.abs(rel @ n_h) < RB.PAD_HALF)
    return float(obj_pts[sel, 2].max()) if sel.any() else None


def thickness(obj_pts, R, t, depth, height):
    """Thickness of the part between the fingers, along the closing axis, from the cloud. Only the connected run
    of points around the grasp center counts, so a neighboring part of the same object doesn't make it look
    thicker. Returns (thickness, offset of its middle along the closing axis, points in it)."""
    q = (obj_pts - t) @ R
    sel = (np.abs(q[:, 2]) < max(height, 2 * RB.PAD_HALF) / 2) & (q[:, 0] > depth - FINGER_L) & (q[:, 0] < depth) \
        & (np.abs(q[:, 1]) < RB.MAX_OPEN)
    y = np.sort(q[sel, 1])
    if len(y) < MIN_INNER:
        return None, 0.0, len(y)
    k = int(np.argmin(np.abs(y)))
    lo = hi = k
    while lo > 0 and y[lo] - y[lo - 1] < GAP:
        lo -= 1
    while hi < len(y) - 1 and y[hi + 1] - y[hi] < GAP:
        hi += 1
    return float(y[hi] - y[lo]), float((y[hi] + y[lo]) / 2), hi - lo + 1


def finger_collision(cloud_vox, R, t, width, height, depth):
    """Fingers, palm bottom and 5 cm of approach, as in graspnet's ModelFreeCollisionDetector, but with a voxel
    count threshold instead of its volume ratio (which rejects grasps with 2 stray points)."""
    q = (cloud_vox - t) @ R
    h = np.abs(q[:, 2]) < height / 2
    along = (q[:, 0] > depth - FINGER_L) & (q[:, 0] < depth)
    across = np.abs(q[:, 1]) < width / 2 + FINGER_W
    side = across & (np.abs(q[:, 1]) > width / 2)
    base = depth - FINGER_L
    bottom = across & (q[:, 0] <= base) & (q[:, 0] > base - FINGER_W)
    shift = across & (q[:, 0] <= base - FINGER_W) & (q[:, 0] > base - FINGER_W - APPROACH_DIST)
    return int((h & ((along & side) | bottom | shift)).sum()) >= COLL_HITS


def hand_sweep_hits(cloud_fine, R, t, width, height, depth, pre=PRE):
    """M1: occupied voxels the hand passes through on the way in from the pre-grasp (body and open fingers)."""
    q = (cloud_fine - t) @ R
    base = depth - FINGER_L
    body = (q[:, 0] <= base) & (q[:, 0] > base - HAND_H - pre) & (np.abs(q[:, 1]) < HAND_HALF_W) \
        & (np.abs(q[:, 2]) < HAND_HALF_T)
    fingers = (q[:, 0] <= base) & (q[:, 0] > base - pre) & (np.abs(q[:, 1]) > width / 2) \
        & (np.abs(q[:, 1]) < width / 2 + FINGER_W) & (np.abs(q[:, 2]) < height / 2)
    return int((body | fingers).sum())


def check(R, t, depth, height, obj_pts, cloud_vox, cloud_fine):
    """Seat, size and check a grasp pose. Returns the adjusted grasp dict or None (with the reason)."""
    a, c = R[:, 0], R[:, 1]
    lowest = t[2] + a[2] * depth - RB.PAD_HALF * abs(R[2, 2])
    if lowest < S.TABLE_Z + TIP_CLEAR:                   # would push the fingertips into the table: grasp shallower
        if a[2] >= 0:
            return None, "table"
        depth = (t[2] - RB.PAD_HALF * abs(R[2, 2]) - S.TABLE_Z - TIP_CLEAR) / -a[2]
        if depth < MIN_DEPTH:
            return None, "table"
    thick, mid, n_in = thickness(obj_pts, R, t, depth, height)
    if thick is None:
        return None, "empty"
    if thick > MAX_THICK:
        return None, "too thick"
    t = t + mid * c                                      # center the fingers on the part
    width = min(thick + MARGIN, RB.MAX_OPEN)
    if finger_collision(cloud_vox, R, t, width, height, depth):
        return None, "collision"
    hits = hand_sweep_hits(cloud_fine, R, t, width, height, depth)
    if hits >= SWEEP_HITS:
        return None, "hand blocked"
    return dict(R=R, t=t, depth=float(depth), open=float(width), thick=thick, inner=n_in, sweep_hits=hits), None


def slide_to(R, t, depth, target, obj_pts, max_move):
    """Move the grasp horizontally so the closing axis passes over `target`; re-seat it on the local top surface.
    Returns (t, horizontal move) or (None, move) if the new spot has no surface under the fingers."""
    p_tcp, R_tcp = RB.grasp_to_tcp(R, t, depth)
    hinge = P.hinge_vector(R_tcp[:, 1])[0]
    d = float(P.lever_arm(p_tcp, R_tcp[:, 1], target)[0])
    move = hinge * d / max(hinge @ hinge, 1e-9)
    dist = float(np.linalg.norm(move))
    if dist > max_move:
        return None, dist
    if dist < 1e-4:
        return t.copy(), 0.0
    c_h = R[:2, 1] / max(np.linalg.norm(R[:2, 1]), 1e-9)
    n_h = np.array([-c_h[1], c_h[0]])
    z0, z1 = top_z(obj_pts, t, c_h, n_h, RB.MAX_OPEN / 2), top_z(obj_pts, t + move, c_h, n_h, RB.MAX_OPEN / 2)
    if z0 is None or z1 is None:
        return None, dist
    t_new = t + move
    t_new[2] += z1 - z0
    return t_new, dist


def candidates(grasps_w, scores, depths, heights, obj_pts, scene_pts, target=None, n_parents=80, max_move=MAX_MOVE):
    """Detector grasps (world frame, already filtered by approach angle) -> checked grasps, unmoved and (if a
    target is given) moved toward it along the same part. Duplicates (same spot within 1 cm and closing axis
    within 15 deg) dropped."""
    cloud_vox, cloud_fine = scene_down(scene_pts, VOXEL), scene_down(scene_pts, SWEEP_VOXEL)
    out, why = [], {}
    order = np.argsort(-scores)[:n_parents]
    for i in order:
        R, t = grasps_w[0][i], grasps_w[1][i]
        poses = [("unmoved", t, 0.0)]
        thick0 = thickness(obj_pts, R, t, float(depths[i]), float(heights[i]))[0]
        if target is not None and thick0 is not None:
            t_m, dist = slide_to(R, t, depths[i], target, obj_pts, max_move)
            if t_m is not None and dist > 0.005:
                poses.append(("moved", t_m, dist))
            elif t_m is None:
                why["no surface / too far"] = why.get("no surface / too far", 0) + 1
        for kind, tt, dist in poses:
            g, reason = check(R, tt, float(depths[i]), float(heights[i]), obj_pts, cloud_vox, cloud_fine)
            if g is None:
                why[reason] = why.get(reason, 0) + 1
                continue
            if kind == "moved" and abs(g["thick"] - thick0) > SAME_PART:
                why["other part"] = why.get("other part", 0) + 1
                continue
            if any(np.linalg.norm(g["t"] - o["t"]) < 0.01 and abs(R[:, 1] @ o["R"][:, 1]) > np.cos(np.radians(15))
                   for o in out):
                continue
            out.append(dict(g, parent=int(i), score=float(scores[i]), kind=kind, moved_cm=100 * dist))
    return out, why


# --- refining a detector grasp: level the hand, reach as deep as the palm allows, open as wide as fits
PALM_TIP = 0.0463                        # palm to fingertip of the real hand [m] (FINGER_L above is graspnet's)
PALM_CLEAR = 0.002
PALM_HITS = 3                            # occupied 5 mm voxels inside the hand body that count as touching
DEEPER = np.arange(0.030, 0.0049, -0.005)      # extra depth tried, deepest first; never shallower than the detector [m]


def leveled(R, t, depth, mode):
    """Turn the grasp about its pad center so the closing axis is horizontal ("level") or the hand also points
    straight down ("down")."""
    a, c = R[:, 0], R[:, 1]
    p = t + a * (depth - RB.PAD_HALF)
    c2 = np.array([c[0], c[1], 0.0]) / np.hypot(c[0], c[1])
    a2 = np.array([0.0, 0.0, -1.0]) if mode == "down" else a - (a @ c2) * c2
    a2 = a2 / np.linalg.norm(a2)
    return np.stack([a2, c2, np.cross(a2, c2)], 1), p - a2 * (depth - RB.PAD_HALF)


def hand_free(cloud_fine, R, t, width, depth, pre=PRE):
    """Hand body and open fingers clear the cloud at the grasp and on the way in."""
    q = (cloud_fine - t) @ R
    palm = depth - PALM_TIP + PALM_CLEAR
    body = (q[:, 0] <= palm) & (q[:, 0] > palm - HAND_H - pre) & (np.abs(q[:, 1]) < HAND_HALF_W) \
        & (np.abs(q[:, 2]) < HAND_HALF_T)
    if body.sum() >= PALM_HITS:
        return False
    y = np.abs(q[:, 1])
    fingers = (q[:, 0] <= depth) & (q[:, 0] > palm - pre) & (y > width / 2) & (y < width / 2 + 0.018) \
        & (np.abs(q[:, 2]) < 0.0105)
    return fingers.sum() < PALM_HITS


def widest(cloud_fine, R, t, thick, depth):
    """Widest opening whose fingers and hand stay clear, or None. The far side of the object is hidden and often
    sticks out more than the cloud shows, so a wide opening gets blocked less."""
    for w in (RB.MAX_OPEN, min(thick + MARGIN, RB.MAX_OPEN), min(thick + MARGIN / 2, RB.MAX_OPEN)):
        if hand_free(cloud_fine, R, t, w, depth):
            return w
    return None


def refine(R, t, depth, height, obj_pts, cloud_vox, cloud_fine, mode="level"):
    """Level the hand and reach deeper if the palm has room. With no room it stays at the detector's depth, where a
    light touch of the palm is fine. Returns (grasp dict or None, reason)."""
    if mode != "asis":
        R, t = leveled(R, t, depth, mode)
    for dd in DEEPER:
        dep = depth + dd
        if t[2] + R[2, 0] * (dep + 0.001) - 0.0105 * abs(R[2, 2]) < S.TABLE_Z + TIP_CLEAR:
            continue
        thick, mid, n_in = thickness(obj_pts, R, t, dep, height)
        if thick is None or thick > MAX_THICK:
            continue
        t2 = t + mid * R[:, 1]
        w = widest(cloud_fine, R, t2, thick, dep)
        if w is not None:
            return dict(R=R, t=t2, depth=float(dep), open=float(w), thick=thick, inner=n_in, sweep_hits=0,
                        deeper=float(dd)), None
    g, why = check(R, t, depth, height, obj_pts, cloud_vox, cloud_fine)
    return (dict(g, deeper=0.0) if g else None), why


def refined(grasps_w, scores, depths, heights, obj_pts, scene_pts, n_parents=200, modes=("level", "down")):
    """Refined versions of the best scored detector grasps, near duplicates dropped."""
    cloud_vox, cloud_fine = scene_down(scene_pts, VOXEL), scene_down(scene_pts, SWEEP_VOXEL)
    out = []
    for i in np.argsort(-scores)[:n_parents]:
        for mode in modes:
            g, _ = refine(grasps_w[0][i], grasps_w[1][i], float(depths[i]), float(heights[i]), obj_pts, cloud_vox,
                          cloud_fine, mode)
            if g is None:
                continue
            tip = g["t"] + g["R"][:, 0] * g["depth"]
            if any(np.linalg.norm(tip - o["tip"]) < 0.01 and abs(g["R"][:, 1] @ o["R"][:, 1]) > np.cos(np.radians(15))
                   and g["R"][:, 0] @ o["R"][:, 0] > np.cos(np.radians(10)) for o in out):
                continue
            out.append(dict(g, tip=tip, parent=int(i), score=float(scores[i]), kind=mode, moved_cm=0.0))
    return out


# --- our own grasps all over the object, for where the detector proposes none
GRID = 0.0125                            # spacing of the sampled positions [m]
YAWS = np.radians(np.arange(0, 180, 15))
TIP_BELOW = (0.045, 0.035, 0.025, 0.015)      # fingertips this far below the local top, deepest first [m]
S_DEPTH, S_HEIGHT = 0.03, 0.02           # depth and finger height in graspnet's convention


def sampled(obj_pts, scene_pts):
    """Straight-down grasps on a grid over the visible object, at every yaw where the part fits between the fingers.
    Each one goes as deep as the table and the palm allow."""
    cloud_fine = scene_down(scene_pts, SWEEP_VOXEL)
    obj = voxel_down(obj_pts, 0.003)
    cells = np.unique(np.floor(obj[:, :2] / GRID).astype(int), axis=0)
    out = []
    for xy in (cells + 0.5) * GRID:
        near = obj[np.linalg.norm(obj[:, :2] - xy, axis=1) < 0.06]
        for yaw in YAWS:
            c = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            a = np.array([0.0, 0.0, -1.0])
            R = np.stack([a, c, np.cross(a, c)], 1)
            top = top_z(near, xy, c[:2], np.array([-c[1], c[0]]), 0.01)
            if top is None:
                continue
            last = None
            for below in TIP_BELOW:
                tip_z = max(top - below, S.TABLE_Z + TIP_CLEAR)
                if last is not None and abs(tip_z - last) < 1e-6:      # held up by the table, same grasp again
                    continue
                last = tip_z
                if top - tip_z < MIN_DEPTH:
                    break
                t = np.array([xy[0], xy[1], tip_z + S_DEPTH])
                thick, mid, n_in = thickness(near, R, t, S_DEPTH, S_HEIGHT)
                if thick is None or thick > MAX_THICK:
                    continue
                t = t + mid * c
                w = widest(cloud_fine, R, t, thick, S_DEPTH)
                if w is None:
                    continue
                tip = t + a * S_DEPTH
                if not any(np.linalg.norm(tip - o["tip"]) < 0.01 and abs(c @ o["R"][:, 1]) > np.cos(np.radians(14))
                           for o in out):
                    out.append(dict(R=R, t=t, depth=S_DEPTH, open=float(w), thick=thick, inner=n_in, sweep_hits=0,
                                    deeper=0.0, tip=tip, kind="sampled", moved_cm=0.0))
                break
    return out
