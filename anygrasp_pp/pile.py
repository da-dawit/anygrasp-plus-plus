"""Piles for the clearing test: objects dropped on top of each other in the pick area, each with its hidden weight.

A pile is saved as its objects and the state after settling, so every method starts from the same pile.
"""
import os
import zlib

import numpy as np

from . import objects as O
from . import robot as RB
from . import scene as S

N_OBJ = 6
DROP_R = 0.06            # drop points within this radius of the pick center [m]
DRAG = 1.0               # drag on a falling object [N s/m], removed once it has landed
T_DROP, T_REST = 0.8, 1.5
STILL = 0.02, 0.2         # a pile is used only if every object is this still at the end [m/s, rad/s]
CENTER = S.PICK[:2] + [-0.04, 0.0]        # middle of what the camera sees on the table [m]
KEEP_X, KEEP_Y = (-0.27, 0.18), 0.26      # every object's CoM has to end this close to the pick center [m]
# The CoM rule alone let a long object end against the bin, whose wall is 31 cm from the pick center: in 7 of the 25
# piles of Dec 5 an object got into or out of the bin without the hand. Piles now keep every point of every object
# at least this far from the bin's outside [m]; the Dec 5 piles were made without it (run_pile.py --bin-gap 0).
BIN_GAP = 0.10
GROW = 6                # robot outline in the depth image grown by this [px]

# Sorting piles: 12 objects made smaller so they fit in the arm's reach, three boxes, each object dropped over the
# middle of its box. Which box an object goes in is a fixed list: the robot knows what it is holding (the segmented
# object), as it would know the items of an order; no vision decides the box.
SCALE = 0.65             # at this size 17 of the 31 objects still hide the largest shift (scaled with them) at 0.45 kg
N_SORT = 12
BOXES = [dict(name="toys", center=(0.32, 0.62), inner=0.34, wall=0.12, rgba="0.80 0.35 0.30 1"),
         dict(name="kitchen", center=(-0.08, 0.62), inner=0.34, wall=0.12, rgba="0.30 0.60 0.35 1"),
         dict(name="shoes", center=(0.32, -0.62), inner=0.34, wall=0.12, rgba="0.30 0.45 0.75 1")]
BOX_OF = {"Elephant": "toys", "Shark": "toys", "Racoon": "toys", "072-a_toy_airplane": "toys",
          "Vtech_Roll_Learn_Turtle": "toys", "Thomas_Friends_Wooden_Railway_Deluxe_Track_Accessory_Pack": "toys",
          "Victor_Reversible_Bookend": "kitchen", "048_hammer": "kitchen", "Black_and_Decker_TR3500SD_2Slice_Toaster": "kitchen",
          "Chefmate_8_Frypan": "kitchen", "JA_Henckels_International_Premio_Cutlery_Block_Set_14Piece": "kitchen"}
# The pile lies in a low tote under the camera, as in a bin-picking cell: 12 objects spread over more table than the
# arm reaches between the boxes, and the walls keep them together and at least 18 cm from every box.
TOTE = dict(name="tote", center=(0.50, 0.0), inner=0.50, wall=0.08, rgba="0.55 0.55 0.55 1")
EDGE = 0.27              # every point of every object within this of the tote's middle in x and y [m] (inside it,
                         # or leaning on a wall's top)
LEVELS = {"easy": dict(pose="rest", spread=0.15, apart=0.10),      # flat on its most stable side, apart where there is room
          "medium": dict(pose="any_rest", spread=0.12, apart=0.0),  # on any side it can rest on, overlapping
          "hard": dict(pose="random", spread=0.06, apart=0.0)}      # any orientation, dropped onto one heap


def box_of(name):
    """Index in BOXES of the box this object goes in: the list above, shoes for the rest (all shoes)."""
    want = BOX_OF.get(name, "shoes")
    return [b["name"] for b in BOXES].index(want)


def choose(objects, seed, n=N_OBJ):
    """Objects of pile `seed`, each with a random shift of its hidden weight."""
    rng = np.random.default_rng(zlib.crc32(f"pile|{seed}".encode()))
    pick = rng.choice(len(objects), n, replace=False)
    return [dict(objects[i], shift=float(rng.choice(O.SHIFTS))) for i in sorted(pick)]


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def xml(objs, obs, dirs, poses, collision="coacd", bins=None):
    parts = [S.object_xml(f"o{k}", dirs[k], obs[k], o["shift"], p, R, collision=collision)
             for k, (o, (p, R)) in enumerate(zip(objs, poses))]
    return S.scene_xml(parts, robot=RB.panda_parts(), with_bin=True, bins=bins)


def parked(obs):
    """Start poses: every object resting far behind the robot, out of the way until it is dropped."""
    return [(np.array([-1.2 + 0.45 * k, -1.0, 0.3]) - ob["centroid"], np.eye(3)) for k, ob in enumerate(obs)]


def _free(m, b):
    j = m.body_jntadr[b]
    return m.jnt_qposadr[j], m.jnt_dofadr[j]


def mesh_points(m, d, bodies):
    """World points of the given objects' collision meshes."""
    out = [np.zeros((0, 3))]
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in bodies and m.geom_type[g] == 7 and m.geom_contype[g]:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            out.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.concatenate(out)


def bin_gap(pts):
    """Smallest distance in x and y from these points to the outside of the bin [m], 0 for a point over it."""
    half = S.BIN_INNER / 2 + S.BIN_WALL_T
    out = np.maximum(np.abs(pts[:, :2] - S.BIN_CENTER[:2]) - half, 0.0)
    return float(np.linalg.norm(out, axis=1).min())


def yaw(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def orient(ob, how, rng):
    """Drop orientation: any (random), or a side the object can rest on (rest: the most stable one, any_rest: any of
    them) turned about the vertical."""
    poses = S.rest_poses(ob) if how != "random" else []
    if not poses:
        return random_rotation(rng)
    R = poses[0][0] if how == "rest" else poses[rng.integers(len(poses))][0]
    return yaw(rng.uniform(0, 2 * np.pi)) @ R


def top_z(m, d, bodies, xy, r):
    """Highest point of the given objects' collision meshes within r of xy [m], the table if none."""
    z = S.TABLE_Z
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in bodies or m.geom_type[g] != 7 or not m.geom_contype[g]:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        w = v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        near = np.linalg.norm(w[:, :2] - xy, axis=1) < r
        if near.any():
            z = max(z, float(w[near, 2].max()))
    return z


def step_for(m, d, arm, t):
    import mujoco
    t1 = d.time + t
    while d.time < t1:
        arm.control(d, RB.Q_CAPTURE, np.zeros(7))
        d.ctrl[arm.grip] = 0.04
        mujoco.mj_step(m, d)


def drop(m, d, arm, obs, bodies, rng, level=None):
    """One object after the other, each in a random orientation from just above the heap, with some drag while it
    falls; the drag stays on until the last one has landed. level: one of LEVELS for the orientation and spread of
    the drop points (else random orientations within DROP_R). Returns the largest speed and turn rate of an object at
    the end [m/s, rad/s]."""
    import mujoco
    lv = LEVELS[level] if level else dict(pose="random", spread=DROP_R, apart=0.0)
    placed, spots = [], []
    for ob, b in zip(obs, bodies):
        R = random_rotation(rng) if level is None else orient(ob, lv["pose"], rng)
        v = (ob["points"] - ob["centroid"]) @ R.T
        mid = np.array(TOTE["center"]) if level else CENTER
        for _ in range(200):
            a, s = rng.uniform(0, 2 * np.pi), lv["spread"] * np.sqrt(rng.uniform())
            xy = mid + s * np.array([np.cos(a), np.sin(a)])
            if all(np.linalg.norm(xy - q) >= lv["apart"] for q in spots):
                break
        spots.append(xy)
        reach = float(np.linalg.norm(v[:, :2], axis=1).max())
        z = top_z(m, d, set(placed), xy, reach) + 0.01 - v[:, 2].min()
        qa, da = _free(m, b)
        d.qpos[qa:qa + 3] = np.r_[xy, z] - R @ ob["centroid"]          # body frame = mesh frame
        q = np.empty(4)
        mujoco.mju_mat2Quat(q, R.ravel())
        d.qpos[qa + 3:qa + 7] = q
        d.qvel[da:da + 6] = 0
        mujoco.mj_forward(m, d)
        placed.append(b)
        m.dof_damping[da:da + 6] = DRAG
        step_for(m, d, arm, T_DROP)
    dofs = np.concatenate([np.arange(_free(m, b)[1], _free(m, b)[1] + 6) for b in bodies])
    m.dof_damping[dofs] = 0.0
    step_for(m, d, arm, T_REST)
    v = d.qvel[dofs].reshape(-1, 6)
    return float(np.linalg.norm(v[:, :3], axis=1).max()), float(np.linalg.norm(v[:, 3:], axis=1).max())


def make(objs, models, seed, tries=12, level=None, scale=1.0, bins=None, gap=0.0):
    """Pile the objects until they all end in the pick area. level: a sorting pile (LEVELS), whose objects must lie
    entirely within EDGE. gap: no point of an object closer than this to the bin [m]. Returns (xml, qpos, qvel, info)
    or None."""
    import mujoco
    dirs = [os.path.join(models[o["source"]], o["name"]) for o in objs]
    obs = [O.build(p, collision="coacd", mass=float(os.environ.get("B0_MASS", O.MASS)), scale=scale) for p in dirs]
    text = xml(objs, obs, dirs, parked(obs), bins=bins)
    m = mujoco.MjModel.from_xml_string(text.replace("<compiler ", '<compiler usethread="false" ', 1))
    bodies = [m.body(f"o{i}").id for i in range(len(objs))]
    for k in range(tries):
        rng = np.random.default_rng(zlib.crc32(f"drop|{seed}|{k}".encode()))
        d = mujoco.MjData(m)
        arm = RB.Panda(m)
        arm.set_q(d, RB.Q_CAPTURE)
        mujoco.mj_forward(m, d)
        v, w = drop(m, d, arm, obs, bodies, rng, level)
        if level:
            dx, dy = (mesh_points(m, d, set(bodies))[:, :2] - TOTE["center"]).T
            inside = np.abs(dx).max() <= EDGE and np.abs(dy).max() <= EDGE
        else:
            dx, dy = (np.array([d.xipos[b][:2] for b in bodies]) - S.PICK[:2]).T
            inside = dx.min() >= KEEP_X[0] and dx.max() <= KEEP_X[1] and np.abs(dy).max() <= KEEP_Y
        g = None if level else bin_gap(mesh_points(m, d, set(bodies)))
        if inside and (level or g >= gap) and v < STILL[0] and w < STILL[1]:
            return text, d.qpos.copy(), d.qvel.copy(), dict(drop_try=k, speed=v, turn=w, time=d.time,
                                                            top=top_z(m, d, set(bodies), S.PICK[:2], 0.3), bin_gap=g)
    return None


def capture(m, d, arm, key):
    """Overhead D435 image as in run_b0.scene_one, with the robot cut out by its known outline, and which object each
    point of the detector's cloud belongs to (-1: none), from the segmentation image."""
    import mujoco
    from scipy import ndimage
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    with mujoco.Renderer(m, S.CAM_H, S.CAM_W) as r:
        r.enable_depth_rendering()
        r.update_scene(d, camera="overhead", scene_option=opt)
        dl = r.render().copy()
        r.update_scene(d, camera="overhead_right", scene_option=opt)
        dr = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera="overhead", scene_option=opt)
        seg = r.render().copy()
    geom = seg[..., 0]
    is_geom = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom >= 0)
    body = np.full(geom.shape, -1)
    body[is_geom] = m.geom_bodyid[geom[is_geom]]
    robot = ndimage.binary_dilation(np.isin(body, list(arm.robot_bodies)), iterations=GROW)
    names = {m.body(f"o{i}").id: i for i in range(m.nbody) if _has(m, f"o{i}")}
    label = np.full(geom.shape, -1)
    for b, i in names.items():
        label[body == b] = i
    K = S.camera_K()
    depth = S.realsense_depth(dl, dr, K, np.random.default_rng(zlib.crc32(("noise|" + key).encode())))
    depth = np.where(robot, 0, depth)
    cid = m.camera("overhead").id
    xm = d.cam_xmat[cid].reshape(3, 3)
    R_wc, p_wc = S.R_world_cv(xm[:, 0], xm[:, 1]), d.cam_xpos[cid].copy()
    ok = (depth > 0) & (depth < 2.0)
    pts, lab = S.backproject(depth, K), label[ok]
    wide, tight = S.workspace_masks(pts @ R_wc.T + p_wc)
    return dict(points=pts[tight].astype(np.float32), scene_points=pts[wide].astype(np.float32), K=K, R_wc=R_wc,
                p_wc=p_wc, labels=lab[tight].astype(np.int16))


def _has(m, name):
    try:
        m.body(name)
        return True
    except KeyError:
        return False
