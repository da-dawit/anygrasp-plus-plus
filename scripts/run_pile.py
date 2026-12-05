"""Clear a pile into the bin one object at a time, with a new image before every pick.

All methods start from the same pile and move the same way. They differ in which grasp they take and in what
happens in the first 2 cm of the lift.
  b0         the usual way: the detector's best scored grasp the arm can reach, lifted and carried without a check
  agpp_pile  run_lift.py on the pile, with the detector's own grasps: the ranking over every object in view, the real
             arm and hand checked against the cloud on the way down, the wrist check on the way up, tip up when the
             heavy end rests on the table. Fingers that closed on nothing let go at once, and a failed lift is
             followed by a new image. A clean lift is carried even when it feels much more than one object's weight
  agpp_gs    agpp_pile with the grasps taken in the order of the detector's score instead of the ranking (tried
             after the first fresh piles showed GSNet choosing better than the ranking in a pile; no better than b0 on the
             development piles, so not run on the fresh ones)
  agpp, agpp_det, agpp_guard   earlier versions, kept to rerun them: refined grasps and the next grasp from the same
             image; the detector's grasps from the same image; agpp_pile with a descent that stops when the hand
             presses on something. All three, and agpp_pile before Dec 5 14:04, put a clean lift that feels much more
             than one object's weight back down (something on it or caught with it) and picked another object first

The next image is taken once the hand is over the bin, so the detector and the ranking run while the object is put
down. An empty gripper on the way stops the carry. Every object gets at most 2 grasps. The bin is filled in rows,
long side along the row, and each object is lowered until the wrist feels it touch down.

    python scripts/run_pile.py piles --seeds 0:20 --out results/pile_dev
    python gpu/detect_grasps.py --detector gsnet --scenes results/pile_dev/scenes --out results/pile_dev/cache
    python scripts/run_pile.py run --method agpp_pile --out results/pile_dev --queue /root/detq
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback
import zlib

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import ConvexHull, cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation as Rot, Slerp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import run_b0 as B  # noqa: E402
import run_lift as L  # noqa: E402
import run_loop as RL  # noqa: E402
import run_m3 as M3  # noqa: E402
import run_pool as RP  # noqa: E402
import run_tries as RT  # noqa: E402
from anygrasp_pp import aim as A  # noqa: E402
from anygrasp_pp import farm  # noqa: E402
from anygrasp_pp import m2 as M2  # noqa: E402
from anygrasp_pp import pile as PL  # noqa: E402
from anygrasp_pp import rank as K  # noqa: E402
from anygrasp_pp import robot as RB  # noqa: E402
from anygrasp_pp import scene as S  # noqa: E402

W, UP, DT = L.W, L.UP, L.DT
TRIES = 2                # grasps per object at most
MIN_PTS = 500            # an object needs this many points in view to be picked
NEAR = 0.025             # a detector grasp belongs to the object whose points are this close to its center [m]
HEAVY = 1.3              # a clean lift feeling more than this many object weights has something on it
HEAVY_DOWN = {"agpp", "agpp_det", "agpp_guard"}   # these put such a lift back down; agpp_pile carries it (on the
                         # dev piles none of the 4 objects put down was ever placed, B0 placed 2 of them)
GUARD, GUARD_EVERY = 1.0, 5  # the descent stops when the hand pushes down with this many object weights, checked every
                             # this many steps
LIFT_MAX = 0.06          # a hand still not 2 cm up after this much commanded lift counts as a failed lift [m]
ON_TABLE = 0.02          # the heavy end rests on the table if the object's low points there are this low [m]
ROWS = (0.38, 0.46, 0.54)                 # rows in the bin, along y, filled in turn; the arm reaches these [m, x]
LOWER_V, LOWER_A = 0.25, 1.0              # lowering into the bin [m/s, m/s^2]
DOWN = 0.7               # the object has touched down when the hand carries less than this share
EMPTY = 0.004            # fingers closer than this, and closer than half the opening at the start: hand empty [m]
MODELS = {}              # pile -> ranking fit without the pile's objects
TAB = None               # the ranking's training table; a worker fits the model of its pile when it starts it
# Which detector grasps each method uses, and whether a failed lift is followed by a new image (else the next grasp
# comes from the same image, as on a single object). b0 never lifts without carrying, so the second does not apply.
GRASPS = {"b0": "as_detected", "agpp": "refined", "agpp_det": "as_detected", "agpp_pile": "as_detected",
          "agpp_guard": "as_detected", "agpp_gs": "as_detected"}
DET_SCORE = {"b0", "agpp_gs"}    # grasps taken in the order of the detector's score: no ranking, no sampled grasps
FRESH = {"agpp_pile", "agpp_guard", "agpp_gs"}
GUARDED = {"agpp_guard"}     # the descent stops when the wrist feels the hand press on something
SHUT = {"agpp_pile", "agpp_guard", "agpp_gs"}      # fingers that closed on nothing let go at once instead of lifting
CLOSED = 0.002           # the fingers count as closed on nothing below this opening [m]
# The detector and aim check graspnet's gripper, whose fingers are 6 cm long. The Panda's palm is 4.6 cm behind the
# fingertips, so the palm and the arm above it reach into space that check never looks at.
CLEAR = {"agpp_pile", "agpp_gs"}    # the real arm, hand and open fingers checked against the cloud all the way down
CLEAR_BODIES = ("link5", "link6", "link7", "hand", "left_finger", "right_finger")
CLEAR_IN = 0.002         # a cloud point this deep inside one of them counts [m]
CLEAR_HITS = 8           # this many such 5 mm voxels block the grasp (a light touch of the palm gives a few)
CLEAR_STEPS = 8          # poses checked from the pre-grasp to the grasp
QUEUE = None


def detect(scene, name):
    """The detector's grasps for one image, through the queue of gpu/detect_service.py. Returns (grasps, seconds)."""
    if QUEUE is None:
        return np.zeros((0, 17), np.float32), 0.0
    tmp = os.path.join(QUEUE, name + ".tmp.npz")             # written next to the inbox, moved in when complete
    np.savez(tmp, points=scene["points"], scene_points=scene["scene_points"])
    os.replace(tmp, os.path.join(QUEUE, "in", name + ".npz"))
    out = os.path.join(QUEUE, "out", name + ".npz")
    t0 = time.time()
    while not os.path.exists(out):
        if time.time() - t0 > 600:
            raise RuntimeError("no detection after 10 min")
        time.sleep(0.1)
    c = np.load(out)
    g = c["grasps"]                                        # all of them, as in run_lift: aim checks them itself
    s = float(c["seconds_cpu"] if "seconds_cpu" in c else c["seconds_total"])
    os.makedirs(os.path.join(QUEUE, "done"), exist_ok=True)
    os.replace(out, os.path.join(QUEUE, "done", name + ".npz"))     # kept for replays, out of the way of a rerun
    return g, s


class View:
    """One image: which points and detector grasps belong to which object, and the checked grasps per object."""

    def __init__(self, scene, grasps, kind, model, tries, gone=()):
        """gone: objects the robot knows are not in the pile (in the hand, or put in the bin)."""
        self.scene, self.kind, self.model = scene, kind, model
        Rw = scene["R_wc"]
        pts = scene["points"] @ Rw.T + scene["p_wc"]
        lab = scene["labels"]
        self.ids = [int(k) for k, n in zip(*np.unique(lab[lab >= 0], return_counts=True))
                    if n >= MIN_PTS and int(k) not in gone]
        self.obj = {k: M2.object_points(pts[lab == k]) for k in self.ids}
        keep = lab >= 0
        tree, owner = cKDTree(pts[keep]), lab[keep]
        Rg, tg = S.grasps_to_world(grasps, Rw, scene["p_wc"]) if len(grasps) else (np.zeros((0, 3, 3)), np.zeros((0, 3)))
        mid = tg + Rg[:, :, 0] * grasps[:, 3:4] / 2 if len(grasps) else tg
        dist, j = tree.query(mid) if len(grasps) else (np.zeros(0), np.zeros(0, int))
        self.of = np.where(dist < NEAR, owner[np.minimum(j, len(owner) - 1)], -1) if len(grasps) else np.zeros(0, int)
        self.grasps, self.cands, self.base, self.beliefs, self.ours = grasps, {}, {}, {}, set()
        self.fine = self.tree = None
        for k in self.ids:
            if tries[k] < TRIES:
                self.checked(k)

    def checked(self, k):
        if k in self.cands:
            return self.cands[k]
        sc = dict(self.scene, points=self.scene["points"][self.scene["labels"] == k])
        g = self.grasps[self.of == k]
        self.keep(k, RP.pool(sc, g, kind=GRASPS[self.kind])[0] if len(g) else [])
        return self.cands[k]

    def keep(self, k, cands):
        for c in cands:
            c["obj"] = k
        self.cands[k] = cands
        self.base[k] = self.score(k, cands)

    def sample(self, k):
        """Our own grasps on object k, where the detector's give nothing. They are slow to make and often slip in a
        pile, so they are made only once no detector grasp in the pile is left (best)."""
        sc = dict(self.scene, points=self.scene["points"][self.scene["labels"] == k])
        self.keep(k, RP.pool(sc, self.grasps[self.of == k], kind="sampled")[0])
        self.ours.add(k)

    def lowered(self, k, cands):
        """The object moved down onto the table for the ranking, which was learned on objects lying on the table."""
        o = self.obj[k]
        dz = max(0.0, float(np.percentile(o[:, 2], 2)) - 0.01)
        return [dict(c, t=c["t"] - [0, 0, dz]) for c in cands], o - [0, 0, dz]

    def score(self, k, cands):
        if not cands:
            return np.zeros(0)
        if self.kind in DET_SCORE:
            return np.array([c["score"] for c in cands])
        cs, o = self.lowered(k, cands)
        if not self.beliefs.get(k):
            return np.asarray(self.model.first(cs, o))
        c, w = RT.fuse(self.beliefs[k])
        com = np.c_[c, np.full(len(c), M2.com_prior(o)[0][2])]
        return np.asarray(self.model.known(cs, o, com, w))

    def felt(self, k, bel):
        """A lift of object k told more about its weight: rank its grasps again."""
        self.beliefs.setdefault(k, []).append(bel)
        self.base[k] = self.score(k, self.cands.get(k, []))

    def best(self, T, tries, skip, tried):
        """(object, candidate, plan, score) of the best grasp the arm can do, or None. Our own grasps come in only
        when the detector's are used up."""
        ch = self.first_doable(T, tries, skip, tried)
        if ch is None and self.kind not in DET_SCORE:
            more = [k for k in self.ids if tries[k] < TRIES and k not in skip and k not in self.ours
                    and not self.cands.get(k)]
            for k in more:
                self.sample(k)
            if more:
                ch = self.first_doable(T, tries, skip, tried)
        return ch

    def first_doable(self, T, tries, skip, tried):
        rows = [(s, k, i) for k in self.ids if tries[k] < TRIES and k not in skip
                for i, s in enumerate(self.base.get(k, []))]
        rows.sort(key=lambda r: -r[0])
        for s, k, i in rows:
            c = self.cands[k][i]
            p, R = RB.grasp_to_tcp(c["R"], c["t"], c["depth"])
            if RL.same_grasp(p, R[:, 1], tried):
                continue
            gr = RP.plan(T.arm, T.dk, c)
            if gr is not None and not (self.kind in CLEAR and self.blocked(T, gr)):
                return k, c, gr, float(s)
        return None

    def blocked(self, T, gr):
        """Cloud points inside the real arm, hand or open fingers somewhere between the pre-grasp and the grasp."""
        if self.fine is None:
            w = self.scene["scene_points"] @ self.scene["R_wc"].T + self.scene["p_wc"]
            self.fine = A.voxel_down(w, A.SWEEP_VOXEL)
            self.tree = cKDTree(self.fine)
        hit = set()
        for s in np.linspace(0.0, 1.0, CLEAR_STEPS):
            hit |= T.shape.inside(T.dk, (1 - s) * gr["q_pre"] + s * gr["q_g"], gr["width"] + 0.01, self.fine, self.tree)
            if len(hit) >= CLEAR_HITS:
                return True
        return False


class Shape:
    """The robot's collision solids near the hand, convex as MuJoCo uses them, to test cloud points against."""

    def __init__(self, m, arm):
        self.m, self.arm = m, arm
        self.fingers = [m.jnt_qposadr[m.joint(j).id] for j in ("finger_joint1", "finger_joint2")]
        self.solids = []
        for g in range(m.ngeom):
            if m.body(m.geom_bodyid[g]).name in CLEAR_BODIES and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH \
                    and (m.geom_contype[g] or m.geom_conaffinity[g]):
                i = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i] + m.mesh_vertnum[i]]
                self.solids.append((g, ConvexHull(v).equations, float(np.linalg.norm(v, axis=1).max())))

    def inside(self, dk, q, width, pts, tree):
        """Indices of the points at least CLEAR_IN inside a solid, with the arm at q and the fingers open to width."""
        dk.qpos[self.arm.qadr] = q
        dk.qpos[self.fingers] = RB.grip_ctrl_open(width)
        mujoco.mj_kinematics(self.m, dk)
        out = set()
        for g, eq, r in self.solids:
            idx = tree.query_ball_point(dk.geom_xpos[g], r)
            if idx:
                p = (pts[idx] - dk.geom_xpos[g]) @ dk.geom_xmat[g].reshape(3, 3)
                inn = np.all(p @ eq[:, :3].T + eq[:, 3] < -CLEAR_IN, axis=1)
                out.update(np.asarray(idx)[inn].tolist())
        return out


def no_crossing(m):
    """The fingers stop at closed instead of passing through each other. When they snap shut fast (an object
    squirting out of a hard grip), the thin finger meshes could pass through each other in one step; their contact
    then pushed them further in, past the closed limit, and they stayed locked (seen on the box: 9 mm past closed,
    every later grasp empty). A real gripper's mechanism stops at closed. So the fingers don't collide with each other,
    and the closed limit is made stiff (its default lets the grip force push each finger 7 mm past it; now 0.6 mm,
    about where the finger contact used to hold them). Their contacts with everything else stay."""
    fingers = {m.body(n).id for n in ("left_finger", "right_finger")}
    for g in range(m.ngeom):
        if m.geom_bodyid[g] in fingers and (m.geom_contype[g] or m.geom_conaffinity[g]):
            assert m.geom_contype[g] == 1 and m.geom_conaffinity[g] == 1, "unexpected finger collision bits"
            m.geom_contype[g] = 2           # 2 & 1 = 0 between the fingers; others (type 1) still hit them
    for j in ("finger_joint1", "finger_joint2"):
        m.jnt_solref[m.joint(j).id] = (2 * m.opt.timestep, 1.0)


class Pile(L.Lift):
    """run_lift's motions with several objects. The wrist feels every object the hand touches."""

    def __init__(self, p, hook=None):
        import mujoco
        self.mj = mujoco
        # one compiler thread: by default MuJoCo starts one per host core it sees, which on a shared box (384 seen,
        # a few hundred threads allowed) stalls every run that starts a pile at the same time; same model
        xml = str(p["xml"])
        if "usethread" not in xml:
            xml = xml.replace("<compiler ", '<compiler usethread="false" ', 1)
        self.m = m = mujoco.MjModel.from_xml_string(xml)
        no_crossing(m)
        self.d = d = mujoco.MjData(m)
        d.qpos[:] = p["qpos"]
        mujoco.mj_forward(m, d)
        self.arm = RB.Panda(m)
        self.dk = mujoco.MjData(m)
        self.shape = Shape(m, self.arm)
        self.hook = hook if hook is not None else M3.FRAME_HOOK
        self.bodies = [m.body(f"o{i}").id for i in range(len(p["objects"]))]
        self.is_any = np.isin(m.geom_bodyid, self.bodies)
        self.is_pad = np.zeros(m.ngeom, bool)
        self.is_pad[list(self.arm.pad_geoms)] = True
        self.is_finger = np.zeros(m.ngeom, bool)
        self.is_finger[list(self.arm.finger_mesh)] = True
        hand = {m.body(n).id for n in ("hand", "left_finger", "right_finger")}
        self.is_hand = np.array([m.geom_bodyid[g] in hand for g in range(m.ngeom)])
        self.fingers = [m.jnt_qposadr[m.joint(j).id] for j in ("finger_joint1", "finger_joint2")]
        self.f6, self.tau_sat, self.hover = np.zeros(6), 0, 0.0
        self.phase_durations, self._phase_name, self._phase_started = {}, None, d.time
        self.over_bin = None
        self.target(0)
        PL.step_for(m, d, self.arm, 0.3)

    def target(self, k):
        self.k, self.obj = k, self.bodies[k]
        self.obj_geoms = {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.obj}
        self.is_obj = self.m.geom_bodyid == self.obj

    def hand_wrench(self, p):
        """Wrist F/T sensor: force of the hand on everything it touches and its moment about p, world frame."""
        F, T = np.zeros(3), np.zeros(3)
        d = self.d
        for i in range(d.ncon):
            c = d.contact[i]
            if self.is_hand[c.geom1] == self.is_hand[c.geom2]:
                continue
            other = c.geom2 if self.is_hand[c.geom1] else c.geom1
            if not self.is_any[other]:
                continue
            self.mj.mj_contactForce(self.m, d, i, self.f6)
            fw = c.frame.reshape(3, 3).T @ self.f6[:3]
            f = fw if other == c.geom2 else -fw
            F += f
            T += np.cross(c.pos - p, f)
        return F, T

    def pivot(self, obj, p0, u, r):
        """The edge beyond the CoM, at the height of the object's low points there."""
        low = obj[obj[:, 2] < obj[:, 2].min() + L.LOW]
        s = np.sort((low[:, :2] - p0[:2]) @ u[:2]) if len(low) >= 20 else np.sort((obj[:, :2] - p0[:2]) @ u[:2])
        xy = p0[:2] + max(float(s[int(0.995 * (len(s) - 1))]), np.linalg.norm(r) + 0.005, 0.02) * u[:2]
        return np.r_[xy, self.edge_z(obj, xy)]

    @staticmethod
    def edge_z(obj, xy):
        near = obj[np.linalg.norm(obj[:, :2] - xy, axis=1) < 0.03]
        return max(S.TABLE_Z, float(near[:, 2].min()) - 0.004) if len(near) else S.TABLE_Z

    def close(self, gr, q0, t_reach=B.T_REACH):
        """run_lift's reach, descend and close. With self.guard the hand stops going down as soon as the wrist feels it
        press on something, and closes there (gr is updated to where it stopped)."""
        if not getattr(self, "guard", False):
            return L.Lift.close(self, gr, q0, t_reach)
        d, arm = self.d, self.arm
        a = gr["R_g"][:, 2]
        descend = B.line_qs(arm, self.dk, gr["p_g"] - B.PRE * a, gr["p_g"], gr["R_g"], gr["q_pre"])
        self.w = w = min(gr["width"] + 0.01, RB.MAX_OPEN)
        self.phase("reach")
        t0 = d.time
        while d.time - t0 < t_reach:
            q, qd, qdd = RB.min_jerk(q0, gr["q_pre"], t_reach, d.time - t0)
            self.step(q, qd, RB.grip_ctrl_open(w), qdd)
        self.phase("descend")
        stop, k, t0 = None, 0, d.time
        while d.time - t0 < B.T_DESCEND and stop is None:
            q, qd, qdd = B.along(descend, B.T_DESCEND, d.time - t0)
            self.step(q, qd, RB.grip_ctrl_open(w), qdd)
            k += 1
            if k % GUARD_EVERY == 0 and self.pressing():
                stop = d.qpos[arm.qadr].copy()
        t0 = d.time
        while stop is None and d.time - t0 < B.T_CONVERGE:
            self.step(gr["q_g"], np.zeros(7), RB.grip_ctrl_open(w))
            k += 1
            if k % GUARD_EVERY == 0 and self.pressing():
                stop = d.qpos[arm.qadr].copy()
            elif np.linalg.norm(arm.tcp_pose(d)[0] - gr["p_g"]) < 1e-3 and np.abs(d.qvel[arm.dadr]).max() < 1e-2:
                break
        self.stopped = 0.0
        if stop is not None:
            x = arm.tcp_pose(d)[0]
            self.stopped = float((x - gr["p_g"]) @ -a)          # how far short of the detector's depth [m]
            gr["q_g"], gr["p_g"] = stop, x
        self.phase("close")
        t0 = d.time
        while d.time - t0 < B.T_CLOSE + B.T_SQUEEZE:
            self.step(gr["q_g"], np.zeros(7), RB.grip_ctrl_closing(w, d.time - t0))
        self.log = dict(tilt_max=0.0, palm=False, finger_body=False, dropped=False, t_tilt=None, t_drop=None)
        self.log["R0"], self.log["p0"] = self.rel()
        n = d.ncon
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        touch = self.is_obj[g1] ^ self.is_obj[g2]
        self.log["pads"] = int(self.is_pad[np.where(self.is_obj[g1], g2, g1)[touch]].sum())
        self.q, self.v = gr["q_g"].copy(), np.zeros(7)
        self.F, self.M = 0.0, np.zeros(3)
        self.path = []

    def pressing(self):
        """The wrist feels the hand pushing down on something."""
        F, _ = self.hand_wrench(self.arm.tcp_pose(self.d)[0])
        return F[2] + self.rng.normal(0, RL.NOISE_F) < -GUARD * W

    def rise(self, gr, obj):
        """run_lift's first 2 cm of the lift, with the heights taken from where the hand really is. In a pile the
        detector's grasp often reaches into something the camera can't see; the hand then stops above its target
        and presses down, and the commanded lift first only takes that back. Read against the commanded height,
        the check sees the hand pushing down and calls the lift failed."""
        self.phase("lift")
        z, v, cuts, reads, clean = 0.0, 0.0, list(L.CUTS), [], True
        prior = M2.com_prior(obj)[0]
        h0 = self.arm.tcp_pose(self.d)[0][2]
        while cuts and clean and z < LIFT_MAX:
            v = min(L.RISE_V, v + L.RISE_A * DT)
            z += v * DT
            self.go(gr["p_g"] + z * UP, gr["R_g"])
            reads.append(self.read)
            h = self.arm.tcp_pose(self.d)[0][2] - h0
            while cuts and h >= cuts[0][0]:
                clean &= self.F >= cuts.pop(0)[1] * W
        clean &= not cuts                      # the hand never got up: something holds it
        self.lag = z - (self.arm.tcp_pose(self.d)[0][2] - h0)
        x, R = self.arm.tcp_pose(self.d)
        self.z, self.vz = z, v
        if clean:
            c = x[:2] + np.array([-self.M[1], self.M[0]]) / max(self.F, 0.1)
            self.com_hand = R.T @ (np.r_[c, prior[2] + z] - x)
            return True, 1.0, None
        hold = []
        for _ in range(int(round(L.T_READ / DT))):
            v = max(0.0, v - 0.5 * DT)
            z += v * DT
            self.go(gr["p_g"] + z * UP, gr["R_g"])
            hold.append(self.read)
        hold = np.array(hold[len(hold) // 3:])
        r = np.r_[np.array(reads[len(reads) // 2:])[::4], hold[::4]]
        t = np.r_[np.ones(len(r) - len(hold[::4])), np.full(len(hold[::4]), 2.0)]
        bel = L.feel.belief(t, r[:, :3], r[:, 3:6], r[:, 6:], obj[::max(1, len(obj) // 4000)], W)
        self.com = L.feel.mean(*bel) if bel is not None else prior[:2]
        x, R = self.arm.tcp_pose(self.d)
        self.com_hand = R.T @ (np.r_[self.com, prior[2] + z] - x)
        v = 0.0
        while z > 0.0015:
            v = min(L.RISE_V, v + 0.3 * DT, np.sqrt(0.6 * max(z - 0.001, 1e-5)))
            z -= v * DT
            self.go(gr["p_g"] + z * UP, gr["R_g"])
        self.z = z
        return False, float(np.median(hold[:, 2]) / W), bel

    def heavy_end_down(self, obj, gr):
        """The heavy end rests on the table, so the object can be tipped up about it."""
        p0 = gr["p_g"]
        r = np.r_[self.com - p0[:2], 0.0]
        u = r / max(np.linalg.norm(r), 1e-6)
        return self.pivot(obj, p0, u, r)[2] < S.TABLE_Z + ON_TABLE

    def set_down(self, gr):
        """Back down to where the object was lifted from."""
        z, v = self.z, 0.0
        while z > 0.0015:
            v = min(L.RISE_V, v + 0.3 * DT, np.sqrt(0.6 * max(z - 0.001, 1e-5)))
            z -= v * DT
            self.go(gr["p_g"] + z * UP, gr["R_g"])
        self.z = z

    def opening(self):
        return float(self.d.qpos[self.fingers].sum())

    def empty(self, w0):
        return self.opening() < min(EMPTY, 0.5 * w0)

    def carry(self, p, R, dest):
        """Carry to the row in the bin, lower until the object touches down, let go. dest: (xy of the object's middle
        in the row, hand turns that lay its long side along the row, offset of the middle from the hand per turn).
        self.over_bin() is called when the hand is over the bin."""
        d, arm, log = self.d, self.arm, self.log
        grip = RB.grip_ctrl_closing(self.w, 1e9)
        way = self.bin_path(p, R, dest)
        if way is None:
            return dict(success=False, outcome="no way to the bin")
        self.phase("carry")
        segs, R_b, top = way
        w0 = self.opening()
        for qs, T in segs:
            fastest = 1.875 * np.abs(np.diff(qs, axis=0)).max(0) * (len(qs) - 1) / (0.8 * L.V_MAX)
            T = max(T / L.CARRY_SPEED, float(fastest.max()))
            t0 = d.time
            while d.time - t0 < T:
                q, qd, qdd = B.along(qs, T, d.time - t0)
                self.step(q, qd, grip, qdd)
                self.track(log)
                if self.empty(w0):
                    self.q, self.v = q, np.zeros(7)
                    return dict(success=False, outcome="dropped", dropped_at=d.time)
        self.q, self.v = segs[-1][0][-1], np.zeros(7)
        if self.over_bin is not None:
            self.over_bin()
        self.phase("place")
        x, _ = arm.tcp_pose(d)
        floor = max(0.0, B.lowest_point(self.m, d, self.obj_geoms) - (S.TABLE_Z + B.RELEASE_CLEAR))
        z, v, start = 0.0, 0.0, x.copy()
        while z < floor:
            v = min(LOWER_V * min(1, np.sqrt(max(floor - z, 0) / 0.03) + 0.05), v + LOWER_A * DT)
            z += v * DT
            if not self.go(start - z * UP, R_b) or (z > 0.03 and self.F < DOWN * W):
                break
        self.phase("release")
        t0 = d.time
        while d.time - t0 < B.T_RELEASE:
            self.step(self.q, np.zeros(7), RB.MAX_OPEN / 2)
        x, _ = arm.tcp_pose(d)
        away = B.line_qs(arm, self.dk, x, x + B.RETRACT_H * UP, R_b, self.q)
        t0 = d.time
        while d.time - t0 < B.T_RETRACT:
            q, qd, qdd = B.along(away, B.T_RETRACT, d.time - t0)
            self.step(q, qd, RB.MAX_OPEN / 2, qdd)
        self.q, self.v = away[-1], np.zeros(7)
        in_bin = bool(S.in_bin(d.xipos[self.obj]))
        return dict(success=in_bin, in_bin=in_bin, tilt=log["tilt_max"],
                    outcome="in the bin" if in_bin else "dropped" if log["dropped"] else "missed the bin")

    def bin_path(self, p, R, dest):
        """Up, across to above the row and down to travel height there, the hand turned to lay the object along the
        row; other turns and the bin center if the arm can't. Returns (segments, hand rotation, top point) or None."""
        xy, turns, offset = dest
        up = lift_path(self.arm, self.dk, p, R, self.q)          # the same for every turn
        if up is None:
            return None
        rest = [y for y in range(-165, 181, 15) if min(abs((y - t + 180) % 360 - 180) for t in turns) > 7]
        for y in [*turns, *sorted(rest, key=abs)]:
            Rb = Rot.from_euler("z", y, degrees=True).as_matrix() @ R
            for c in (xy - offset(y), S.BIN_CENTER[:2]):
                top = np.r_[c, S.TABLE_Z + B.BIN_ABOVE]
                segs = carry_path(self.arm, self.dk, p, R, Rb, self.q, top, up=up)
                if segs:
                    return segs, Rb, top
        return None


def path_or_none(arm, dk, ps, Rs, q0):
    """run_b0.path_qs, stopping at the first pose the arm can't reach (the path is of no use then). An unreachable
    pose takes all 300 IK steps, so finishing the path first made a failed search of all turns take half an hour on
    the pile box."""
    qs, q = [], q0
    for p, R in zip(ps, Rs):
        q, ok, _, _ = arm.ik(dk, p, R, q)
        if not ok:
            return None
        qs.append(q)
    return np.array(qs)


def lift_path(arm, dk, p_l, R_g, q_l, n=21):
    """Straight up from the lift to travel height, the first part of every carry path. None if the arm can't."""
    p_up = np.array([p_l[0], p_l[1], S.TABLE_Z + B.BIN_ABOVE])
    return path_or_none(arm, dk, [p_l + u * (p_up - p_l) for u in np.linspace(0, 1, n)], [R_g] * n, q_l)


def carry_path(arm, dk, p_l, R_g, R_b, q_l, dest, n=21, up=None):
    """run_b0.carry_path to any point over the bin. up: lift_path's result, if already planned."""
    p_up = np.array([p_l[0], p_l[1], S.TABLE_Z + B.BIN_ABOVE])
    s_ = np.linspace(0, 1, n)
    if up is None:
        up = lift_path(arm, dk, p_l, R_g, q_l, n)
        if up is None:
            return None
    slerp = Slerp([0, 1], Rot.from_matrix([R_g, R_b]))
    across = path_or_none(arm, dk, [p_up + u * (dest - p_up) for u in s_], slerp(s_).as_matrix(), up[-1])
    return [(up, B.T_UP), (across, B.T_ACROSS)] if across is not None else None


def destination(placed, obj, gr, R_now):
    """Row for the next object, hand turns that lay its long side along the row, and where its middle sits from the
    hand after each turn."""
    c0, V, _ = M2.com_prior(obj)
    long_h = gr["R_g"].T @ np.r_[V[:2, 0], 0.0]           # the object's long side and middle in the hand
    mid_h = gr["R_g"].T @ (np.r_[c0[:2], gr["p_g"][2]] - gr["p_g"])
    a = R_now @ long_h
    t = np.degrees(np.arctan2(1.0, 0.0) - np.arctan2(a[1], a[0]))
    turns = [((t + 180) % 360) - 180, ((t + 360) % 360) - 180]
    offset = lambda y: (Rot.from_euler("z", y, degrees=True).as_matrix() @ R_now @ mid_h)[:2]     # noqa: E731
    return np.array([ROWS[placed % len(ROWS)], S.BIN_CENTER[1]]), turns, offset


def clear(args):
    path, out, method = args
    p = dict(np.load(path, allow_pickle=True))
    tag = os.path.basename(path)[:-4]
    objs = json.loads(str(p["objects"]))
    p["objects"] = objs
    rec = dict(tag=tag, method=method, objects=[o["name"] for o in objs], shifts=[o["shift"] for o in objs],
               picks=[], images=[])
    try:
        T = Pile(p)
        T.rng = np.random.default_rng(zlib.crc32(("wrist|" + tag).encode()))
        T.guard = method in GUARDED
        model = MODELS.get(tag)
        if model is None and method not in DET_SCORE:
            model = MODELS[tag] = K.Model(TAB, set(rec["objects"]), jobs=1)
        n = len(objs)
        tries = [0] * n
        scene = dict(np.load(os.path.join(out, "scenes", tag + ".npz")))
        f = os.path.join(out, "cache", "gsnet", tag + ".npz")
        grasps = np.load(f)["grasps"] if os.path.exists(f) or QUEUE else np.zeros((0, 17), np.float32)
        t0, wait, placed, skip, tried = T.d.time, 0.0, 0, set(), []
        c0, w0 = time.process_time(), time.perf_counter()
        view = View(scene, grasps, method, model, tries)
        rec["images"].append(dict(t=0.0, plan=time.process_time() - c0, plan_wall=time.perf_counter() - w0,
                                  ids=view.ids))
        q0 = RB.Q_CAPTURE
        shot, gone = {}, set()

        def look(holding=None):
            """New image now, detection and ranking. Returns the time they took [s], as CPU time of the process: the
            boxes are shared, and wall time grows with whatever else runs on the same cores."""
            sc = PL.capture(T.m, T.d, T.arm, f"{tag}|{method}|{len(rec['images'])}")
            g, t_det = detect(sc, f"{tag}__{method}__{len(rec['images'])}")
            c1, w1 = time.process_time(), time.perf_counter()
            shot["view"] = View(sc, g, method, model, tries, gone | {holding})
            t_plan = time.process_time() - c1
            rec["images"].append(dict(t=T.d.time - t0, det=t_det, plan=t_plan, plan_wall=time.perf_counter() - w1,
                                      ids=shot["view"].ids))
            return t_det + t_plan

        while sum(tries) < TRIES * n:
            c1 = time.process_time()
            ch = view.best(T, tries, skip, tried)
            if ch is None and skip:
                skip.clear()
                ch = view.best(T, tries, skip, tried)
            if ch is None:
                break
            k, cand, gr, score = ch
            gr = L.plan_near(T, cand, q0) or gr
            t_choose = time.process_time() - c1
            T.target(k)
            tries[k] += 1
            tried.append((gr["p_g"], gr["R_g"][:, 1]))
            t_reach = max(0.8, 1.875 * np.abs(gr["q_pre"] - q0).max() / L.JOINT_V)
            T.close(gr, q0, t_reach)
            T.path_low = gr["p_g"][2]
            e = dict(obj=k, name=objs[k]["name"], score=score, kind=cand.get("kind"), t_start=T.d.time - t0,
                     choose=t_choose, pads=T.log["pads"], stopped=getattr(T, "stopped", 0.0), opening=T.opening())
            rec["picks"].append(e)
            good, bel, pose = False, None, None
            if method == "b0":
                T.z, T.vz = 0.0, 0.0
                T.phase("lift")
                pose, good = T.straight(gr), True
            elif method in SHUT and e["opening"] < CLOSED:     # nothing between the fingers: no lift
                e.update(clean=False, shut=True)
            else:
                clean, share, bel = T.rise(gr, view.obj[k])
                e.update(clean=bool(clean), share=share, felt=float(T.F / W), lag=float(T.lag))
                if clean and T.F > HEAVY * W:
                    e["heavy"] = True
                if e.get("heavy") and method in HEAVY_DOWN:
                    T.set_down(gr)
                elif clean:
                    pose, good = T.straight(gr), True
                elif share >= L.HALF and T.heavy_end_down(view.obj[k], gr):
                    pose = T.tip(gr, view.obj[k])
                    e.update(tipped=True, turned=T.turned())
                    good = e["turned"] <= L.TURNED
            if good:
                dest = destination(placed, view.obj[k], gr, pose[1])
                shot.clear()
                T.over_bin = lambda: shot.update(t=T.d.time, wall=look(holding=k))
                r = T.carry(*pose, dest)
                T.over_bin = None
                e.update(r)
                if r["outcome"] == "no way to the bin":
                    T.let_go(gr)
                if r["success"]:
                    placed += 1
                    gone.add(k)
                    skip.clear()
                if "view" in shot:          # the image was taken over the bin: it ran while the object was put down
                    wait += max(0.0, shot["wall"] - (T.d.time - shot["t"]))
                else:
                    wait += look()
                view = shot["view"]
                tried = []
                q0 = T.q
            else:
                if e.get("tipped"):
                    T.back_down()
                if bel is not None:
                    view.felt(k, bel)
                if e.get("heavy") and method in HEAVY_DOWN:
                    skip.add(k)
                q0 = T.let_go(gr)
                if method in FRESH:     # a failed grasp moves things in a pile: look again, from where the hand is
                    wait += look()
                    view = shot["view"]
            e["t_end"] = T.d.time - t0
            wait += t_choose if len(rec["picks"]) > 1 else 0.0
        t_robot = T.d.time - t0
        T.finish_phase()
        PL.step_for(T.m, T.d, T.arm, 1.0)
        where = [("in the bin" if S.in_bin(T.d.xipos[b]) else
                  "in view" if np.abs(T.d.xipos[b][:2] - S.PICK[:2]).max() < S.CROP else "out of view")
                 for b in T.bodies]
        return dict(rec, t=t_robot, wait=wait, cleared=sum(w == "in the bin" for w in where), n=n, where=where,
                    tries=tries, phases=T.phase_durations)
    except Exception as e:
        return dict(rec, error=repr(e)[:300], trace=traceback.format_exc()[-1500:])


def make_pile(args):
    seed, objects, out = args
    tag = f"pile{seed:03d}"
    path = os.path.join(out, "piles", tag + ".npz")
    if os.path.exists(path):
        return tag, "kept"
    objs = PL.choose(objects, seed)
    r = PL.make(objs, B.MODELS, seed)
    if r is None:
        return tag, "no still pile"
    text, qpos, qvel, info = r
    np.savez_compressed(path, xml=text, qpos=qpos, qvel=qvel, objects=json.dumps(objs), info=json.dumps(info))
    T = Pile(dict(xml=text, qpos=qpos, objects=objs))
    sc = PL.capture(T.m, T.d, T.arm, f"{tag}|first")
    np.savez_compressed(os.path.join(out, "scenes", tag + ".npz"), **sc)
    return tag, info


def objects(paths):
    rows = []
    for f in paths.split(","):
        rows += [dict(source=r["source"], name=r["name"]) for r in csv.DictReader(open(f)) if B.feasible(r)]
    return rows


def main():
    global QUEUE
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("piles", "run"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--objects", default="results/objects/final_set.csv", help="object lists piles are drawn from")
    ap.add_argument("--seeds", default="0:20")
    ap.add_argument("--method", choices=tuple(GRASPS), default="agpp",
                    help="b0: detector score, no check; agpp: our ranking of refined grasps and the wrist check; "
                         "agpp_det: our ranking of the detector's own grasps and the wrist check; agpp_pile: the same "
                         "with a new image after a failed lift; agpp_guard: and a descent that stops when the hand "
                         "presses on something")
    ap.add_argument("--dev", default="results/pool_ref,results/pool_det", help="runs the ranking is fit on")
    ap.add_argument("--dev-data", default="../data/server/results/b0_m045_v2")
    ap.add_argument("--tables", default=None, help="folder with each --dev run's rank.table() saved as tab_<run>.npz, to skip building it")
    ap.add_argument("--queue", default=None, help="detector service queue for the images after the first")
    ap.add_argument("--only", default=None)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    QUEUE = a.queue
    for s in ("piles", "scenes"):
        os.makedirs(os.path.join(a.out, s), exist_ok=True)
    seeds = range(*map(int, a.seeds.split(":")))
    if a.cmd == "piles":
        obs = objects(a.objects)
        for i, (job, r, err) in enumerate(farm.run(make_pile, [(s, obs, a.out) for s in seeds], a.jobs), 1):
            print(f"  {i}/{len(seeds)} {r if r else err}", flush=True)
        return
    tags = [f"pile{s:03d}" for s in seeds if os.path.exists(os.path.join(a.out, "piles", f"pile{s:03d}.npz"))]
    if a.only:
        tags = [t for t in tags if t in a.only.split(",")]
    parts = os.path.join(a.out, f"{a.method}.jsonl")
    done = {r["tag"] for r in map(json.loads, open(parts)) if "error" not in r} if os.path.exists(parts) else set()
    todo = [t for t in tags if t not in done]
    print(f"{a.method}: {len(tags)} piles, {len(done)} done, {len(todo)} to run", flush=True)
    global TAB
    if a.method not in DET_SCORE and todo:
        if a.tables:
            ps = [np.load(os.path.join(a.tables, f"tab_{r.split('@')[0].replace('results/', '').replace('/', '_')}.npz"))
                  for r in a.dev.split(",")]
            TAB = {k: np.concatenate([q[k] for q in ps]) for k in ("X", "C", "y", "name")}
        else:
            TAB = K.table(a.dev, a.dev_data)
    with open(parts, "a") as f:
        jobs = [(os.path.join(a.out, "piles", t + ".npz"), a.out, a.method) for t in todo]
        for i, (job, r, err) in enumerate(farm.run(clear, jobs, a.jobs, limit=7200), 1):
            r = r or dict(tag=os.path.basename(job[0])[:-4], method=a.method, error=err)
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            print(f"  {i}/{len(todo)} {r['tag']} {r.get('cleared')}/{r.get('n')} {r.get('t', 0):.0f} s "
                  f"{r.get('error', '')}", flush=True)
    rows = [r for r in map(json.loads, open(parts)) if "error" not in r]
    c, n, t = sum(r["cleared"] for r in rows), sum(r["n"] for r in rows), sum(r["t"] + r["wait"] for r in rows)
    print(f"{a.method}: {c}/{n} objects in the bin ({100 * c / max(n, 1):.0f}%), {t / max(c, 1):.1f} s per object")


if __name__ == "__main__":
    main()
