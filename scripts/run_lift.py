"""Lift at once, read the wrist on the way up, and fix a bad lift without resetting the arm.

  clean lift      the hand carries the weight within 2 cm: straight on to the bin
  failing lift,   more than half of the weight in the hand: down again, tip the object up about its heavy end with the
                  hand turning along, then lift it off. The weight then hangs closer to under the fingers
  failing lift,   less than half: let go and take the next best grasp for the weight just felt, straight from there

After a tip the wrist also says if the object turned in the hand. Then the hand goes back the way it came and takes the
next grasp. Everything uses the first image. The detector alone (--first b0) keeps the hand level and gets the next
best score when the same wrist check says the lift is failing.

    python scripts/run_lift.py --out results/lift_dev --jobs 14
"""
import argparse
import json
import os
import sys
import time
import traceback
import zlib

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")        # one thread per worker, the workers already fill the cores

import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import run_b0 as B  # noqa: E402
import run_loop as RL  # noqa: E402
import run_m3 as M3  # noqa: E402
import run_pool as RP  # noqa: E402
import run_tries as RT  # noqa: E402
from anygrasp_pp import farm  # noqa: E402
from anygrasp_pp import feel  # noqa: E402
from anygrasp_pp import m2 as M2  # noqa: E402
from anygrasp_pp import rank as K  # noqa: E402
from anygrasp_pp import robot as RB  # noqa: E402
from anygrasp_pp import scene as S  # noqa: E402

W = RL.W
DT = 0.01                # the lift is steered in steps of this [s]
UP = np.array([0.0, 0.0, 1.0])

# first centimeters of the lift
RISE_V, RISE_A = 0.015, 0.15          # [m/s, m/s^2]
CUTS = ((0.01, 0.60), (0.02, 0.96))   # at this height [m] a good lift carries at least this share of the weight
T_READ = 0.15            # stop and read this long when it is failing [s]
HALF = 0.5               # below this share the object isn't worth tipping
FILTER = 0.03            # low pass on the wrist [s]

# tipping
TIP_MAX, TIP_V, TIP_A = np.radians(60), 0.5, 0.5     # [rad, rad/s, rad/s^2]
GIVE, GIVE_MAX = 0.4, np.radians(20)  # the hand gives way to the twist it feels [rad/s per N m, rad]
LOW = 0.02               # cloud points below this height can be the edge the object turns about [m]
LIFT_V, LIFT_A = 0.1, 0.2             # [m/s, m/s^2]
TURNED = 40              # turn in the hand seen by the wrist that counts as lost [deg]
HANGS = 0.7              # the hand has to carry at least this share after a tip

# between two grasps and on the way to the bin
T_LET_GO, T_BACK_OFF = 0.3, 0.6       # [s]
CARRY_SPEED = 1.5        # times B0's carry
V_MAX = np.array([2.175] * 4 + [2.61] * 3)           # joint speed limits of the arm [rad/s]
JOINT_V = 1.5            # fastest joint on the way to the next grasp [rad/s]
# best grasp below this: our own sampled grasps are added. 0 (never) is the version on the page: at 0.3 the main
# objects gained nothing and the new ones lost 11 of 210 (OBS-001, Dec 5)
P_LOW = float(os.environ.get("P_LOW", 0.0))
MODELS = {}              # object -> ranking fit without that object, filled before the workers start


def ik_step(arm, m, mj, dk, q0, p, R, n=4):
    """A few damped least squares steps from the last joint angles, for a target one step away."""
    dk.qpos[:] = 0
    dk.qpos[arm.qadr] = q0
    Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(n):
        mj.mj_kinematics(m, dk)
        mj.mj_comPos(m, dk)
        x, X = dk.site_xpos[arm.tcp], dk.site_xmat[arm.tcp].reshape(3, 3)
        e = np.r_[p - x, 0.5 * sum(np.cross(X[:, i], R[:, i]) for i in range(3))]
        if np.abs(e).max() < 2e-5:
            break
        mj.mj_jacSite(m, dk, Jp, Jr, arm.tcp)
        J = np.vstack([Jp[:, arm.dadr], Jr[:, arm.dadr]])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
        dk.qpos[arm.qadr] = np.clip(dk.qpos[arm.qadr] + dq, arm.lo + 0.01, arm.hi - 0.01)
    return dk.qpos[arm.qadr].copy(), np.abs(e[:3]).max() < 1e-3 and np.abs(e[3:]).max() < 0.01


def table_edge(obj, p, u):
    """Distance from p to the outermost low point of the cloud in direction u: the object turns about that edge."""
    q = obj[obj[:, 2] < max(LOW, obj[:, 2].min() + 0.004)]
    if len(q) < 20:
        q = obj
    s = np.sort((q[:, :2] - p[:2]) @ u[:2])
    return float(s[int(0.995 * (len(s) - 1))])


class Lift(M3.Trial):
    def close(self, gr, q0, t_reach=B.T_REACH):
        """Reach, descend, close. Same motions as B0."""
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
        t0 = d.time
        while d.time - t0 < B.T_DESCEND:
            q, qd, qdd = B.along(descend, B.T_DESCEND, d.time - t0)
            self.step(q, qd, RB.grip_ctrl_open(w), qdd)
        t0 = d.time
        while d.time - t0 < B.T_CONVERGE:
            self.step(gr["q_g"], np.zeros(7), RB.grip_ctrl_open(w))
            if np.linalg.norm(arm.tcp_pose(d)[0] - gr["p_g"]) < 1e-3 and np.abs(d.qvel[arm.dadr]).max() < 1e-2:
                break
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
        self.F, self.M = 0.0, np.zeros(3)     # filtered vertical force and moment of the hand on the object
        self.path = []

    def go(self, p, R):
        """One step of the hand to the pose (p, R), and the wrist reading after it. False if the arm can't follow."""
        q, ok = ik_step(self.arm, self.m, self.mj, self.dk, self.q, p, R)
        if not ok or np.abs(q - self.q).max() > 0.05:
            q, ok = self.q, False
        v = (q - self.q) / DT
        a = np.clip((v - self.v) / DT, -5, 5)
        grip, n = RB.grip_ctrl_closing(self.w, 1e9), int(round(DT / self.m.opt.timestep))
        for k in range(n):
            s = (k + 1) / n
            self.step(self.q + s * (q - self.q), self.v + s * (v - self.v), grip, a)
            self.track(self.log)
        self.q, self.v = q, v
        self.path.append(q)
        x, _ = self.arm.tcp_pose(self.d)
        F, M = self.hand_wrench(x)
        self.read = np.r_[F + self.rng.normal(0, RL.NOISE_F, 3), M + self.rng.normal(0, RL.NOISE_M, 3), x]
        self.F += (self.read[2] - self.F) * DT / FILTER
        self.M += (self.read[3:6] - self.M) * DT / FILTER
        return ok

    def rise(self, gr, obj):
        """The first 2 cm of the lift. Returns (clean, share of the weight in the hand, CoM belief). A failing lift ends
        with the object back on the table."""
        self.phase("lift")
        z, v, cuts, reads, clean = 0.0, 0.0, list(CUTS), [], True
        prior = M2.com_prior(obj)[0]
        while cuts and clean:
            v = min(RISE_V, v + RISE_A * DT)
            z += v * DT
            self.go(gr["p_g"] + z * UP, gr["R_g"])
            reads.append(self.read)
            while cuts and z >= cuts[0][0]:
                clean &= self.F >= cuts.pop(0)[1] * W
        x, R = self.arm.tcp_pose(self.d)
        self.z, self.vz = z, v
        if clean:
            c = x[:2] + np.array([-self.M[1], self.M[0]]) / max(self.F, 0.1)
            self.com_hand = R.T @ (np.r_[c, prior[2] + z] - x)
            return True, 1.0, None
        hold = []
        for _ in range(int(round(T_READ / DT))):
            v = max(0.0, v - 0.5 * DT)
            z += v * DT
            self.go(gr["p_g"] + z * UP, gr["R_g"])
            hold.append(self.read)
        hold = np.array(hold[len(hold) // 3:])
        r = np.r_[np.array(reads[len(reads) // 2:])[::4], hold[::4]]
        t = np.r_[np.ones(len(r) - len(hold[::4])), np.full(len(hold[::4]), 2.0)]     # moving, then still
        bel = feel.belief(t, r[:, :3], r[:, 3:6], r[:, 6:], obj[::max(1, len(obj) // 4000)], W)
        self.com = feel.mean(*bel) if bel is not None else prior[:2]
        x, R = self.arm.tcp_pose(self.d)
        self.com_hand = R.T @ (np.r_[self.com, prior[2] + z] - x)
        v = 0.0
        while z > 0.0015:
            v = min(RISE_V, v + 0.3 * DT, np.sqrt(0.6 * max(z - 0.001, 1e-5)))
            z -= v * DT
            self.go(gr["p_g"] + z * UP, gr["R_g"])
        self.z = z
        return False, float(np.median(hold[:, 2]) / W), bel

    def tip(self, gr, obj):
        """Turn hand and object together about the heavy end, then lift them off. Returns the TCP pose."""
        self.phase("tip up")
        self.down = len(self.path)            # from here the way back starts
        p0, R0 = gr["p_g"] + self.z * UP, gr["R_g"]
        r = np.r_[self.com - p0[:2], 0.0]
        u = r / max(np.linalg.norm(r), 1e-6)
        edge = self.pivot(obj, p0, u, r)
        axis = np.cross(UP, u)
        turn = lambda a: Rot.from_rotvec(axis * a).as_matrix()      # noqa: E731
        th, give, rate, hangs = 0.0, 0.0, 0.0, 0
        while th < TIP_MAX and hangs < 5:
            rate = min(TIP_V * min(1, np.sqrt(max(TIP_MAX - th, 0) / 0.1) + 0.05), rate + TIP_A * DT)
            m = self.M @ axis
            g = np.clip(give - GIVE * m * DT, -GIVE_MAX, GIVE_MAX)
            if not self.go(edge + turn(th + rate * DT) @ (p0 - edge), turn(th + rate * DT + g) @ R0):
                break
            th, give = th + rate * DT, g
            hangs = hangs + 1 if self.F > 0.95 * W and m > -0.02 and th > 0.05 else 0
        return self.up(edge + turn(th) @ (p0 - edge), lambda g: turn(th + g) @ R0, give, axis, th)

    def pivot(self, obj, p0, u, r):
        """Where the object turns: its edge on the table beyond the CoM."""
        return np.r_[p0[:2] + max(table_edge(obj, p0, u), np.linalg.norm(r) + 0.005, 0.02) * u[:2], 0.0]

    def up(self, p, pose, give, axis, th):
        """Straight up after a tip, still giving way to the twist."""
        self.phase("lift")
        self.v = np.zeros(7)
        top, v, R = max(p[2], self.path_low) + 0.05, 0.0, pose(give)
        while p[2] < top - 1e-4:
            v = min(LIFT_V * min(1, np.sqrt((top - p[2]) / 0.02) + 0.03), v + LIFT_A * DT)
            g = give - GIVE * (self.M @ axis) * DT if abs(th + give) < np.radians(80) else give
            if self.go(p + v * DT * UP, pose(g)):
                R, give = pose(g), g
            elif not self.go(p + v * DT * UP, R):
                break
            p = p + v * DT * UP
        return p, R

    def straight(self, gr):
        """The rest of a clean lift, without a stop."""
        p, v, top = gr["p_g"] + self.z * UP, self.vz, gr["p_g"][2] + B.LIFT_H
        while p[2] < top - 1e-4:
            v = min(LIFT_V * min(1, np.sqrt((top - p[2]) / 0.02) + 0.03), v + LIFT_A * DT)
            if not self.go(p + v * DT * UP, gr["R_g"]):
                break
            p = p + v * DT * UP
        return p, gr["R_g"]

    def turned(self):
        """Turn of the object in the hand since its weight was felt [deg], from where the weight hangs now."""
        if self.F < HANGS * W:
            return 180.0
        x, R = self.arm.tcp_pose(self.d)
        seen = np.array([-self.M[1], self.M[0]]) / self.F
        a = np.arange(-60, 61)
        c = Rot.from_rotvec(np.outer(np.radians(a), [0, 1.0, 0])).apply(self.com_hand) @ R.T
        return float(abs(a[np.argmin(np.linalg.norm(c[:, :2] - seen, axis=1) + 1e-4 * np.abs(a))]))

    def back_down(self):
        """The way back to the table, twice as fast."""
        self.phase("back")
        qs, n = self.path[self.down:][::-2], int(round(DT / self.m.opt.timestep))
        grip, v0 = RB.grip_ctrl_closing(self.w, 1e9), np.zeros(7)
        for a, b in zip(qs[:-1], qs[1:]):
            v = (b - a) / DT
            for k in range(n):
                s = (k + 1) / n
                self.step(a + s * (b - a), v0 + s * (v - v0), grip)
            v0 = v
        self.q = qs[-1]

    def let_go(self, gr):
        """Open and back off along the approach. Returns the joint angles there."""
        self.phase("next grasp")
        d = self.d
        t0 = d.time
        while d.time - t0 < T_LET_GO:
            self.step(self.q, np.zeros(7), RB.MAX_OPEN / 2)
        x, _ = self.arm.tcp_pose(d)
        qs = B.line_qs(self.arm, self.dk, x, x - B.PRE * gr["R_g"][:, 2], gr["R_g"], self.q)
        t0 = d.time
        while d.time - t0 < T_BACK_OFF:
            q, qd, qdd = B.along(qs, T_BACK_OFF, d.time - t0)
            self.step(q, qd, RB.MAX_OPEN / 2, qdd)
        return qs[-1]

    def bin_path(self, p, R):
        """Way to the bin for the hand pose after the lift: straight lines if the arm can, else through joint space.
        Returns (segments, hand rotation over the bin) or None."""
        yaws = sorted(range(-165, 181, 15), key=lambda y: (y % 45 != 0, abs(y), y < 0))
        turned = lambda y: Rot.from_euler("z", y, degrees=True).as_matrix() @ R                  # noqa: E731
        for y in yaws:
            segs = B.carry_path(self.arm, self.dk, p, R, turned(y), self.q)
            if segs:
                return segs, turned(y)
        for y in sorted(yaws, key=abs):
            q, ok, _, _ = self.arm.ik(self.dk, S.BIN_CENTER + B.BIN_ABOVE * UP, turned(y), self.q)
            if ok:
                top = np.r_[p[:2], S.TABLE_Z + B.BIN_ABOVE]
                s = np.linspace(0, 1, 21)
                up, ok = B.path_qs(self.arm, self.dk, [p + a * (top - p) for a in s], [R] * len(s), self.q)
                q0 = up[-1] if ok else self.q
                return ([(up, B.T_UP)] if ok else []) + [(q0 + s[:, None] * (q - q0), B.T_CARRY_JOINT)], turned(y)
        return None

    def carry(self, p, R, speed=CARRY_SPEED):
        """Carry to the bin, put it in, and judge as in run_b0."""
        d, arm, log = self.d, self.arm, self.log
        grip = RB.grip_ctrl_closing(self.w, 1e9)
        way = self.bin_path(p, R)
        if way is None:
            return dict(success=False, outcome="no way to the bin")
        self.phase("carry")
        segs, R_b = way
        for qs, T in segs:
            fastest = 1.875 * np.abs(np.diff(qs, axis=0)).max(0) * (len(qs) - 1) / (0.8 * V_MAX)
            T = max(T / speed, float(fastest.max())) if speed > 1 else T
            t0 = d.time
            while d.time - t0 < T:
                q, qd, qdd = B.along(qs, T, d.time - t0)
                self.step(q, qd, grip, qdd)
                self.track(log)
        self.phase("place")
        p_b = S.BIN_CENTER + B.BIN_ABOVE * UP
        low = min(max(0.0, B.lowest_point(self.m, d, self.obj_geoms) - (S.TABLE_Z + B.RELEASE_CLEAR)),
                  B.BIN_ABOVE - 0.05)
        lower = B.line_qs(arm, self.dk, p_b, p_b - low * UP, R_b, segs[-1][0][-1])
        t0 = d.time
        while d.time - t0 < B.T_LOWER:
            q, qd, qdd = B.along(lower, B.T_LOWER, d.time - t0)
            self.step(q, qd, grip, qdd)
        self.phase("release")
        t0 = d.time
        while d.time - t0 < B.T_RELEASE:
            self.step(lower[-1], np.zeros(7), RB.MAX_OPEN / 2)
        away = B.line_qs(arm, self.dk, p_b - low * UP, p_b + (B.RETRACT_H - low) * UP, R_b, lower[-1])
        t0 = d.time
        while d.time - t0 < B.T_RETRACT:
            q, qd, qdd = B.along(away, B.T_RETRACT, d.time - t0)
            self.step(q, qd, RB.MAX_OPEN / 2, qdd)
        t0 = d.time
        while d.time - t0 < B.T_AFTER:
            self.step(away[-1], np.zeros(7), RB.MAX_OPEN / 2)
        n = d.ncon
        g1, g2 = d.contact.geom1[:n], d.contact.geom2[:n]
        other = np.where(self.is_obj[g1], g2, g1)[self.is_obj[g1] ^ self.is_obj[g2]]
        held = bool(np.isin(other, list(arm.pad_geoms | arm.finger_mesh | {arm.palm})).any())
        in_bin = bool(S.in_bin(d.xipos[self.obj], free_of_hand=not held))
        tilted = log["tilt_max"] > B.MAX_TILT
        ok = in_bin and not log["dropped"] and not tilted
        return dict(success=ok, in_bin=in_bin, outcome="success" if ok else "turned in hand" if tilted
                    else "dropped" if log["dropped"] else "missed the bin")


def plan_near(T, c, q0):
    """Plan a grasp from where the arm is now. Both closing directions are the same grasp, the shorter move wins."""
    best = None
    for flip in (False, True):
        R = c["R"].copy()
        if flip:
            R[:, 1:] *= -1
        p, R_g = RB.grasp_to_tcp(R, c["t"], c["depth"])
        for seed in (q0, RB.Q_READY):
            q_pre, ok1, _, _ = T.arm.ik(T.dk, p - B.PRE * R_g[:, 2], R_g, seed)
            q_g, ok2, _, _ = T.arm.ik(T.dk, p, R_g, q_pre)
            _, ok3, _, _ = T.arm.ik(T.dk, p + B.LIFT_H * UP, R_g, q_g)
            if ok1 and ok2 and ok3:
                move = float(np.abs(q_pre - q0).max())
                if best is None or move < best["move"]:
                    best = dict(p_g=p, R_g=R_g, q_pre=q_pre, q_g=q_g, width=c["open"] - 0.01, move=move)
                break
    return best


class Chooser:
    """Grasps of the first image, ranked again whenever a lift has told more about the weight."""

    def __init__(self, T, scene, grasps, first, model):
        self.T, self.scene, self.grasps, self.first, self.model = T, scene, grasps, first, model
        self.cands, self.obj = RP.pool(scene, grasps, kind="as_detected" if first == "b0" else "refined")
        self.full = first == "b0"             # our own sampled grasps can't be added (anymore)
        self.beliefs, self.tried = [], []

    def score(self, cs):
        if self.first == "b0":
            return np.array([c["score"] for c in cs])
        if not self.beliefs:
            return np.asarray(self.model.first(cs, self.obj))
        c, w = RT.fuse(self.beliefs)
        com = np.c_[c, np.full(len(c), M2.com_prior(self.obj)[0][2])]
        return np.asarray(self.model.known(cs, self.obj, com, w))

    def next(self):
        """(index, plan, score) of the best grasp not tried yet, plan None if there is none."""
        sc = self.score(self.cands) if self.cands else np.zeros(0)
        i, gr = RL.pick(self.T, self.cands, sc, self.tried) if self.cands else (None, None)
        if not self.full and (gr is None or sc[i] < P_LOW):
            self.full = True
            more, _ = RP.pool(self.scene, self.grasps, kind="sampled")
            if more:
                self.cands = self.cands + more
                sc = np.r_[sc, self.score(more)]
                i, gr = RL.pick(self.T, self.cands, sc, self.tried)
        return i, gr, None if gr is None else float(sc[i])


def run_scene(args):
    tr, data, out, first, n_tries = args
    rec = dict(tr, first=first, tries=[])
    try:
        T = Lift(tr, data, out)
        T.rng = np.random.default_rng(zlib.crc32(("wrist|" + tr["tag"]).encode()))
        scene = dict(np.load(os.path.join(data, "scenes", tr["tag"] + ".npz")))
        grasps = np.load(os.path.join(data, "cache", "gsnet", tr["tag"] + ".npz"))["grasps"]
        t0, c0 = T.d.time, time.perf_counter()
        ch = Chooser(T, scene, grasps, first, MODELS.get(tr["name"]))
        i, gr, p = ch.next()
        rec["t_plan"] = time.perf_counter() - c0
        if gr is None:
            return dict(rec, success=False, outcome="no reachable grasp", t=0.0)
        q0, t_reach = RB.Q_CAPTURE, B.T_REACH
        for n in range(n_tries):
            T.close(gr, q0, t_reach)
            T.path_low = gr["p_g"][2]
            ch.tried.append((gr["p_g"], gr["R_g"][:, 1]))
            clean, share, bel = T.rise(gr, ch.obj)
            e = dict(k=i, p=p, kind=ch.cands[i]["kind"], clean=bool(clean), share=share, tipped=False)
            rec["tries"].append(e)
            good = clean
            if clean:
                pose = T.straight(gr)
            elif first != "b0" and share >= HALF:
                pose = T.tip(gr, ch.obj)
                e.update(tipped=True, turned=T.turned())
                good = e["turned"] <= TURNED
            e.update(tilt=T.log["tilt_max"], pads=T.log["pads"], good=bool(good), t=T.d.time - t0)
            if good:
                rec.update(T.carry(*pose), tilt=T.log["tilt_max"])
                break
            if n + 1 == n_tries:
                break
            if e["tipped"]:
                T.back_down()
            if bel is not None:
                ch.beliefs.append(bel)
            c0 = time.perf_counter()
            i, g2, p = ch.next()
            e["t_plan"] = time.perf_counter() - c0
            if g2 is None:
                break
            q0 = T.let_go(gr)
            gr = plan_near(T, ch.cands[i], q0) or g2
            t_reach = max(0.8, 1.875 * np.abs(gr["q_pre"] - q0).max() / JOINT_V)
        rec.setdefault("success", False)
        rec.setdefault("outcome", "gave up")
        T.finish_phase()
        return dict(rec, t=T.d.time - t0, phases=T.phase_durations)
    except Exception as e:
        return dict(rec, success=False, outcome="error", error=repr(e)[:300], trace=traceback.format_exc()[-800:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/server/results/b0_m045_v2", help="folder with scenes/ and cache/")
    ap.add_argument("--dev", default="results/pool_ref,results/pool_det", help="runs the ranking is fit on")
    ap.add_argument("--dev-data", default="../data/server/results/b0_m045_v2", help="their scenes")
    ap.add_argument("--tables", default=None, help="folder with each --dev run's rank.table() saved as tab_<run>.npz, "
                    "to skip building it")
    ap.add_argument("--first", choices=("agpp", "b0"), default="agpp")
    ap.add_argument("--tries", type=int, default=3, help="grasps per scene at most")
    ap.add_argument("--out", required=True)
    ap.add_argument("--final-set", default="results/objects/final_set.csv", help="objects to run")
    ap.add_argument("--seeds", default="0:6")
    ap.add_argument("--only", default=None, help="comma-separated tags")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    trs = B.trials(a.final_set, range(*map(int, a.seeds.split(":"))))
    if a.only:
        trs = [t for t in trs if t["tag"] in a.only.split(",")]
    parts = os.path.join(a.out, "parts.jsonl")
    done = {r["tag"] for r in map(json.loads, open(parts)) if "error" not in r} if os.path.exists(parts) else set()
    todo = [t for t in trs if t["tag"] not in done]
    print(f"{a.first}: {len(trs)} scenes, {len(done)} done, {len(todo)} to run", flush=True)
    if a.first == "agpp" and todo:
        if a.tables:
            tabs = [np.load(os.path.join(a.tables, "tab_" + r.partition("@")[0].replace("results/", "").replace("/", "_")
                                          + ".npz")) for r in a.dev.split(",")]
            tab = {k: np.concatenate([q[k] for q in tabs]) for k in ("X", "C", "y", "name")}
        else:
            tab = K.table(a.dev, a.dev_data)
        for name in sorted({t["name"] for t in todo}):
            MODELS[name] = K.Model(tab, name)
    with open(parts, "a") as f:
        jobs = [(t, a.data, a.out, a.first, a.tries) for t in todo]
        for i, (job, r, err) in enumerate(farm.run(run_scene, jobs, a.jobs), 1):
            r = r or dict(job[0], first=a.first, success=False, outcome="error", error=err)
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            if i % 10 == 0 or "error" in r or i == len(todo):
                print(f"  {i}/{len(todo)} {r.get('error', '')}", flush=True)
    rows = [r for r in map(json.loads, open(parts)) if "error" not in r]
    ok, t = [r for r in rows if r["success"]], sum(r["t"] for r in rows)
    for k in range(1, a.tries + 1):
        print(f"within {k} grasps: {sum(len(r['tries']) <= k for r in ok)}/{len(rows)}")
    print(f"robot time {t / max(len(rows), 1):.1f} s per scene, {t / max(len(ok), 1):.1f} s per object in the bin")


if __name__ == "__main__":
    main()
