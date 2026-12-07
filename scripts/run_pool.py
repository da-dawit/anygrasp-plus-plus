"""Run every checked grasp of a scene, each from the same start, with the 2 cm test lift in front.

A grasp that doesn't lift the object in the test lift is a failure and stops there; the others are carried to the bin
and judged as in run_b0. Logged for each grasp: pose, M2 features, outcome, the wrist wrench during the test lift, and
the joint torques at the hover pose and during the hold. The true CoM and the table contact are saved too, only for
fitting and checking.

--pool as_detected: the detector's grasps with cloud widths. --pool refined: leveled and deeper (aim.refined).
--pool sampled: our own grasps all over the object (aim.sampled). --pool wide: refined and sampled.

    GSO_MODELS=$PWD/../data/linux_models/gso YCB_MODELS=$PWD/../data/linux_models/ycb B0_MASS=0.45 \
      python scripts/run_pool.py --out results/pool_dev --jobs 14
"""
import argparse
import json
import os
import sys
import traceback
import zlib

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")        # one thread per worker, the workers already fill the cores

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import run_b0 as B  # noqa: E402
import run_m3 as M3  # noqa: E402
from anygrasp_pp import aim as A  # noqa: E402
from anygrasp_pp import farm  # noqa: E402
from anygrasp_pp import m2 as M2  # noqa: E402
from anygrasp_pp import physics as P  # noqa: E402
from anygrasp_pp import robot as RB  # noqa: E402
from anygrasp_pp import scene as S  # noqa: E402
from anygrasp_pp.rig_trial import a_peak  # noqa: E402

N_PARENTS = 200          # detector grasps checked per image
NEAR_DIST, NEAR_DEG = 0.02, 30        # a detector grasp this close counts as similar to a sampled one [m, deg]
EVERY = 25               # log every 25 steps (20 Hz)
HOVER = 0.5              # pause at the hover pose, the arm has to stand still for the torque reading [s]
TARE_STEPS = 50          # joint torques averaged over the last 0.1 s of the pause


def plan(arm, dk, c):
    """IK for pre-grasp, grasp, lift and bin, trying both closing directions. None if the arm can't do it."""
    for flip in (False, True):
        R = c["R"].copy()
        if flip:
            R[:, 1:] *= -1
        p_g, R_g = RB.grasp_to_tcp(R, c["t"], c["depth"])
        a = R_g[:, 2]
        q_pre, ok1, _, _ = arm.ik(dk, p_g - B.PRE * a, R_g, RB.Q_READY)
        if not ok1:
            continue
        q_g, ok2, _, _ = arm.ik(dk, p_g, R_g, q_pre)
        if not ok2:
            continue
        q_l, ok3, _, _ = arm.ik(dk, p_g + [0, 0, B.LIFT_H], R_g, q_g)
        if not ok3:
            continue
        for yaw in B.BIN_YAWS:
            c_, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
            R_b = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.0]]) @ R_g
            q_b, ok4, _, _ = arm.ik(dk, S.BIN_CENTER + [0, 0, B.BIN_ABOVE], R_b, q_l)
            if ok4:
                return dict(p_g=p_g, R_g=R_g, R_b=R_b, q_pre=q_pre, q_g=q_g, q_l=q_l, q_b=q_b, flip=flip,
                            width=c["open"] - 0.01, score=c["score"], depth=c["depth"], index=c["parent"],
                            approach_deg=float(np.degrees(np.arccos(-a[2]))))
    return None


def features(c, obj, prior, mass, parent_width):
    """M2's features. Score and width are the detector's own values."""
    c0, V, half = prior
    p_g, R_g = RB.grasp_to_tcp(c["R"], c["t"], c["depth"])
    ds, info = M2.predicted_dstar(obj, p_g, R_g, c["open"], mass, accel=a_peak())
    axis = R_g[:, 1]
    ph = float(np.ravel(P.p_hold_uniform(p_g, axis, c0, V, half, mass, ds=ds))[0]) if ds > 0 else 0.0
    return dict(dstar_pred=ds, d_vis=float(abs(P.lever_arm(p_g, axis, c0)[0])), p_hold=ph, score=c["score"],
                approach_deg=float(np.degrees(np.arccos(-R_g[2, 2]))), width=float(min(parent_width, 0.1)),
                depth=c["depth"], n_left=info["n_left"], n_right=info["n_right"])



_WORLD = [None, None, None, None]


def world_cloud(scene):
    """The image's scene cloud in the world frame, kept for the last image: every object of an image is checked
    against it (keyed by the arrays themselves, held here, so a new image can't match)."""
    key = (scene["scene_points"], scene["R_wc"], scene["p_wc"])
    if any(a is not b for a, b in zip(_WORLD, key)):
        _WORLD[:] = [*key, scene["scene_points"] @ scene["R_wc"].T + scene["p_wc"]]
    return _WORLD[3]

def pool(scene, grasps, mass=B.MASS_KG, n_parents=N_PARENTS, kind="refined"):
    """Checked grasps of one image with their features, and the object's cloud (world frame)."""
    Rw, tw = S.grasps_to_world(grasps, scene["R_wc"], scene["p_wc"])
    ok = np.flatnonzero(S.approach_ok_world(Rw, B.D3_DEG) & (tw[:, 2] > S.TABLE_Z + 0.005))
    obj = M2.object_points(scene["points"] @ scene["R_wc"].T + scene["p_wc"])
    if len(obj) < 10 or (len(ok) == 0 and kind not in ("sampled", "wide")):
        return [], obj
    scene_w = world_cloud(scene)
    args = (Rw[ok], tw[ok]), grasps[ok, 0], grasps[ok, 3], grasps[ok, 2], obj, scene_w
    cands = []
    if kind in ("as_detected", "both"):
        cands += A.candidates(*args, n_parents=n_parents)[0]
    if kind in ("refined", "both", "wide") and len(ok):
        cands += A.refined(*args, n_parents=n_parents)
    prior = M2.com_prior(obj)
    for c in cands:
        c["parent"] = int(ok[c["parent"]])
        c["f"] = features(c, obj, prior, mass, grasps[c["parent"], 1])
    if kind in ("sampled", "wide"):
        tips = tw + Rw[:, :, 0] * grasps[:, 3:4]
        for c in A.sampled(obj, scene_w):
            # the detector's opinion: its best score for a similar grasp, 0 if it has none
            near = np.flatnonzero((np.linalg.norm(tips - c["tip"], axis=1) < NEAR_DIST)
                                  & (np.abs(Rw[:, :, 1] @ c["R"][:, 1]) > np.cos(np.radians(NEAR_DEG))))
            c["parent"] = int(near[np.argmax(grasps[near, 0])]) if len(near) else -1
            c["score"] = float(grasps[c["parent"], 0]) if len(near) else 0.0
            c["f"] = features(c, obj, prior, mass, c["thick"] + A.MARGIN)
            cands.append(c)
    return cands, obj


class Recorder:
    """Reads the state after every step: joint torques before the fingers close, then the test lift at 20 Hz."""

    def __init__(self):
        self.T, self.phase = None, None
        self.reset()

    def attach(self, T):
        self.T = T
        T.hover = HOVER
        self.fingers = [T.m.jnt_qposadr[T.m.joint(j).id] for j in ("finger_joint1", "finger_joint2")]

    def reset(self):
        self.n, self.tare, self.rows = 0, [], []

    def __call__(self, m, d):
        T = self.T
        if T is None:
            return
        if self.phase == "tare":             # standing still at the hover pose, nothing touched yet
            self.tare.append(np.concatenate([d.qpos[T.arm.qadr], d.ctrl[T.arm.act]]))
            del self.tare[:-TARE_STEPS]
        elif self.phase == "test lift":
            self.n += 1
            if self.n % EVERY:
                return
            p, R = T.arm.tcp_pose(d)
            F, M = T.hand_wrench(p)
            N, cop = self.table(m, d)
            self.rows.append(np.concatenate([[self.n * m.opt.timestep], F, M, p, R.ravel(), d.qpos[T.arm.qadr],
                                             d.ctrl[T.arm.act], d.xipos[T.obj], d.xmat[T.obj], [N], cop,
                                             [d.qpos[self.fingers].sum()]]))

    def table(self, m, d):
        """Vertical table force on the object and where it acts."""
        T, N, s = self.T, 0.0, np.zeros(3)
        for i in range(d.ncon):
            c = d.contact[i]
            if not (T.is_obj[c.geom1] ^ T.is_obj[c.geom2]):
                continue
            if T.is_hand[c.geom2 if T.is_obj[c.geom1] else c.geom1]:
                continue
            T.mj.mj_contactForce(m, d, i, T.f6)
            fw = c.frame.reshape(3, 3).T @ T.f6[:3]
            fz = fw[2] if T.is_obj[c.geom2] else -fw[2]
            N += fz
            s += fz * c.pos
        return N, s / N if N > 1e-6 else np.full(3, np.nan)


COLS = dict(t=1, F=3, M=3, p=3, R=9, q=7, tau=7, com=3, obj_R=9, table_N=1, table_p=3, opening=1)


def split(rows):
    """Log array -> dict of its columns."""
    out, i = {}, 0
    for k, n in COLS.items():
        if i >= rows.shape[1]:
            break
        out[k] = rows[:, i] if n == 1 else rows[:, i:i + n]
        i += n
    return out


def run_scene(args):
    tr, data, out, kind, most = args
    rows, traces = [], {}
    try:
        rec = Recorder()
        T = M3.Trial(tr, data, out, hook=rec)
        rec.attach(T)
        start = T.mj.MjData(T.m)
        T.mj.mj_copyData(start, T.m, T.d)
        scene = dict(np.load(os.path.join(data, "scenes", tr["tag"] + ".npz")))
        grasps = np.load(os.path.join(data, "cache", "gsnet", tr["tag"] + ".npz"))["grasps"]
        cands, _ = pool(scene, grasps, kind=kind)
        if most and len(cands) > most:       # half from the third closest to the visible center, half from all
            rng = np.random.default_rng(zlib.crc32(("subset|" + tr["tag"]).encode()))
            order = np.argsort([c["f"]["d_vis"] for c in cands])
            near = rng.choice(order[:max(most, len(order) // 3)], most // 2, replace=False)
            rest = rng.choice(np.setdiff1d(order, near), most - most // 2, replace=False)
            cands = [cands[i] for i in sorted(np.r_[near, rest])]
        for k, c in enumerate(cands):
            row = dict(tr, k=k, parent=c["parent"], thick=c["thick"], open=c["open"], inner=c["inner"],
                       sweep_hits=c["sweep_hits"], kind=c["kind"], deeper=c.get("deeper", 0.0),
                       R=c["R"].tolist(), t=c["t"].tolist(), obj_com=start.xipos[T.obj].tolist(), **c["f"])
            rows.append(row)
            gr = plan(T.arm, T.dk, c)
            row["reachable"] = gr is not None
            if gr is None:
                continue
            T.mj.mj_copyData(T.d, T.m, start)
            rec.reset()
            res = T.grasp_and_test(gr, RB.Q_CAPTURE)
            log = res["log"]
            row.update(flip=gr["flip"], p_g=gr["p_g"].tolist(), R_g=gr["R_g"].tolist(),
                       lever_arm_cm=log["lever_arm_cm"], pads=log["pads_on_object"], tcp_error_mm=log["tcp_error_mm"],
                       tilt_test=log["tilt_max"], dropped_test=log["dropped"], lifted=bool(res["lifted"]),
                       mass_meas=res["mass_meas"], d_meas_cm=res.get("d_meas_cm"), drift_mm=res.get("drift_mm"))
            traces[f"lift{k}"] = np.array(rec.rows, np.float32)
            traces[f"tare{k}"] = np.mean(rec.tare, axis=0)
            if res["lifted"]:
                row.update(T.transport(res))
            else:
                row.update(success=False, outcome="not lifted")
        np.savez_compressed(os.path.join(out, "traces", tr["tag"] + ".npz"), **traces)
        return dict(tag=tr["tag"], rows=rows)
    except Exception as e:
        return dict(tag=tr["tag"], rows=rows, error=repr(e)[:300], trace=traceback.format_exc()[-800:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/server/results/b0_m045_v2", help="folder with scenes/ and cache/")
    ap.add_argument("--pool", choices=("as_detected", "refined", "sampled", "wide"), default="refined")
    ap.add_argument("--most", type=int, default=0, help="run at most this many random grasps per scene (0: all)")
    ap.add_argument("--out", default="results/pool_dev")
    ap.add_argument("--final-set", default="results/objects/final_set.csv", help="objects to run")
    ap.add_argument("--seeds", default="0:6")
    ap.add_argument("--only", default=None, help="comma-separated tags")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "traces"), exist_ok=True)
    trs = B.trials(a.final_set, range(*map(int, a.seeds.split(":"))))
    if a.only:
        trs = [t for t in trs if t["tag"] in a.only.split(",")]
    parts = os.path.join(a.out, "parts.jsonl")
    done = {r["tag"] for r in map(json.loads, open(parts)) if "error" not in r} if os.path.exists(parts) else set()
    todo = [t for t in trs if t["tag"] not in done]
    print(f"{len(trs)} scenes, {len(done)} done, {len(todo)} to run", flush=True)
    n = ok = 0
    with open(parts, "a") as f:
        jobs = [(t, a.data, a.out, a.pool, a.most) for t in todo]
        for i, (job, r, err) in enumerate(farm.run(run_scene, jobs, a.jobs, limit=5400), 1):
            r = r or dict(tag=job[0]["tag"], rows=[], error=err)
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            n += sum(x["reachable"] for x in r["rows"] if "reachable" in x)
            ok += sum(bool(x.get("success")) for x in r["rows"])
            if i % 10 == 0 or "error" in r or i == len(todo):
                print(f"  {i}/{len(todo)} scenes, {n} grasps run, {ok} succeeded {r.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
