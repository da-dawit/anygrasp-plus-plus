"""Several tries per scene: grasp, 2 cm test lift, look at the hanging object, then carry it or regrasp.

A try is given up when the hand carries too little, the lever arm drifts (both from the wrist, as in run_m3), or the
depth image taken during the hold shows that the object turned in the hand. Every try that is given up is also carried
on from a copy of the state, so one run gives the result for every allowed number of tries.

  --first agpp     ranking of rank.py, CoM belief from all failed lifts so far (wrist with noise)
  --first center   grasp closest to the visible center
  --first b0       detector's best score, gives up when the simulator says the object turned or fell (blind retry)

  --pool fallback  refined grasps, and our own sampled ones when the best refined one is below LOW

    python scripts/run_tries.py --first agpp --pool fallback --out results/tries_dev/agpp --jobs 14
"""
import argparse
import json
import os
import sys
import traceback
import zlib
from multiprocessing import Pool

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")        # one thread per worker, the workers already fill the cores

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from scipy.spatial.transform import Rotation as Rot  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import run_b0 as B  # noqa: E402
import run_loop as RL  # noqa: E402
import run_m3 as M3  # noqa: E402
import run_pool as RP  # noqa: E402
from anygrasp_pp import feel as L  # noqa: E402
from anygrasp_pp import m2 as M2  # noqa: E402
from anygrasp_pp import rank as K  # noqa: E402
from anygrasp_pp import register as G  # noqa: E402
from anygrasp_pp import robot as RB  # noqa: E402
from anygrasp_pp import scene as S  # noqa: E402

LOW = 0.3                # best refined grasp below this: our own grasps are added
GROW = 6                 # robot outline in the depth image grown by this [px]
MIN_SEEN = 300           # fewer object points next to the hand: no turn reading
MAX_FIT = 2.0            # clouds fit worse than this: no turn reading [mm]
FUSE_SD = 0.01           # beliefs of two lifts agree within about this [m]
MODELS = {}


def look(T, key):
    """Object cloud (world) while the hand holds it. The robot is cut out with its known outline."""
    opt = T.mj.MjvOption()
    opt.geomgroup[:] = [1, 0, 1, 0, 0, 0]
    with T.mj.Renderer(T.m, S.CAM_H, S.CAM_W) as r:
        r.update_scene(T.d, camera="overhead", scene_option=opt)
        r.enable_depth_rendering()
        dl = r.render().copy()
        r.update_scene(T.d, camera="overhead_right", scene_option=opt)
        dr = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(T.d, camera="overhead", scene_option=opt)
        seg = r.render().copy()
    geom = seg[..., 0]
    is_geom = (seg[..., 1] == int(T.mj.mjtObj.mjOBJ_GEOM)) & (geom >= 0)
    robot = np.zeros(geom.shape, bool)
    robot[is_geom] = np.isin(T.m.geom_bodyid[geom[is_geom]], list(T.arm.robot_bodies))
    robot = ndimage.binary_dilation(robot, iterations=GROW)
    Kc = S.camera_K()
    depth = S.realsense_depth(dl, dr, Kc, np.random.default_rng(zlib.crc32(("hold|" + key).encode())))
    depth = np.where(robot, 0, depth)
    cid = T.m.camera("overhead").id
    xm = T.d.cam_xmat[cid].reshape(3, 3)
    pts = S.backproject(depth, Kc) @ S.R_world_cv(xm[:, 0], xm[:, 1]).T + T.d.cam_xpos[cid]
    wide, _ = S.workspace_masks(pts)
    return M2.object_points(pts[wide])


def turned(old, new, gr):
    """Turn of the object in the hand [deg] from the cloud before the lift and the one during the hold, or None."""
    if len(new) < MIN_SEEN:
        return None, None
    rng = np.random.default_rng(0)
    a, b = G._thin(new, 3000, rng), G._thin(old, 8000, rng)
    up = np.array([0, 0, M3.TEST_H])
    best = None
    c = gr["R_g"][:, 1]
    for deg in (-12, -6, 0, 6, 12):                       # it mostly turns about the closing axis
        R0 = Rot.from_rotvec(np.radians(deg) * c).as_matrix()
        p = gr["p_g"]
        # the object moved by x -> R0 (x - p) + p + up; the fit goes back, from the partial cloud to the full one
        R, t = G.icp(a, b, R0.T, p - R0.T @ (p + up))
        d = np.sort(cKDTree(b).query(a @ R.T + t)[0])
        e = d[:int(G.KEEP * len(d))].mean()
        if best is None or e < best[0]:
            best = (e, R)
    rv = Rot.from_matrix(gr["R_g"].T @ best[1].T @ gr["R_g"]).as_rotvec()
    return float(np.degrees(np.hypot(rv[0], rv[1]))), float(best[0] * 1e3)


def fuse(beliefs):
    """Beliefs of several lifts (samples on the same object frame): the last one, weighted by the others."""
    c, w = beliefs[-1]
    w = w.copy()
    for c2, w2 in beliefs[:-1]:
        d2 = ((c[:, None] - c2[None]) ** 2).sum(-1)
        w *= (np.exp(-0.5 * d2 / FUSE_SD ** 2) * w2).sum(1) + 1e-3
    return c, w / w.sum()


def choose(a, T, scene, grasps, kind, model, beliefs, pose, tried):
    """Next grasp: (grasp plan, info). pose: object motion since the first image."""
    R, t = pose
    sets = [("refined", None)] if kind == "fallback" else [(kind, None)]
    cands, obj = RP.pool(scene, grasps, kind=sets[0][0])

    def score(cs):
        if a == "b0":
            return np.array([c["score"] for c in cs])
        if a == "center":
            return np.array([-c["f"]["d_vis"] for c in cs])
        if beliefs:
            c, w = fuse(beliefs)
            z = M2.com_prior(obj)[0][2]
            com = np.c_[c, np.zeros(len(c))] @ R.T + t
            com[:, 2] = z
            return model.known(cs, obj, com, w)
        return model.first(cs, obj)

    sc = score(cands) if cands else np.zeros(0)
    i, gr = RL.pick(T, cands, sc, tried) if cands else (None, None)
    used = "refined"
    if kind == "fallback" and (gr is None or sc[i] < LOW):
        extra, _ = RP.pool(scene, grasps, kind="sampled")
        if extra:
            cands = cands + extra
            sc = np.r_[sc, score(extra)]
            i, gr = RL.pick(T, cands, sc, tried)
            used = cands[i]["kind"] if gr is not None else used
    if gr is None:
        return None, dict(n=len(cands)), obj
    return gr, dict(n=len(cands), p=float(sc[i]), kind=cands[i]["kind"], used=used, parent=cands[i]["parent"]), obj


def run_scene(args):
    tr, data, out, first, kind, n_tries, turn_max = args
    rec = dict(tr, first=first, pool=kind, tries=[])
    try:
        hook = RP.Recorder()
        T = M3.Trial(tr, data, out, hook=hook)
        hook.attach(T)
        model = MODELS.get(tr["name"])
        scene = dict(np.load(os.path.join(data, "scenes", tr["tag"] + ".npz")))
        grasps = np.load(os.path.join(data, "cache", "gsnet", tr["tag"] + ".npz"))["grasps"]
        scene1, obj1, pose, beliefs, tried = scene, None, (np.eye(3), np.zeros(3)), [], []
        for k in range(n_tries):
            g = grasps if k == 0 else RL.moved(grasps, scene1, pose[0], pose[1], scene)
            gr, info, obj = choose(first, T, scene, g, kind, model, beliefs, pose, tried)
            obj1 = obj if obj1 is None else obj1
            if gr is None:
                rec["tries"].append(dict(info, success=False, outcome="no grasp left"))
                break
            R0 = T.d.xmat[T.obj].reshape(3, 3).copy()
            hook.reset()
            res = T.grasp_and_test(gr, RB.Q_CAPTURE)
            info.update(RL.brief(res))
            bad = not res["lifted"] or res.get("drift_mm", 1e9) > M3.DRIFT_MM
            if first == "b0":
                bad = bad or res["log"]["tilt_max"] > B.MAX_TILT or res["log"]["dropped"]
            elif turn_max > 0 and not bad:
                deg, err = turned(obj, look(T, f"{tr['tag']}|{k}"), gr)
                rv = Rot.from_matrix(gr["R_g"].T @ T.d.xmat[T.obj].reshape(3, 3) @ R0.T @ gr["R_g"]).as_rotvec()
                info.update(turn_deg=deg, turn_fit_mm=err, turn_true=float(np.degrees(np.hypot(rv[0], rv[1]))))
                bad = deg is not None and err < MAX_FIT and deg > turn_max
            info["bad"] = bool(bad)
            reads = np.array(hook.rows, float)
            keep = T.mj.MjData(T.m)
            T.mj.mj_copyData(keep, T.m, T.d)
            info.update({a: v for a, v in T.transport(res).items() if a in ("outcome", "success", "tilt_max")})
            rec["tries"].append(info)
            if not bad or k + 1 == n_tries:
                break
            T.mj.mj_copyData(T.d, T.m, keep)
            s = RP.split(reads)
            rng = np.random.default_rng(zlib.crc32(f"wrist|{tr['tag']}|{k}".encode()))
            n = len(s["t"])
            b = L.belief(s["t"], s["F"] + rng.normal(0, RL.NOISE_F, (n, 3)), s["M"] + rng.normal(0, RL.NOISE_M, (n, 3)),
                         s["p"], obj[::max(1, len(obj) // 4000)], RL.W)
            if b is not None:                             # back to the object frame of the first image
                c = (np.c_[b[0], np.full(len(b[0]), M2.com_prior(obj)[0][2])] - pose[1]) @ pose[0]
                beliefs.append((c[:, :2], b[1]))
            T.set_down_and_park(res)
            scene = dict(np.load(T.capture(f"{tr['tag']}__{first}{k}")))
            obj2 = M2.object_points(scene["points"] @ scene["R_wc"].T + scene["p_wc"])
            if len(obj2) < 10:
                rec["tries"].append(dict(success=False, outcome="object out of view"))
                break
            R, t, err = G.align(obj1, obj2)
            # grasps already tried, moved with the object
            dR, dt = R @ pose[0].T, t - R @ pose[0].T @ pose[1]
            tried = [(dR @ p + dt, dR @ a) for p, a in tried + [(gr["p_g"], gr["R_g"][:, 1])]]
            pose = (R, t)
        return rec
    except Exception as e:
        rec.update(error=repr(e)[:300], trace=traceback.format_exc()[-800:])
        return rec


def after(rec, k):
    """Success with at most k tries."""
    return bool(rec["tries"][min(k, len(rec["tries"])) - 1]["success"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/server/results/b0_m045_v2", help="folder with scenes/ and cache/")
    ap.add_argument("--dev", default="results/pool_ref,results/pool_det,results/pool_samp",
                    help="runs of run_pool.py the models are fit on")
    ap.add_argument("--dev-data", default="../data/server/results/b0_m045_v2", help="their scenes")
    ap.add_argument("--first", choices=("agpp", "center", "b0"), default="agpp")
    ap.add_argument("--pool", choices=("as_detected", "refined", "fallback", "wide"), default="refined")
    ap.add_argument("--tries", type=int, default=5)
    ap.add_argument("--turn", type=float, default=7.0, help="give up when the object turned more [deg], 0: off")
    ap.add_argument("--out", required=True)
    ap.add_argument("--final-set", default="results/objects/final_set.csv", help="objects to run")
    ap.add_argument("--seeds", default="0:6")
    ap.add_argument("--only", default=None, help="comma-separated tags")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "scenes"), exist_ok=True)
    trs = B.trials(a.final_set, range(*map(int, a.seeds.split(":"))))
    if a.only:
        trs = [t for t in trs if t["tag"] in a.only.split(",")]
    parts = os.path.join(a.out, "parts.jsonl")
    done = {r["tag"] for r in map(json.loads, open(parts)) if "error" not in r} if os.path.exists(parts) else set()
    todo = [t for t in trs if t["tag"] not in done]
    print(f"first {a.first}: {len(trs)} scenes, {len(done)} done, {len(todo)} to run", flush=True)
    if a.first == "agpp" and todo:
        tab = K.table(a.dev, a.dev_data)
        for name in sorted({t["name"] for t in todo}):
            key = name if name in set(tab["name"]) else None       # not a development object: one model for all
            MODELS[name] = MODELS[key] if key in MODELS else K.Model(tab, name)
            MODELS.setdefault(key, MODELS[name])
    with Pool(a.jobs, maxtasksperchild=10) as workers, open(parts, "a") as f:
        jobs = [(t, a.data, a.out, a.first, a.pool, a.tries, a.turn) for t in todo]
        for i, r in enumerate(workers.imap_unordered(run_scene, jobs), 1):
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            if i % 10 == 0 or "error" in r or i == len(todo):
                print(f"  {i}/{len(todo)} {r.get('error', '')}", flush=True)
    rows = [r for r in map(json.loads, open(parts)) if "error" not in r]
    n = len(rows)
    print(f"{n} scenes, success with at most 1-{a.tries} tries: "
          + "  ".join(f"{sum(after(r, k) for r in rows)} ({100 * np.mean([after(r, k) for r in rows]):.1f}%)"
                      for k in range(1, a.tries + 1)))
    tt = np.array([(q["turn_deg"], q["turn_true"]) for r in rows for q in r["tries"] if q.get("turn_deg") is not None])
    if len(tt):
        e = np.abs(tt[:, 0] - tt[:, 1])
        print(f"turn from the camera: {len(tt)} readings, error median {np.median(e):.1f}, "
              f"90% {np.percentile(e, 90):.1f} deg")


if __name__ == "__main__":
    main()
