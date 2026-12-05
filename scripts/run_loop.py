"""First grasp, 2 cm test lift, and one regrasp if the test lift was bad.

The regrasp reuses the first image's grasps: the object is imaged again, its new cloud is aligned to the old one, and
the grasps move with it and are checked again. Every regrasp rule starts from the same saved state, so they only
differ in the grasp they pick:

  blind    the next best grasp of the first ranking (no use of the test lift except that it failed)
  center   weight assumed at the visible center
  feel     CoM belief from the wrist wrench of the failed test lift (anygrasp_pp/feel.py)
  noisy    the same with noise on the wrench
  joint    the wrench from the joint torques instead (anygrasp_pp/torque.py), no wrist sensor
  oracle   the true CoM (not a method, shows the most a better estimate could give)

--first agpp ranks with the model, center takes the grasp closest to the visible center, b0 takes the detector's best
score (its regrasp is the next best score, and it also gets to regrasp when the simulator says the object turned or
fell).

    python scripts/run_loop.py --first agpp --out results/loop_dev/agpp --jobs 14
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import run_b0 as B  # noqa: E402
import run_m3 as M3  # noqa: E402
import run_pool as RP  # noqa: E402
from anygrasp_pp import feel as L  # noqa: E402
from anygrasp_pp import m2 as M2  # noqa: E402
from anygrasp_pp import physics as P  # noqa: E402
from anygrasp_pp import rank as K  # noqa: E402
from anygrasp_pp import register as G  # noqa: E402
from anygrasp_pp import robot as RB  # noqa: E402
from anygrasp_pp import torque as TQ  # noqa: E402

W = B.MASS_KG * P.G
NOISE_F, NOISE_M = 0.05, 0.003       # per reading [N, N m], about a small wrist force sensor
NOISE_TAU = 0.1                      # per reading and joint [N m]
RULES = ("blind", "center", "feel", "noisy", "joint", "oracle")
MODELS = {}                          # object -> model fit without that object, filled before the workers start


def same_grasp(p, a, tried):
    return any(np.linalg.norm(p - q) < M3.DUP_DIST and abs(a @ b) > np.cos(np.radians(M3.DUP_DEG)) for q, b in tried)


def pick(T, cands, scores, tried=()):
    """Best scored grasp the arm can do that wasn't tried yet."""
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        p, R = RB.grasp_to_tcp(cands[i]["R"], cands[i]["t"], cands[i]["depth"])
        if same_grasp(p, R[:, 1], tried):
            continue
        gr = RP.plan(T.arm, T.dk, cands[i])
        if gr is not None:
            return int(i), gr
    return None, None


def moved(grasps, scene, R, t, scene2):
    """The detector's grasps after the object moved by (R, t), in the second image's camera frame."""
    g = grasps.copy()
    Rw = np.einsum("ij,njk->nik", R @ scene["R_wc"], g[:, 4:13].reshape(-1, 3, 3))
    tw = (g[:, 13:16] @ scene["R_wc"].T + scene["p_wc"]) @ R.T + t
    g[:, 4:13] = np.einsum("ij,njk->nik", scene2["R_wc"].T, Rw).reshape(-1, 9)
    g[:, 13:16] = (tw - scene2["p_wc"]) @ scene2["R_wc"]
    return g


def joint_belief(T, s, tare, obj, tag):
    """CoM belief from the joint torques of the test lift, with an arm model whose link masses are off."""
    rng = np.random.default_rng(zlib.crc32(("joint|" + tag).encode()))
    mb, d = TQ.arm_model(T.m, zlib.crc32(("arm|" + tag).encode())), T.mj.MjData(T.m)
    tare = tare + np.r_[np.zeros(7), rng.normal(0, NOISE_TAU / np.sqrt(RP.TARE_STEPS), 7)]
    F, M, p, sd = [], [], [], []
    for q, tau in zip(s["q"], s["tau"] + rng.normal(0, NOISE_TAU, s["tau"].shape)):
        f, mo, x, J = TQ.wrench(mb, d, T.arm, q, tau, tare[:7], tare[7:])
        F.append(f)
        M.append(mo)
        p.append(x)
        sd.append(NOISE_TAU * np.linalg.norm(np.linalg.pinv(J.T)[5]))
    return L.belief(s["t"], np.array(F), np.array(M), np.array(p), obj, W, mz_sd=float(np.hypot(0.02, np.mean(sd))))


def com_rules(T, reads, tare, obj, tag, R, t):
    """CoM samples of each rule after the object moved by (R, t)."""
    s = RP.split(np.array(reads, float))
    out = dict(center=(M2.com_prior(obj)[0][None, :2], np.ones(1)))
    rng = np.random.default_rng(zlib.crc32(("wrist|" + tag).encode()))
    for name, sf, sm in (("feel", 0, 0), ("noisy", NOISE_F, NOISE_M)):
        n = len(s["t"])
        F, M = s["F"] + rng.normal(0, 1, (n, 3)) * sf, s["M"] + rng.normal(0, 1, (n, 3)) * sm
        out[name] = L.belief(s["t"], F, M, s["p"], obj[::max(1, len(obj) // 4000)], W)
    out["joint"] = joint_belief(T, s, tare, obj[::max(1, len(obj) // 4000)], tag)
    z = M2.com_prior(obj)[0][2]
    back = {}
    for name, b in out.items():
        if b is None:
            continue
        c = np.c_[b[0], np.full(len(b[0]), z)] @ R.T + t
        back[name] = (c, b[1])
    back["oracle"] = (T.d.xipos[T.obj][None].copy(), np.ones(1))
    return back


def first_scores(first, cands, obj, model):
    if first == "b0":
        return [c["score"] for c in cands]
    if first == "center":
        return [-c["f"]["d_vis"] for c in cands]
    return model.first(cands, obj)


def brief(res):
    log = res["log"]
    return dict(lever_arm_cm=log["lever_arm_cm"], pads=log["pads_on_object"], tilt_test=log["tilt_max"],
                dropped_test=log["dropped"], lifted=bool(res["lifted"]), mass_meas=res["mass_meas"],
                d_meas_cm=res.get("d_meas_cm"), drift_mm=res.get("drift_mm"))


def run_scene(args):
    tr, data, out, first, rules, kind = args
    rec = dict(tr, first=first, pool=kind)
    try:
        hook = RP.Recorder()
        T = M3.Trial(tr, data, out, hook=hook)
        hook.attach(T)
        x0, R0 = T.d.xipos[T.obj].copy(), T.d.xmat[T.obj].reshape(3, 3).copy()
        model = MODELS.get(tr["name"])
        scene = dict(np.load(os.path.join(data, "scenes", tr["tag"] + ".npz")))
        grasps = np.load(os.path.join(data, "cache", "gsnet", tr["tag"] + ".npz"))["grasps"]
        cands, obj = RP.pool(scene, grasps, kind=kind)
        i, gr = pick(T, cands, first_scores(first, cands, obj, model)) if cands else (None, None)
        if gr is None:
            rec.update(outcome="no reachable grasp", success=False, second={})
            return rec
        hook.reset()
        res = T.grasp_and_test(gr, RB.Q_CAPTURE)
        rec.update(try1=dict(k=i, parent=cands[i]["parent"], **brief(res)))
        bad = not res["lifted"] or res.get("drift_mm", 1e9) > M3.DRIFT_MM
        if first == "b0":
            bad = bad or res["log"]["tilt_max"] > B.MAX_TILT or res["log"]["dropped"]
        rec["regrasp"] = bool(bad)
        if not bad:
            rec.update(T.transport(res))
            return rec
        reads, tare = hook.rows, np.mean(hook.tare, axis=0)
        # what this grasp gives without a regrasp
        mid = T.mj.MjData(T.m)
        T.mj.mj_copyData(mid, T.m, T.d)
        rec.update({k: v for k, v in T.transport(res).items() if k in ("outcome", "success")})
        T.mj.mj_copyData(T.d, T.m, mid)
        T.set_down_and_park(res)
        scene2 = dict(np.load(T.capture(f"{tr['tag']}__{first}")))
        obj2 = M2.object_points(scene2["points"] @ scene2["R_wc"].T + scene2["p_wc"])
        if len(obj2) < 10:
            rec["second"] = {r: dict(success=False, outcome="object out of view") for r in rules}
            return rec
        R, t, err = G.align(obj, obj2)
        Rt = T.d.xmat[T.obj].reshape(3, 3) @ R0.T
        rec["align"] = dict(error_mm=err * 1e3, com_mm=float(np.linalg.norm(R @ x0 + t - T.d.xipos[T.obj]) * 1e3),
                            turn_deg=float(np.degrees(np.arccos(np.clip((np.trace(R @ Rt.T) - 1) / 2, -1, 1)))),
                            moved_cm=float(np.linalg.norm(T.d.xipos[T.obj] - x0) * 100),
                            turned_deg=float(np.degrees(np.arccos(np.clip((np.trace(Rt) - 1) / 2, -1, 1)))))
        cands2, _ = RP.pool(scene2, moved(grasps, scene, R, t, scene2), kind=kind)
        tried = [(R @ gr["p_g"] + t, R @ gr["R_g"][:, 1])]
        coms = com_rules(T, reads, tare, obj, tr["tag"], R, t)
        rec["com_err_cm"] = {r: float(np.linalg.norm((c * w[:, None]).sum(0)[:2] - T.d.xipos[T.obj][:2]) * 100)
                             for r, (c, w) in coms.items()}
        rec["n_pool2"] = len(cands2)
        save = T.mj.MjData(T.m)
        T.mj.mj_copyData(save, T.m, T.d)
        rec["second"], done = {}, {}
        base = first_scores(first, cands2, obj2, model) if cands2 else []
        for rule in rules:
            if not cands2:
                rec["second"][rule] = dict(success=False, outcome="no regrasp available")
                continue
            sc = model.known(cands2, obj2, *coms[rule]) if rule in coms else base
            j, g2 = pick(T, cands2, sc, tried)
            if g2 is None:
                rec["second"][rule] = dict(success=False, outcome="no regrasp available")
                continue
            if j not in done:
                T.mj.mj_copyData(T.d, T.m, save)
                hook.reset()
                r2 = T.grasp_and_test(g2, RB.Q_CAPTURE)
                done[j] = dict(k=j, parent=cands2[j]["parent"], **brief(r2), **T.transport(r2))
            rec["second"][rule] = dict(done[j], used_com=rule in coms, p=float(sc[j]))
        return rec
    except Exception as e:
        rec.update(outcome="error", success=False, error=repr(e)[:300], trace=traceback.format_exc()[-800:])
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/server/results/b0_m045_v2", help="folder with scenes/ and cache/")
    ap.add_argument("--dev", default="results/pool_ref,results/pool_det",
                    help="runs of run_pool.py the models are fit on")
    ap.add_argument("--dev-data", default="../data/server/results/b0_m045_v2", help="their scenes")
    ap.add_argument("--first", choices=("agpp", "center", "b0"), default="agpp")
    ap.add_argument("--pool", choices=("as_detected", "refined", "both", "sampled", "wide"),
                    default="refined")
    ap.add_argument("--rules", default=None, help="comma-separated, default all (b0: blind)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--final-set", default="results/objects/final_set.csv", help="objects to run")
    ap.add_argument("--seeds", default="0:6")
    ap.add_argument("--only", default=None, help="comma-separated tags")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    rules = a.rules.split(",") if a.rules else (RULES if a.first == "agpp" else ("blind",))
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
            MODELS[name] = K.Model(tab, name)
        print(f"models fit on {len(tab['y'])} grasps, each without the object it is used on", flush=True)
    with Pool(a.jobs, maxtasksperchild=10) as workers, open(parts, "a") as f:
        jobs = [(t, a.data, a.out, a.first, rules, a.pool) for t in todo]
        for i, r in enumerate(workers.imap_unordered(run_scene, jobs), 1):
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            if i % 10 == 0 or "error" in r or i == len(todo):
                print(f"  {i}/{len(todo)} {r.get('error', '')}", flush=True)
    rows = [r for r in map(json.loads, open(parts)) if "error" not in r]
    n = len(rows)
    print(f"one grasp: {sum(bool(r['success']) for r in rows)}/{n}, "
          f"regrasps {sum(bool(r.get('regrasp')) for r in rows)}")
    for rule in rules:
        ok = sum(bool(r["second"][rule]["success"]) if r.get("second") else bool(r["success"]) for r in rows)
        print(f"  with regrasp {rule:7s} {ok}/{n} = {100 * ok / max(n, 1):.1f}%")


if __name__ == "__main__":
    main()
