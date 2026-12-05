"""First-grasp test of aiming and the cloud-based width and hand checks (one grasp per scene, no test lift).

  b0        B0 unchanged (reproduction check)
  widthfix  detector grasps where they are; opening measured from the cloud, fingers and hand checked; M2 picks
  aim       the same, plus every grasp also moved so its closing axis passes over the visible center; M2 picks

The grasp is executed exactly like B0 (run_b0.run_one: same motion, squeeze, carry and success rule). M2 is the
calibrated logistic model fit on the development candidates with the scene's own object left out.

    GSO_MODELS=../data/linux_models/gso YCB_MODELS=../data/linux_models/ycb B0_MASS=0.45 \
      python scripts/run_aim.py --mode aim --data ../data/server/results/b0_m045_v2 --out results/aim_dev/aim
"""
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import run_b0 as B  # noqa: E402
from m2_learn import design, fit_logistic  # noqa: E402
from anygrasp_pp import aim as A  # noqa: E402
from anygrasp_pp import m2 as M2  # noqa: E402
from anygrasp_pp import physics as P  # noqa: E402
from anygrasp_pp import robot as RB  # noqa: E402
from anygrasp_pp import scene as S  # noqa: E402
from anygrasp_pp.rig_trial import a_peak  # noqa: E402

CUR, LAST, _M2 = {}, {}, {}


def m2_model(dev_run, hold_out):
    if hold_out not in _M2:
        F = [f for f in csv.DictReader(open(os.path.join(dev_run, "candidates_features.csv"))) if f["name"] != hold_out]
        _M2[hold_out] = fit_logistic(design(F), np.array([f["success"] == "True" for f in F], float))[0]
    return _M2[hold_out]


def choose(m, arm, scene, cache, skip=0):
    """Drop-in for run_b0.choose_grasp: checked (and, in aim mode, moved) grasps ranked by M2, first reachable."""
    import mujoco
    LAST.clear()
    g = cache["grasps"]
    Rw, tw = S.grasps_to_world(g, scene["R_wc"], scene["p_wc"])
    ok = np.flatnonzero(S.approach_ok_world(Rw, B.D3_DEG) & (tw[:, 2] > S.TABLE_Z + 0.005))
    obj = M2.object_points(scene["points"] @ scene["R_wc"].T + scene["p_wc"])
    if len(ok) == 0 or len(obj) < 10:
        return dict(index=-1, tried=0)
    scene_w = scene["scene_points"] @ scene["R_wc"].T + scene["p_wc"]
    c0, V, half = M2.com_prior(obj)
    target = c0 if CUR["mode"] == "aim" else None
    cands, why = A.candidates((Rw[ok], tw[ok]), g[ok, 0], g[ok, 3], g[ok, 2], obj, scene_w, target)
    LAST.update(n_checked=len(cands), rejected=json.dumps(why))
    model = m2_model(CUR["dev"], CUR["name"])
    for c in cands:
        p_g, R_g = RB.grasp_to_tcp(c["R"], c["t"], c["depth"])
        ds, _ = M2.predicted_dstar(obj, p_g, R_g, c["open"], B.MASS_KG, accel=a_peak())
        axis = R_g[:, 1]
        ph = float(np.ravel(P.p_hold_uniform(p_g, axis, c0, V, half, B.MASS_KG, ds=ds))[0]) if ds > 0 else 0.0
        # score and width features as M2 was trained on them: the parent detector grasp's own values
        f = dict(dstar_pred=ds, d_vis=float(abs(P.lever_arm(p_g, axis, c0)[0])), p_hold=ph,
                 score=c["score"], approach_deg=float(np.degrees(np.arccos(-R_g[2, 2]))),
                 width=float(min(g[ok[c["parent"]], 1], 0.1)), depth=c["depth"])
        c.update(p_g=p_g, R_g=R_g, f=f, p=float(model(design([f]))[0]))
    cands.sort(key=lambda c: -c["p"])
    dk = mujoco.MjData(m)
    for rank, c in enumerate(cands):
        for flip in (False, True):
            R = c["R"].copy()
            if flip:
                R[:, 1:] *= -1
            p_g, R_g = RB.grasp_to_tcp(R, c["t"], c["depth"])
            a = R_g[:, 2]
            q_pre, ok1, _, _ = arm.ik(dk, p_g - B.PRE * a, R_g, RB.Q_READY)
            q_g, ok2, _, _ = arm.ik(dk, p_g, R_g, q_pre)
            q_l, ok3, _, _ = arm.ik(dk, p_g + [0, 0, B.LIFT_H], R_g, q_g)
            if not (ok1 and ok2 and ok3):
                continue
            for yaw in B.BIN_YAWS:
                c_, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
                R_b = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.0]]) @ R_g
                q_b, ok4, _, _ = arm.ik(dk, S.BIN_CENTER + [0, 0, B.BIN_ABOVE], R_b, q_l)
                if ok4:
                    LAST.update(kind=c["kind"], moved_cm=round(c["moved_cm"], 2), thick_cm=round(100 * c["thick"], 2),
                                open_cm=round(100 * c["open"], 2), d_vis_cm=round(100 * c["f"]["d_vis"], 2),
                                dstar_pred_cm=round(100 * c["f"]["dstar_pred"], 2), p_m2=round(c["p"], 4),
                                parent_width_cm=round(100 * float(g[ok[c["parent"]], 1]), 2), sweep_hits=c["sweep_hits"])
                    return dict(index=int(ok[c["parent"]]), rank=rank, tried=len(cands), flip=flip, score=c["score"],
                                width=c["open"] - 0.01, depth=c["depth"], p_g=p_g, R_g=R_g, R_b=R_b, q_pre=q_pre,
                                q_g=q_g, q_l=q_l, q_b=q_b, bin_yaw=yaw,
                                approach_deg=float(np.degrees(np.arccos(-a[2]))))
    return dict(index=-1, tried=len(cands))


def work(args):
    tr, out, mode, dev = args
    CUR.update(name=tr["name"], mode=mode, dev=dev)
    if mode != "b0":
        B.choose_grasp = choose
    rec = B.run_one((tr, out))
    rec.update(LAST, mode=mode)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("b0", "widthfix", "aim"), required=True)
    ap.add_argument("--data", default="../data/server/results/b0_m045_v2", help="folder with scenes/ and cache/")
    ap.add_argument("--dev", default="results/b0_m045_v2", help="development candidates for M2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0:6")
    ap.add_argument("--only", default=None, help="comma-separated tags")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for sub in ("scenes", "cache"):
        link = os.path.join(a.out, sub)
        if not os.path.exists(link):
            os.symlink(os.path.abspath(os.path.join(a.data, sub)), link)
    s0, s1 = map(int, a.seeds.split(":"))
    trs = B.trials("results/objects/final_set.csv", seeds=range(s0, s1))
    if a.only:
        keep = set(a.only.split(","))
        trs = [t for t in trs if t["tag"] in keep]
    parts = os.path.join(a.out, "parts.jsonl")
    done = {json.loads(l)["tag"] for l in open(parts)} if os.path.exists(parts) else set()
    todo = [t for t in trs if t["tag"] not in done]
    print(f"{a.mode}: {len(trs)} trials, {len(done)} done, {len(todo)} to run on {a.jobs} workers", flush=True)
    with Pool(a.jobs) as pool, open(parts, "a") as fh:
        for k, rec in enumerate(pool.imap_unordered(work, [(t, a.out, a.mode, a.dev) for t in todo]), 1):
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()
            if k % 10 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}", flush=True)
    rows = [json.loads(l) for l in open(parts)]
    n = sum(bool(r.get("success")) for r in rows)
    print(f"{a.mode}: {n}/{len(rows)} succeeded ({100 * n / max(len(rows), 1):.1f}%)")


if __name__ == "__main__":
    main()
