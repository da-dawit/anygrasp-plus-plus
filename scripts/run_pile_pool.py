"""Try many detector grasps in each training pile, each from the same saved start, to learn which ones hold in a pile.

The ranking from run_pool.py learned on single objects lying on the table, and in a pile it chose worse grasps than
GSNet's own score (ADR-006). This makes the same kind of data in piles. For every pile, the first image's grasps are
checked per object as run_pile.py does, and up to --per-object of them are tried: the detector's best ones and a
random rest. A try reaches, descends and closes; fingers that closed on nothing end it. Otherwise the wrist check runs
over the first 2 cm, and the hand lifts straight on (as B0 would) and holds still for a second at the top.

Logged per try: the M2 features of run_pool.py, the clutter features (anygrasp_pp/clutter.py), how many cloud points
lie inside the real arm and hand on the way down, and the outcome: closed on nothing, wrist check passed, object still
in the hand at the top, how far the other objects moved.

    python scripts/run_pile_pool.py --level easy,medium,hard --seeds 100:130 --out results/sort_train --jobs 14
"""
import argparse
import json
import os
import sys
import traceback
import zlib

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import run_lift as L  # noqa: E402
import run_pile as P  # noqa: E402
import run_pool as RP  # noqa: E402
from anygrasp_pp import clutter as C  # noqa: E402
from anygrasp_pp import farm  # noqa: E402
from anygrasp_pp import pile as PL  # noqa: E402
from anygrasp_pp import robot as RB  # noqa: E402

HOLD = 1.0               # still at the top for this long before judging [s]
HELD_UP = 0.05           # the object counts as held if it is this much higher than at the start [m]


def hits(T, view, gr):
    """Cloud points inside the real arm, hand or open fingers anywhere between the pre-grasp and the grasp (up to 50)."""
    view.blocked(T, gr)                       # builds the voxel cloud and its tree once
    hit = set()
    for s in np.linspace(0.0, 1.0, P.CLEAR_STEPS):
        hit |= T.shape.inside(T.dk, (1 - s) * gr["q_pre"] + s * gr["q_g"], gr["width"] + 0.01, view.fine, view.tree)
        if len(hit) >= 50:
            break
    return len(hit)


def chosen(cands, n, rng):
    """The detector's best half of n, and a random rest."""
    order = np.argsort([-c["score"] for c in cands])
    best, rest = list(order[: n // 2]), list(order[n // 2:])
    rng.shuffle(rest)
    return best + rest[: n - len(best)]


def one(p, k, gr, obj, seed, go_on=False):
    """One try from the saved start. Returns its outcome. go_on: lift on even when the wrist check would stop."""
    T = P.Pile(p)
    T.rng = np.random.default_rng(seed)
    T.guard = False
    T.target(k)
    start = np.array([T.d.xipos[b] for b in T.bodies])
    t_reach = max(0.8, 1.875 * np.abs(gr["q_pre"] - RB.Q_CAPTURE).max() / L.JOINT_V)
    T.close(gr, RB.Q_CAPTURE, t_reach)
    out = dict(pads=T.log["pads"], opening=T.opening())
    if out["opening"] < P.CLOSED:
        out.update(shut=True, clean=False, held=False)
    else:
        w0 = T.opening()
        clean, share, _ = T.rise(gr, obj)
        out.update(shut=False, clean=bool(clean), share=float(share), felt=float(T.F / L.W), lag=float(T.lag))
        if clean or go_on:
            T.straight(gr)
            t0 = T.d.time
            while T.d.time - t0 < HOLD:
                T.step(T.q, np.zeros(7), RB.grip_ctrl_closing(T.w, 1e9))
            up = T.d.xipos[T.obj][2] - start[k][2]
            out.update(held=bool(up > HELD_UP and not T.empty(w0)), up=float(up), felt_top=float(T.F / L.W))
        else:
            out["held"] = False
    now = np.array([T.d.xipos[b] for b in T.bodies])
    moved = np.linalg.norm(now - start, axis=1)
    moved[k] = 0.0
    out["others_moved"] = float(moved.max())
    out["others_lifted"] = int(np.sum(now[:, 2] - start[:, 2] > HELD_UP) - (now[k, 2] - start[k, 2] > HELD_UP))
    return out


def run_pile(args):
    """Tries on one object of one pile (all objects if only is None). redo: only these candidate indices, lifting on
    past the wrist check."""
    path, out, per_object, sampled, only, redo = args
    tag = os.path.basename(path)[:-4]
    p = dict(np.load(path, allow_pickle=True))
    objs = json.loads(str(p["objects"]))
    p["objects"] = objs
    setup = json.loads(str(p["setup"])) if "setup" in p else {}
    tote = (PL.TOTE["center"], PL.TOTE["inner"]) if setup.get("level") else None
    scene = dict(np.load(os.path.join(out, "scenes", tag + ".npz")))
    f = os.path.join(out, "cache", "gsnet", tag + ".npz")
    grasps = np.load(f)["grasps"] if os.path.exists(f) else np.zeros((0, 17), np.float32)
    rows = []
    try:
        T0 = P.Pile(p)
        n = len(objs)
        view = P.View(scene, grasps, "agpp_gs", None, [0] * n)    # the detector's grasps, checked per object
        if sampled:                                                # no detector here: our own grasps (mechanics test)
            for k in view.ids:
                view.sample(k)
        cloud = C.Cloud(scene, tote)
        for k in view.ids:
            if only is not None and k != only:
                continue
            rng = np.random.default_rng(zlib.crc32(f"pool|{tag}|{k}".encode()))
            cands = view.cands.get(k, [])
            for i in (redo if redo is not None else chosen(cands, per_object, rng)):
                c = cands[i]
                gr = RP.plan(T0.arm, T0.dk, c)
                row = dict(tag=tag, level=setup.get("level"), obj=k, name=objs[k]["name"], shift=objs[k]["shift"],
                           cand=int(i), kind=c.get("kind"), score=float(c["score"]), reachable=gr is not None,
                           f=c.get("f", {}))
                if gr is not None:
                    row.update(C=cloud.features(k, gr["p_g"], gr["R_g"], gr["width"] + 0.01), hits=hits(T0, view, gr),
                               approach_deg=gr["approach_deg"], p_g=gr["p_g"].tolist())
                    row.update(one(p, k, gr, view.obj[k], zlib.crc32(f"{tag}|{k}|{i}".encode()), go_on=redo is not None))
                rows.append(row)
        return dict(tag=tag, obj=only, rows=rows)
    except Exception as e:
        return dict(tag=tag, obj=only, rows=rows, error=repr(e)[:300], trace=traceback.format_exc()[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder with piles/, scenes/ and cache/gsnet/ of run_pile.py")
    ap.add_argument("--level", default=None, help="levels, comma-separated")
    ap.add_argument("--seeds", default="0:20")
    ap.add_argument("--per-object", type=int, default=6)
    ap.add_argument("--sampled", action="store_true", help="our own sampled grasps instead of the detector's")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--go-on", action="store_true",
                    help="redo the tries of pool.jsonl the wrist check stopped, lifting on; writes pool_go.jsonl")
    a = ap.parse_args()
    tags = [f"{lv}{s:03d}" for lv in (a.level.split(",") if a.level else ["pile"])
            for s in range(*map(int, a.seeds.split(":"))) if os.path.exists(os.path.join(a.out, "piles", f"{lv}{s:03d}.npz"))]
    log = os.path.join(a.out, "pool_go.jsonl" if a.go_on else "pool.jsonl")
    done = {(r["tag"], r.get("obj")) for r in map(json.loads, open(log))} if os.path.exists(log) else set()
    jobs = []
    if a.go_on:
        stopped = {}
        for r in map(json.loads, open(os.path.join(a.out, "pool.jsonl"))):
            if r.get("clean") is False and not r.get("shut") and r["tag"] in tags:
                stopped.setdefault((r["tag"], r["obj"]), []).append(r["cand"])
        jobs = [(os.path.join(a.out, "piles", t + ".npz"), a.out, a.per_object, a.sampled, k, ii)
                for (t, k), ii in sorted(stopped.items()) if (t, k) not in done]
    for t in tags if not a.go_on else []:         # one job per object, so that all cores are busy
        path = os.path.join(a.out, "piles", t + ".npz")
        n = len(json.loads(str(np.load(path, allow_pickle=True)["objects"])))
        jobs += [(path, a.out, a.per_object, a.sampled, k, None) for k in range(n) if (t, k) not in done]
    print(f"{len(tags)} piles, {len(jobs)} objects to run", flush=True)
    with open(log, "a") as f:
        for i, (job, r, err) in enumerate(farm.run(run_pile, jobs, a.jobs, limit=7200), 1):
            r = r or dict(tag=os.path.basename(job[0])[:-4], obj=job[4], rows=[], error=err)
            for row in r["rows"]:
                f.write(json.dumps(row, default=float) + "\n")
            if not r["rows"]:
                f.write(json.dumps(dict(tag=r["tag"], obj=r["obj"], error=r.get("error", "no grasps"))) + "\n")
            f.flush()
            tried = [x for x in r["rows"] if "held" in x]
            print(f"  {i}/{len(jobs)} {r['tag']} #{r['obj']}: {len(tried)} tries, {sum(x['held'] for x in tried)} held, "
                  f"{sum(x.get('shut', False) for x in tried)} closed on nothing {r.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
