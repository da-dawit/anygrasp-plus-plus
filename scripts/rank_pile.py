"""Learn which grasps hold in a pile from run_pile_pool.py's tries, and check it on piles it did not learn from.

Each pile is left out in turn (its tries are scored by trees fit on the other piles). Reported: how often the grasp
each way would pick first in a pile held (the learned ranking, the detector's score, a random grasp), and the same
per object. Then the trees are fit on all piles and saved for run_pile.py --method agpp_sort.

    python scripts/rank_pile.py --pools results/sort_train/pool.jsonl --save results/sort_train/rank_pile.pkl
"""
import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from anygrasp_pp import clutter as C  # noqa: E402

TREES = dict(n_estimators=400, min_samples_leaf=3, max_features=0.5, n_jobs=1, random_state=0)


GO_SHARE = 0.6           # agpp_sort until Dec 7: a stopped lift went on from this share of the weight


def load(paths, go=None, share=GO_SHARE):
    """go: run_pile_pool.py --go-on's redone tries; a stopped lift then counts as held if it would have gone on (from
    this share of the weight) and held. share=-inf: every lift goes on, as agpp_sort lifts now (no wrist check)."""
    rows = []
    for f in paths.split(","):
        rows += [r for r in map(json.loads, open(f)) if "held" in r and "C" in r]
    if go:
        on = {(r["tag"], r["obj"], r["cand"]): r for f in go.split(",") for r in map(json.loads, open(f)) if "held" in r}
        for r in rows:
            g = on.get((r["tag"], r["obj"], r["cand"]))
            if r.get("clean") is False and g is not None:
                r["held"] = bool(g["held"] and g["share"] >= share)
    X = np.array([C.vector(r["f"], r["C"]) for r in rows])
    y = np.array([r["held"] for r in rows], bool)
    return rows, X, y


def picks(rows, s):
    """Held share of the top grasp per pile and per object under scores s."""
    by_pile, by_obj = defaultdict(list), defaultdict(list)
    for i, r in enumerate(rows):
        by_pile[r["tag"]].append(i)
        by_obj[(r["tag"], r["obj"])].append(i)
    top = lambda g: np.mean([rows[max(ix, key=lambda i: s[i])]["held"] for ix in g.values()])   # noqa: E731
    return top(by_pile), top(by_obj)


def main():
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import roc_auc_score
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--save", default=None)
    ap.add_argument("--go", default=None, help="pool_go.jsonl: label stopped lifts as agpp_sort would end them")
    ap.add_argument("--straight", action="store_true", help="with --go: every stopped lift goes on (no wrist check)")
    a = ap.parse_args()
    rows, X, y = load(a.pools, a.go, -np.inf if a.straight else GO_SHARE)
    tags = sorted({r["tag"] for r in rows})
    print(f"{len(rows)} tries in {len(tags)} piles, {y.mean():.0%} held, "
          f"{np.mean([r.get('shut', False) for r in rows]):.0%} closed on nothing")
    s = np.zeros(len(rows))
    for t in tags:
        out = np.array([r["tag"] == t for r in rows])
        if y[~out].all() or not y[~out].any():
            continue
        s[out] = ExtraTreesClassifier(**TREES).fit(X[~out], y[~out]).predict_proba(X[out])[:, 1]
    det = np.array([r["score"] for r in rows])
    rnd = np.random.default_rng(0).random(len(rows))
    print(f"AUC: learned {roc_auc_score(y, s):.3f}, detector score {roc_auc_score(y, det):.3f}")
    for name, v in (("learned", s), ("detector score", det), ("random", rnd)):
        p, o = picks(rows, v)
        print(f"  first grasp held, {name:15s} per pile {p:.0%}, per object {o:.0%}")
    for lvl in sorted({r.get("level") or "" for r in rows}):
        k = [i for i, r in enumerate(rows) if (r.get("level") or "") == lvl]
        sub = [rows[i] for i in k]
        print(f"  {lvl or 'pile'}: learned {picks(sub, s[k])[0]:.0%}, detector {picks(sub, det[k])[0]:.0%} "
              f"({len({r['tag'] for r in sub})} piles)")
    if a.save:
        trees = ExtraTreesClassifier(**TREES).fit(X, y)
        pickle.dump(dict(trees=trees, names=list(C.GRASP) + list(C.NAMES)), open(a.save, "wb"))
        imp = sorted(zip(trees.feature_importances_, list(C.GRASP) + list(C.NAMES)), reverse=True)
        print("saved", a.save, "; most used:", ", ".join(f"{n} {v:.2f}" for v, n in imp[:8]))


if __name__ == "__main__":
    main()
