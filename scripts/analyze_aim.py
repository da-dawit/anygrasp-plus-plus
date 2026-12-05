"""First-grasp results of run_aim.py against B0 and M2 on the same development scenes (one grasp each).

    python scripts/analyze_aim.py --runs results/aim_dev/widthfix results/aim_dev/aim
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np


def boot_diff(a, b, objs, n=4000, seed=0):
    """Object-bootstrap 95% interval of mean(a) - mean(b), paired by scene."""
    a, b, objs = np.asarray(a, float), np.asarray(b, float), np.asarray(objs)
    names = sorted(set(objs))
    idx = {o: np.flatnonzero(objs == o) for o in names}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        p = np.concatenate([idx[o] for o in rng.choice(names, len(names))])
        d.append(a[p].mean() - b[p].mean())
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--explorer", default="results/midpoint/explorer.json")
    a = ap.parse_args()
    E = {e["tag"]: e for e in json.load(open(a.explorer))}
    ref = {}
    for t, e in E.items():
        ok = {f["cand"]: f["ok"] for f in e["cands"]}
        ref[t] = dict(name=e["name"], shift=e["shift"], b0=bool(ok.get(e["b0"], False)), m2=bool(ok.get(e["m2"], False)))
    for run in a.runs:
        R = {r["tag"]: r for r in (json.loads(l) for l in open(os.path.join(run, "parts.jsonl")))}
        tags = sorted(set(R) & set(ref))
        objs = [ref[t]["name"] for t in tags]
        new = [bool(R[t].get("success")) for t in tags]
        b0 = [ref[t]["b0"] for t in tags]
        m2 = [ref[t]["m2"] for t in tags]
        print(f"\n=== {run}: {len(tags)} scenes")
        for lab, v in (("B0", b0), ("M2", m2), ("new", new)):
            print(f"  {lab:4s} {sum(v):3d}/{len(v)} = {100 * np.mean(v):.1f}%")
        for lab, v in (("B0", b0), ("M2", m2)):
            lo, hi = boot_diff(new, v, objs)
            better = sum(x and not y for x, y in zip(new, v))
            worse = sum(y and not x for x, y in zip(new, v))
            print(f"  new - {lab}: {100 * (np.mean(new) - np.mean(v)):+.1f} points (95% CI {100 * lo:+.1f} to {100 * hi:+.1f}), "
                  f"{better} scenes gained, {worse} lost")
        by = defaultdict(lambda: [0, 0, 0, 0])
        for t, x, y in zip(tags, new, m2):
            s = by[ref[t]["shift"]]
            s[0] += x; s[1] += y; s[2] += 1
        print("  by shift (new vs M2): " + ", ".join(f"{k} cm {v[0]}/{v[2]} vs {v[1]}/{v[2]}" for k, v in sorted(by.items())))
        byo = defaultdict(lambda: [0, 0, 0])
        for t, x, y in zip(tags, new, m2):
            o = byo[ref[t]["name"]]
            o[0] += x; o[1] += y; o[2] += 1
        print("  by object (new vs M2): " + ", ".join(f"{k[:14]} {v[0]}/{v[1]}" for k, v in sorted(byo.items())))
        print("  outcomes:", dict(Counter(R[t].get("outcome") for t in tags).most_common()))
        kinds = Counter(R[t].get("kind") for t in tags)
        for k in kinds:
            sel = [t for t in tags if R[t].get("kind") == k]
            mv = [R[t]["moved_cm"] for t in sel if R[t].get("moved_cm")]
            print(f"  chosen {k}: {len(sel)} scenes, {sum(bool(R[t].get('success')) for t in sel)} succeeded"
                  + (f", moved median {np.median(mv):.1f} cm" if mv else ""))
        th = [R[t]["thick_cm"] for t in tags if R[t].get("thick_cm") is not None]
        pw = [R[t]["parent_width_cm"] for t in tags if R[t].get("parent_width_cm") is not None]
        if th:
            print(f"  opening: cloud thickness median {np.median(th):.1f} cm (detector width of the parent {np.median(pw):.1f} cm)")
        rej = Counter()
        for t in tags:
            for k, v in json.loads(R[t].get("rejected", "{}")).items():
                rej[k] += v
        print("  rejected candidates (all scenes):", dict(rej.most_common()))


if __name__ == "__main__":
    main()
