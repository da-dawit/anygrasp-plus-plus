"""Main table, thresholds, failure modes and figure of the final test, from the saved results (no GPU, a few seconds).

    python scripts/final_results.py

Intervals are 95%, resampling objects (piles for the pile tests), 4000 draws, seed 0.
"""
import csv
import json
import os
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

F = "results/final"
SETS = (("main", "9 objects, seeds 12-17"), ("new", "21 kept-aside objects"))
METHODS = (("b0", "B0", "#4D4D4D", "o"), ("next", "B0 + next grasp", "#D55E00", "s"),
           ("m3", "Midpoint version", "#56B4E9", "^"), ("agpp", "AnyGrasp++", "#0072B2", "D"))
DRAWS, SEED = 4000, 0


def jsonl(p):
    return [json.loads(line) for line in open(p)]


def load(s):
    """method -> tag -> (object, shift in cm, success, robot time in s)"""
    d = f"{F}/{s}"
    out = {"b0": {r["tag"]: (r["name"], round(100 * float(r["shift"])), r["success"] == "True", float(r["sim_elapsed_s"]))
                  for r in csv.DictReader(open(f"{d}/b0/trials.csv"))}}
    for m, p in (("next", "b0_next/parts.jsonl"), ("agpp", "agpp/parts.jsonl")):
        out[m] = {r["tag"]: (r["name"], round(100 * r["shift"]), bool(r["success"]), r["t"]) for r in jsonl(f"{d}/{p}")}
    out["m3"] = {r["tag"]: (r["name"], round(100 * r["shift"]), bool(r["success"]), r["sim_elapsed_s"])
                 for r in jsonl(f"{d}/m3/agpp_parts.jsonl")}
    tags = sorted(set.intersection(*[set(v) for v in out.values()]))
    return {m: [v[t] for t in tags] for m, v in out.items()}, tags


def boot(groups, rng):
    """95% interval of the mean over all values, resampling the groups"""
    groups = [np.asarray(g, float) for g in groups]
    stats = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean()
             for _ in range(DRAWS)]
    return np.percentile(stats, [2.5, 97.5])


def by_object(rows, values):
    g = defaultdict(list)
    for r, v in zip(rows, values):
        g[r[0]].append(v)
    return list(g.values())


def rate(rows, rng):
    ok = [r[2] for r in rows]
    lo, hi = boot(by_object(rows, ok), rng)
    return 100 * np.mean(ok), 100 * lo, 100 * hi


def paired(a, b, rng):
    """a minus b in points, its interval, and the exact McNemar p"""
    d = [int(x[2]) - int(y[2]) for x, y in zip(a, b)]
    lo, hi = boot(by_object(a, d), rng)
    only_a, only_b = sum(v > 0 for v in d), sum(v < 0 for v in d)
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return 100 * np.mean(d), 100 * lo, 100 * hi, only_a, only_b, p


def sort_piles():
    out = {}
    for m in ("b0", "agpp_sort"):
        rows = [r for r in jsonl(f"results/sort/final/{m}.jsonl") if "error" not in r]
        out[m] = {r["tag"]: r for r in rows}
    tags = sorted(set(out["b0"]) & set(out["agpp_sort"]))
    return {m: [v[t] for t in tags] for m, v in out.items()}, tags


def six_piles():
    """Piles of six (Table III): the 25 piles with every object 10 cm from the bin, resampling piles."""
    out = {m: {r["tag"]: r for r in jsonl(f"results/pile/gap/{m}.jsonl") if "error" not in r} for m in ("b0", "agpp_pile")}
    tags = sorted(set(out["b0"]) & set(out["agpp_pile"]))
    ok = {m: np.array([out[m][t]["cleared"] for t in tags]) for m in out}
    n = np.array([out["b0"][t]["n"] for t in tags])
    lo, hi = boot([[x] for x in (ok["agpp_pile"] - ok["b0"]) / n], np.random.default_rng(SEED))
    gain = 100 * (ok["agpp_pile"].sum() - ok["b0"].sum()) / n.sum()
    print(f"\nPiles of six, at least 5 points above B0 (own draws, so the numbers above don't move): B0 "
          f"{ok['b0'].sum()}/{n.sum()}, AnyGrasp++ {ok['agpp_pile'].sum()}/{n.sum()}, {gain:+.1f} "
          f"({100 * lo:+.1f} to {100 * hi:+.1f}) on {len(tags)} piles -> {'met' if gain >= 5 else 'missed'}")


def main():
    rng = np.random.default_rng(SEED)
    data = {s: load(s)[0] for s, _ in SETS}

    print("Main table: success, 95% interval resampling objects")
    print(f"{'':20s}" + "".join(f"{name:>34s}" for _, name in SETS))
    for m, name, _, _ in METHODS:
        cells = []
        for s, _ in SETS:
            R = data[s][m]
            v, lo, hi = rate(R, rng)
            cells.append(f"{sum(r[2] for r in R)}/{len(R)} = {v:.1f}% ({lo:.0f} to {hi:.0f})")
        print(f"{name:20s}" + "".join(f"{c:>34s}" for c in cells))

    print("\nAnyGrasp++ minus each method, points (interval), scenes only ours / only theirs, McNemar p")
    for s, sname in SETS:
        for m, name, _, _ in METHODS[:3]:
            d, lo, hi, a, b, p = paired(data[s]["agpp"], data[s][m], rng)
            print(f"  {sname:24s} vs {name:18s} {d:+5.1f} ({lo:+.1f} to {hi:+.1f})  {a:3d} / {b:3d}  p = {p:.1g}")

    print("\nRobot time per scene in the simulation (mean, s)")
    for s, sname in SETS:
        t = {m: np.mean([r[3] for r in data[s][m]]) for m, _, _, _ in METHODS}
        print(f"  {sname:24s} B0 {t['b0']:.1f} (2 s hold, slower carry), B0 + next grasp {t['next']:.1f}, "
              f"midpoint {t['m3']:.1f} (set down, new image), AnyGrasp++ {t['agpp']:.1f}")

    print("\nThresholds from the proposal")
    main_ = data["main"]
    big = [i for i, r in enumerate(main_["b0"]) if r[1] >= 6]
    zero = [i for i, r in enumerate(main_["b0"]) if r[1] == 0]
    for label, idx, test in (("6-8 cm shift, AnyGrasp++ at least 15 points above B0", big, lambda d, lo: d >= 15),
                             ("no shift, at most 2 points below B0, interval above -7", zero,
                              lambda d, lo: d >= -2 and lo > -7)):
        d, lo, hi, a, b, p = paired([main_["agpp"][i] for i in idx], [main_["b0"][i] for i in idx], rng)
        print(f"  {label}: {d:+.1f} ({lo:+.1f} to {hi:+.1f}) on {len(idx)} scenes -> {'met' if test(d, lo) else 'missed'}")
    d, lo, hi, a, b, p = paired(data["new"]["agpp"], data["new"]["b0"], rng)
    print(f"  irregular shapes (kept-aside objects), at least 5 points above B0: {d:+.1f} ({lo:+.1f} to {hi:+.1f})"
          f" -> {'met' if d >= 5 else 'missed'}")
    b0z = rate([main_["b0"][i] for i in zero], rng)
    print(f"  B0 at least 80% with no shift (minimum tier check): {b0z[0]:.0f}% -> {'met' if b0z[0] >= 80 else 'missed'}")
    S, piles = sort_piles()
    ok = {m: np.array([r["cleared"] for r in S[m]]) for m in S}
    n = np.array([r["n"] for r in S["b0"]])
    diff = (ok["agpp_sort"] - ok["b0"]) / n
    lo, hi = boot([[x] for x in diff], rng)
    gain = 100 * (ok["agpp_sort"].sum() - ok["b0"].sum()) / n.sum()
    print(f"  sorting piles, at least 5 points above B0: B0 {ok['b0'].sum()}/{n.sum()}, AnyGrasp++ "
          f"{ok['agpp_sort'].sum()}/{n.sum()}, {gain:+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f}) on {len(piles)} piles"
          f" -> {'met' if gain >= 5 else 'missed'}")

    print("\nFailure modes (scenes)")
    for s, sname in SETS:
        A = {r["tag"]: r for r in jsonl(f"{F}/{s}/agpp/parts.jsonl")}
        B = list(csv.DictReader(open(f"{F}/{s}/b0/trials.csv")))
        print(f"  {sname}: AnyGrasp++ {dict(Counter(r['outcome'] for r in A.values() if not r['success']))}")
        print(f"  {' ' * len(sname)}  B0 {dict(Counter(r['outcome'] for r in B if r['success'] != 'True'))}")
        for o in ("turned in hand", "gave up"):
            sh = Counter(round(100 * r["shift"]) for r in A.values() if r["outcome"] == o)
            ob = Counter(r["name"] for r in A.values() if r["outcome"] == o).most_common(3)
            print(f"    AnyGrasp++ {o}: by shift (cm) {dict(sorted(sh.items()))}; most: "
                  + ", ".join(f"{k[:24]} {v}" for k, v in ob))
        tries = [t for r in A.values() for t in r["tries"] if not t["good"]]
        print(f"    failed lifts: {len(tries)}, with no pad on the object {sum(t['pads'] == 0 for t in tries)}")

    plot(data, S, rng)
    six_piles()


def plot(data, S, rng):
    # IEEE style: Times, boxed axes with ticks inside, dotted grid, (a) to (c) under the panels
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                         "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True, "xtick.major.size": 3, "ytick.major.size": 3,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "grid.linestyle": ":",
                         "grid.linewidth": 0.5, "grid.color": "#9A9A9A", "legend.frameon": True,
                         "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0,
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.0), gridspec_kw={"width_ratios": [1.4, 1.05, 0.95]})
    shifts = (0, 2, 4, 6, 8)
    for j, (m, name, c, mk) in enumerate(METHODS):
        R = data["main"][m]
        v = [rate([r for r in R if r[1] == sh], rng) for sh in shifts]
        x = np.array(shifts) + (j - 1.5) * 0.22
        y = [a[0] for a in v]
        ax[0].errorbar(x, y, yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], color=c, marker=mk, ms=4,
                       lw=1.4, elinewidth=0.9, capsize=1.5, label=name)
        R = data["new"][m]
        v, lo, hi = rate(R, rng)
        ax[1].errorbar([j], [v], yerr=[[v - lo], [hi - v]], color=c, marker=mk, ms=5, elinewidth=1.0, capsize=2)
    ax[0].set(xlabel="Hidden weight shift (cm)\n(a)", ylabel="Success (% of scenes)", xticks=shifts, ylim=(0, 100))
    ax[1].set(xticks=range(4), xticklabels=["B0", "B0 +\nnext", "Mid-\npoint", "Any-\nGrasp++"], ylim=(0, 100),
              ylabel="Success (% of scenes)", xlabel="(b)", xlim=(-0.6, 3.6))
    levels = ("easy", "medium", "hard")
    for j, (m, name, c, mk) in enumerate((("b0", "B0", "#4D4D4D", "o"), ("agpp_sort", "AnyGrasp++", "#0072B2", "D"))):
        v, err = [], [[], []]
        for lv in levels:
            R = [r for r in S[m] if r["tag"].startswith(lv)]
            frac = np.array([r["cleared"] / r["n"] for r in R])
            lo, hi = boot([[x] for x in frac], rng)
            v.append(100 * frac.mean())
            err[0].append(100 * (frac.mean() - lo))
            err[1].append(100 * (hi - frac.mean()))
        ax[2].errorbar(np.arange(3) + (j - 0.5) * 0.18, v, yerr=err, color=c, marker=mk, ms=4, lw=0, elinewidth=1.0,
                       capsize=2)
    ax[2].set(xticks=range(3), xticklabels=levels, xlim=(-0.5, 2.5), ylim=(0, 100), xlabel="Pile level\n(c)",
              ylabel="Objects sorted (%)")
    for a in ax:
        a.yaxis.grid(True)
        a.set_axisbelow(True)
    ax[1].tick_params(axis="x", labelsize=7, top=False)
    ax[2].tick_params(axis="x", top=False)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=8, handlelength=2.0, columnspacing=2.0)
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.89))
    for ext in ("png", "pdf"):
        fig.savefig(f"{F}/fig_final.{ext}", dpi=300, metadata={"CreationDate": None} if ext == "pdf" else None)
    print(f"\nfigure: {F}/fig_final.png and .pdf")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    main()
