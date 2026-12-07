"""The other figures in the final report, from files in the repo (needs ffmpeg for the video frames).

    python scripts/report_figures.py

    fig_strip.jpg      the hammer with its CoM shifted 8 cm, GSNet alone against AnyGrasp++ (frames of the videos)
    fig_objects.jpg    the nine main objects in a row, see-through, CoM at the five shifts
    fig_sort.jpg       a hard sorting pile at the start
    fig_outcomes.pdf   what happened in every final-test scene, B0 and AnyGrasp++, by shift
    fig_contact.pdf    executed refined grasps: success against the weight's distance and against pad contact

Intervals are 95%, resampling objects, 4000 draws, seed 0, as in final_results.py.
"""
import csv
import json
import os
import subprocess
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

import final_results as FR

F = "results/final"
STYLE = {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6}

# video, time in the video (s), caption under the frame
STRIP = (("GSNet alone (B0)", "results/videos/048_hammer__s8__k0__b0.mp4",
          ((6.0, "grasps the head"), (8.5, "lifts, holds 2 s"), (11.0, "the handle swings down"),
           (14.0, "carries it turned"), (18.8, "in the bin, turned: fail"))),
         ("AnyGrasp++", "results/videos/048_hammer__s8__k0__agpp.mp4",
          ((5.0, "grasps the head"), (7.5, "the lift check fails"), (10.0, "sets it down, tips it up"),
           (13.0, "carries it hanging"), (22.0, "in the bin: success"))))


def frame(video, t, tmp):
    """one frame as an array, with the burned-in labels painted over and cropped to the robot and the bin"""
    out = os.path.join(tmp, "f.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", video, "-frames:v", "1", out], check=True)
    a = mpimg.imread(out)[..., :3].copy()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "0", "-i", video, "-frames:v", "1", out], check=True)
    sky = mpimg.imread(out)[:64, 600, :3]  # the background behind the top labels, from the first frame
    for x0, x1 in ((6, 262), (828, 956)):
        a[:64, x0:x1] = sky[:, None, :]
    return a[55:565, 110:850]


def strip():
    fig, ax = plt.subplots(2, 5, figsize=(7.16, 2.3), gridspec_kw={"wspace": 0.04, "hspace": 0.2})
    with tempfile.TemporaryDirectory() as tmp:
        for i, (who, video, shots) in enumerate(STRIP):
            for j, (t, what) in enumerate(shots):
                a = ax[i, j]
                a.imshow(frame(video, t, tmp))
                a.set_xticks([])
                a.set_yticks([])
                for s in a.spines.values():
                    s.set_linewidth(0.4)
                    s.set_color("#999999")
                a.set_xlabel(what, fontsize=7, labelpad=2)
            ax[i, 0].set_ylabel(who, fontsize=8, labelpad=4)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.995, bottom=0.075)
    fig.savefig(f"{F}/fig_strip.jpg", dpi=300, pil_kwargs={"quality": 88})
    plt.close(fig)


def objects():
    names = [r["name"] for r in csv.DictReader(open("results/objects/final_set.csv")) if "drill" not in r["name"]]
    short = {"048_hammer": "hammer", "072-a_toy_airplane": "toy airplane", "073-g_lego_duplo": "Duplo car",
             "Elephant": "elephant", "MINI_EXCAVATOR": "excavator", "Shark": "shark",
             "SpiderMan_Titan_Hero_12Inch_Action_Figure_oo1qph4wwiW": "action figure",
             "Thomas_Friends_Wooden_Railway_Deluxe_Track_Accessory_Pack": "track pack",
             "Victor_Reversible_Bookend": "bookend"}
    fig, ax = plt.subplots(1, 9, figsize=(7.16, 0.74), gridspec_kw={"wspace": 0.03})
    for a, n in zip(ax.flat, names):
        img = mpimg.imread(f"results/midpoint/gallery/{n}.png")[150:580, 140:760]
        a.imshow(img)
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        a.set_xlabel(short.get(n, n), fontsize=7, labelpad=1)
    fig.subplots_adjust(left=0.03, right=0.995, top=0.995, bottom=0.2)
    fig.savefig(f"{F}/fig_objects.jpg", dpi=300, pil_kwargs={"quality": 88})
    plt.close(fig)


def sort_scene():
    img = mpimg.imread("results/sort_videos/hard500.jpg")[52:480, 30:700]
    fig = plt.figure(figsize=(3.0, 3.0 * img.shape[0] / img.shape[1]))
    a = fig.add_axes((0, 0, 1, 1))
    a.imshow(img)
    a.axis("off")
    fig.savefig(f"{F}/fig_sort.jpg", dpi=300, pil_kwargs={"quality": 88})
    plt.close(fig)


# outcome, color, which raw outcomes it holds
MODES = (("Success", "#009E73", ("success",)),
         ("Turned in the hand", "#E69F00", ("turned in hand",)),
         ("Never held", "#882255",
          ("gave up", "no grip (closed on air)", "no grip (blocked on approach)")),
         ("No reachable grasp", "#BBBBBB", ("no reachable grasp",)),
         ("Dropped, missed bin", "#222222", ("dropped", "missed the bin", "ejected at release (simulation)")))


def outcomes():
    groups = []
    for s in ("main", "new"):
        A = [json.loads(line) for line in open(f"{F}/{s}/agpp/parts.jsonl")]
        B = list(csv.DictReader(open(f"{F}/{s}/b0/trials.csv")))
        b = [(round(100 * float(r["shift"])), r["outcome"]) for r in B]
        a = [(round(100 * r["shift"]), r["outcome"]) for r in A]
        if s == "main":
            for sh in (0, 2, 4, 6, 8):
                groups.append((f"{sh}", [o for x, o in b if x == sh], [o for x, o in a if x == sh]))
        else:
            groups.append(("kept-\naside", [o for _, o in b], [o for _, o in a]))
    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    w, seen = 0.38, set()
    for g, (label, b, a) in enumerate(groups):
        for k, (rows, dx) in enumerate(((b, -w / 2 - 0.02), (a, w / 2 + 0.02))):
            bottom = 0.0
            for name, c, raw in MODES:
                h = 100 * sum(o in raw for o in rows) / len(rows)
                if h:
                    ax.bar(g + dx, h, w, bottom=bottom, color=c, edgecolor="white", linewidth=0.6,
                           label=None if name in seen else name)
                    seen.add(name)
                bottom += h
            ax.text(g + dx, 101.5, "B0" if k == 0 else "A++", ha="center", va="bottom", fontsize=5.5, color="#333333")
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.axvline(4.5, color="#999999", lw=0.6, ls=":")
    ax.text(0.4, -0.24, "Hidden weight shift (cm), 9 objects", ha="center", va="top", fontsize=7.5, transform=ax.transAxes)
    ax.set_ylabel("Scenes (%)")
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 25))
    h, lab = ax.get_legend_handles_labels()
    order = [lab.index(m[0]) for m in MODES if m[0] in lab]
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", ncol=3, frameon=False,
               fontsize=6.5, handlelength=1.0, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.03, 1, 0.86))
    fig.savefig(f"{F}/fig_outcomes.pdf")
    plt.close(fig)


def contact(rng):
    rows = [r for line in open("results/pool_ref/parts.jsonl") for r in json.loads(line)["rows"]
            if "success" in r and r.get("lever_arm_cm") is not None]
    d = np.array([r["lever_arm_cm"] for r in rows])
    ok = np.array([bool(r["success"]) for r in rows], float)
    pads = np.array([r["pads"] for r in rows])
    obj = np.array([r["name"] for r in rows])

    def cell(m):
        g = [ok[m & (obj == o)] for o in np.unique(obj[m])]
        lo, hi = FR.boot(g, rng)
        return 100 * ok[m].mean(), 100 * lo, 100 * hi, int(m.sum())

    plt.rcParams.update(STYLE)
    fig, ax = plt.subplots(1, 2, figsize=(3.45, 1.72), gridspec_kw={"width_ratios": [1.15, 1]})
    edges = (0, 1, 2, 3, 4, 6, 8, 12, 99)
    x = (0.5, 1.5, 2.5, 3.5, 5, 7, 10, 14)
    v = [cell((d >= lo) & (d < hi)) for lo, hi in zip(edges[:-1], edges[1:])]
    ax[0].errorbar(x, [c[0] for c in v], yerr=[[c[0] - c[1] for c in v], [c[2] - c[0] for c in v]], color="#0072B2",
                   marker="o", ms=3.5, lw=1.3, elinewidth=0.8, capsize=1.5)
    b0 = [float(r["lever_arm_cm"]) for r in csv.DictReader(open(f"{F}/main/b0/trials.csv")) if r["lever_arm_cm"]]
    m = float(np.median(b0))
    ax[0].axvline(m, color="#4D4D4D", lw=0.8, ls="--")
    ax[0].text(m + 0.4, 92, f"B0's median\ngrasp, {m:.1f} cm", fontsize=6, va="top", color="#333333")
    ax[0].set(xlabel="Weight to closing axis (cm)", ylabel="Grasps that work (%)", ylim=(0, 100), xlim=(0, 15.5),
              title="(a) all grasps")
    edges = (0, 1, 4, 8, 11, 14, 17, 99)
    x = (0, 2, 5.5, 9, 12, 15, 19)  # 0, 1-3, 4-7, 8-10, 11-13, 14-16, 17 or more
    near = d < 2
    v = [cell(near & (pads >= lo) & (pads < hi)) for lo, hi in zip(edges[:-1], edges[1:])]
    ax[1].errorbar(x, [c[0] for c in v], yerr=[[c[0] - c[1] for c in v], [c[2] - c[0] for c in v]],
                   color="#0072B2", marker="o", ms=3.5, lw=1.3, elinewidth=0.8, capsize=1.5)
    ax[1].set(xlabel="Pad contact points", ylim=(0, 100), xticks=(0, 5, 10, 15, 20), xlim=(-1, 20.5),
              title="(b) weight within 2 cm")
    for a in ax:
        a.yaxis.grid(True, lw=0.4, color="#dddddd")
        a.set_axisbelow(True)
        a.title.set_size(7.5)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(f"{F}/fig_contact.pdf")
    plt.close(fig)
    print(f"weight within 2 cm: {100 * ok[near].mean():.0f}% of {near.sum()}; no pad touching "
          f"{v[0][0]:.0f}% of {v[0][3]}; 14 or more points "
          f"{100 * ok[near & (pads >= 14)].mean():.0f}% of {int((near & (pads >= 14)).sum())}; "
          f"B0 median distance {m:.1f} cm")


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    strip()
    objects()
    sort_scene()
    outcomes()
    contact(np.random.default_rng(FR.SEED))
    print(f"figures in {F}")
