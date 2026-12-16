"""Builds page/index.html from page/template.html with the results embedded, so it opens from disk, no server.

    python scripts/build_page.py
"""
import csv
import json
import os

R = "results/midpoint"
TIP = "results/tip"
MAIN = "lift4/dev_nofb_more"  # run_lift.py, ranking from the main and the new development objects
NEW = "lift3/new_nofb_more"


def load(path, default=None):
    return json.load(open(path)) if os.path.exists(path) else default


def rows(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def b0_level(path):
    """Detector alone from the timed runs: one grasp, level lift with the 2 s hold."""
    return [r.get("level", r["first"]) for r in rows(path) if r.get("who") == "b0" and "error" not in r]


def cell(rs, ok, t=None):
    if not rs:
        return None
    return dict(ok=sum(map(ok, rs)), n=len(rs), t=None if t is None else sum(map(t, rs)) / len(rs))


def results():
    """Success and robot time per scene of each method on both object sets."""
    good = lambda r: bool(r.get("success"))
    new_tags = {r["tag"] for r in rows(os.path.join(TIP, NEW, "parts.jsonl"))}
    lift = lambda f: rows(os.path.join(TIP, f, "parts.jsonl"))
    return [
        dict(name="Detector alone: one grasp, 2 s hold",
             main=cell(b0_level(os.path.join(TIP, "two1.jsonl")), good, lambda r: r["t_all"]),
             new=cell(b0_level(os.path.join(TIP, "two_new.jsonl")), good, lambda r: r["t_all"])),
        dict(name="Detector, next grasp at once when the lift fails (up to 3)",
             main=cell(lift("lift1/dev_b0"), good, lambda r: r["t"]),
             new=cell(lift("lift1/new_b0"), good, lambda r: r["t"])),
        dict(name="AnyGrasp++ at the midpoint: test lift, set down, new image, one regrasp",
             main=cell(rows("results/m3_dev/agpp_parts.jsonl"), good),
             new=cell([r for r in rows("results/new_objects/m3/agpp_parts.jsonl") if r["tag"] in new_tags], good)),
        dict(name="AnyGrasp++ now (up to 3 grasps)", ours=True,
             main=cell(lift(MAIN), good, lambda r: r["t"]),
             new=cell(lift(NEW), good, lambda r: r["t"])),
    ]


FINAL = "results/final"  # seeds 12-17 for the nine objects, the 21 kept-aside objects (gpu/final_run.sh)


def final():
    """The same methods on the final scenes, nothing tuned on them."""
    good = lambda r: bool(r.get("success"))
    b0 = lambda d: [dict(success=r["success"] == "True", t=float(r["sim_elapsed_s"]))
                    for r in csv.DictReader(open(os.path.join(FINAL, d, "b0", "trials.csv")))]
    run = lambda d, p: [r for r in rows(os.path.join(FINAL, d, p)) if "error" not in r]
    if not os.path.exists(os.path.join(FINAL, "main", "agpp", "parts.jsonl")):
        return None
    return [
        dict(name="Detector alone: one grasp, 2 s hold",
             main=cell(b0("main"), good, lambda r: r["t"]), new=cell(b0("new"), good, lambda r: r["t"])),
        dict(name="Detector, next grasp at once when the lift fails (up to 3)",
             main=cell(run("main", "b0_next/parts.jsonl"), good, lambda r: r["t"]),
             new=cell(run("new", "b0_next/parts.jsonl"), good, lambda r: r["t"])),
        dict(name="AnyGrasp++ at the midpoint: test lift, set down, new image, one regrasp",
             main=cell(run("main", "m3/agpp_parts.jsonl"), good, lambda r: r["sim_elapsed_s"]),
             new=cell(run("new", "m3/agpp_parts.jsonl"), good, lambda r: r["sim_elapsed_s"])),
        dict(name="AnyGrasp++ now (up to 3 grasps)", ours=True,
             main=cell(run("main", "agpp/parts.jsonl"), good, lambda r: r["t"]),
             new=cell(run("new", "agpp/parts.jsonl"), good, lambda r: r["t"])),
    ]


def explorer():
    """Every development scene: the detector's grasp and what AnyGrasp++ did."""
    b0 = {r["tag"]: r["outcome"] for r in csv.DictReader(open("results/b0_m045_v2/candidates.csv"))
          if r["cand"] == "0"} if os.path.exists("results/b0_m045_v2/candidates.csv") else {}
    if not b0 and os.path.exists("../data/server/results/b0_m045_v2/candidates.csv"):
        b0 = {r["tag"]: r["outcome"] for r in csv.DictReader(open("../data/server/results/b0_m045_v2/candidates.csv"))
              if r["cand"] == "0"}
    out = []
    for r in rows(os.path.join(TIP, MAIN, "parts.jsonl")):
        steps = ["clean" if e["clean"] else "tipped" if e["tipped"] else "let go" for e in r["tries"]]
        out.append(dict(tag=r["tag"], name=r["name"], shift=round(100 * r["shift"]), seed=r["seed"],
                        b0=b0.get(r["tag"]), ours=r["outcome"], steps=steps, t=round(r.get("t", 0), 1)))
    return out


PILE = "results/pile/gap"  # Dec 14, every object 10 cm from the bin (the Dec 5 run: results/pile/final)
PILE_METHODS = (("b0", "Detector alone"), ("agpp_pile", "AnyGrasp++"))


def pile():
    """Clearing piles: each method on the piles every method finished."""
    runs = {m: {r["tag"]: r for r in rows(os.path.join(PILE, m + ".jsonl")) if "error" not in r} for m, _ in PILE_METHODS}
    runs = {m: v for m, v in runs.items() if v}
    if not runs:
        return None
    tags = sorted(set.intersection(*[set(v) for v in runs.values()]))
    out = []
    for m, name in PILE_METHODS:
        if m not in runs:
            continue
        R = [runs[m][t] for t in tags]
        c, n = sum(r["cleared"] for r in R), sum(r["n"] for r in R)
        picks = sum(len(r["picks"]) for r in R)
        miss = sum(e.get("pads", 99) <= 2 for r in R for e in r["picks"])
        out.append(dict(name=name, ours=m != "b0", ok=c, n=n, t=sum(r["t"] for r in R) / max(c, 1),
                        picks=picks / max(c, 1), miss=miss / max(picks, 1), per_pile=[r["cleared"] for r in R]))
    return dict(piles=len(tags), objects=6, rows=out, videos=load("results/pile_videos/manifest.json", []))


SORT = "results/sort/final"
SORT_METHODS = (("b0", "Detector alone"), ("agpp_sort", "AnyGrasp++"))
LEVELS = ("easy", "medium", "hard")


def sort():
    """Sorting piles of 12 into three boxes, per level, on the piles every method finished."""
    runs = {m: {r["tag"]: r for r in rows(os.path.join(SORT, m + ".jsonl")) if "error" not in r} for m, _ in SORT_METHODS}
    runs = {m: v for m, v in runs.items() if v}
    if not runs:
        return None
    tags = sorted(set.intersection(*[set(v) for v in runs.values()]))
    out = []
    for m, name in SORT_METHODS:
        if m not in runs:
            continue
        row = dict(name=name, ours=m != "b0")
        for lv in LEVELS + ("all",):
            R = [runs[m][t] for t in tags if lv == "all" or t.startswith(lv)]
            c, n = sum(r["cleared"] for r in R), sum(r["n"] for r in R)
            row[lv] = dict(piles=len(R), ok=c, n=n, t=sum(r["t"] for r in R) / max(c, 1),
                           think=sum(r["wait"] for r in R) / max(c, 1),
                           wrong=sum(w == "wrong box" for r in R for w in r["where"]),
                           picks=sum(len(r["picks"]) for r in R) / max(c, 1))
        out.append(row)
    return dict(piles={lv: sum(t.startswith(lv) for t in tags) for lv in LEVELS}, objects=12, rows=out,
                videos=load("results/sort_videos/manifest.json", []))


def main():
    videos = [dict(v, dir="../results/final_videos/") for v in load("results/final_videos/manifest.json", [])] + \
        [dict(v, dir="../results/videos/") for v in load("results/videos/manifest.json", [])]
    data = dict(videos=videos,
                results=results(), final=final(), explorer=explorer(), repro=load(os.path.join(R, "reproduction.json")), pile=pile(),
                sort=sort(),
                gallery=[dict(name=r["name"], source=r["source"])
                         for r in csv.DictReader(open("results/objects/final_set.csv"))])
    html = open("page/template.html").read()
    blob = json.dumps(data, separators=(",", ":"), default=float).replace("</", "<\\/")
    open("page/index.html", "w").write(html.replace("/*DATA*/", blob))
    print(f"page/index.html: {len(html) + len(blob)} bytes, {len(data['videos'])} videos, "
          f"{len(data['explorer'])} scenes")
    for r in data["results"]:
        print(" ", r["name"], {k: r[k] for k in ("main", "new")})


if __name__ == "__main__":
    main()
