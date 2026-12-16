"""Videos and GIFs of run_lift.py next to the detector alone (run_b0.py), on scenes from the logged runs.

Both sides replay the logged trial: same scene, grasps, ranking and wrist noise. The camera only reads the state.
Each side shows what the arm is doing and a clock in robot time. The manifest says if the replay matched the log.

    MUJOCO_GL=egl python scripts/render_lift.py --picks results/videos/picks.json --out results/videos
"""
import argparse
import csv
import json
import os
import subprocess
import sys
from multiprocessing import get_context

os.environ.setdefault("B0_MASS", "0.45")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import render_plain as RPL  # (plain floor and sky, visual only)
import run_b0 as B
import run_lift as L
import run_m3 as M3
from anygrasp_pp import rank as K

FPS, W, H = 30, 960, 720
LABEL = {"b0": "Detector alone", "agpp": "AnyGrasp++"}
DOING = {"reach": "reaching", "descend": "reaching", "close": "closing", "lift": "lifting",
         "lift and hold": "lifting, 2 s hold", "tip up": "tipping it up", "back": "putting it back",
         "next grasp": "next grasp", "carry": "carrying", "place": "placing", "release": "letting go"}
END = {"success": "in the bin", "turned in hand": "turned in the hand", "dropped": "dropped",
       "missed the bin": "missed the bin", "gave up": "no grasp held", "no reachable grasp": "no reachable grasp"}


class Film(RPL.Film):
    """render_plain's camera, plus what the arm is doing and the robot clock."""

    def __init__(self, path, label):
        super().__init__(path, label)
        self.t0, self.now = None, 0.0

    def __call__(self, m, d):
        if self.t0 is None and self.phase == "reach":
            self.t0 = d.time
        self.now = d.time - self.t0 if self.t0 is not None else 0.0
        super().__call__(m, d)

    def write(self, img, end=None):
        from PIL import Image, ImageDraw
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im, "RGBA")

        def text(x, y, s, fill):
            if s:
                dr.rounded_rectangle([x - 10, y - 6, x + dr.textlength(s, font=self.font) + 10, y + 38], 8,
                                     fill=(255, 255, 255, 200))
                dr.text((x, y), s, font=self.font, fill=fill)
        clock = f"{self.now:4.1f} s"
        text(22, 16, self.label, (40, 40, 40))
        text(W - 22 - dr.textlength(clock, font=self.font), 16, clock, (40, 40, 40))
        text(22, H - 52, end or DOING.get(self.phase, ""),
             (40, 40, 40) if end is None else (30, 130, 60) if end == END["success"] else (190, 50, 40))
        self.p.stdin.write(np.asarray(im).tobytes())

    def close(self, outcome, hold_s=1.5):
        if self.r is None:
            return
        img = self.r.render()
        for _ in range(int(hold_s * FPS)):
            self.write(img, END.get(outcome, outcome))
        self.p.stdin.close()
        self.p.wait()
        self.r.close()


def film(job):
    tr, data, kind, path = job
    done = path.replace(".mp4", ".json")
    if os.path.exists(done) and os.path.exists(path):  # filmed before: keep it
        return json.load(open(done))
    f = Film(path, LABEL[kind])
    if kind == "b0":
        B.FRAME_HOOK = f
        r = B.run_one((dict(tr, cand=0), data))
    else:
        M3.FRAME_HOOK = f
        r = L.run_scene((tr, data, os.path.dirname(path), "agpp", 3))
    if f.r is None and kind == "b0" and r.get("outcome") == "no reachable grasp":  # the arm never moves: a still
        m, d, arm, _ = B.build(tr)
        B.settle(m, d, arm)
        f(m, d)
        f.close(r["outcome"], hold_s=3.0)
    else:
        f.close(r.get("outcome"))
    steps = ["clean" if e["clean"] else "tipped" if e["tipped"] else "let go" for e in r.get("tries", [])]
    out = dict(tag=tr["tag"], kind=kind, outcome=r.get("outcome"), success=bool(r.get("success")),
               grasps=len(r.get("tries", [])) or 1, steps=steps, t=round(f.now, 1), video=os.path.basename(path))
    if f.r is not None:
        json.dump(out, open(done, "w"))
    return out


def ff(*a):
    subprocess.run([RPL.ffmpeg(), "-y", "-loglevel", "error", *a], check=True)


def gif(src, dst, width, fps=12):
    """Two-pass palette GIF, loops forever."""
    v = f"fps={fps},scale={width}:-2:flags=lanczos"
    ff("-i", src, "-filter_complex", f"[0:v]{v},split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
       f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0", dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", required=True,
                    help='json list of {"tag", "set", "note"}; set: main or new (development), final or kept (final test)')
    ap.add_argument("--out", default="results/videos")
    ap.add_argument("--main-data", default="../data/server/results/b0_m045_v2")
    ap.add_argument("--new-data", default="../data/train")
    ap.add_argument("--final-data", default="results/final/main", help="final test, nine objects: scenes/ and cache/")
    ap.add_argument("--kept-data", default="results/final/new", help="final test, kept-aside objects")
    ap.add_argument("--dev", default="results/pool_ref,results/pool_det,results/pool_ref_new@../data/train",
                    help="runs the ranking is fit on, as in run_lift.py")
    ap.add_argument("--dev-data", default="../data/server/results/b0_m045_v2")
    ap.add_argument("--tables", default=None, help="folder with tab_<run>.npz (rank.table() of each --dev run, as in results/rank_tables)")
    ap.add_argument("--logged", default="results/tip/lift4/dev_nofb_more,results/tip/lift3/new_nofb_more")
    ap.add_argument("--logged-b0", default="../data/server/results/b0_m045_v2/candidates.csv,results/new_objects/b0_trials.csv")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    L.P_LOW = 0.0
    picks = json.load(open(a.picks))
    sets = {"main": (a.main_data, "results/objects/final_set.csv", range(0, 6)),
            "new": (a.new_data, "results/train/new_dev.csv", range(0, 10)),
            "final": (a.final_data, "results/objects/final_set.csv", range(12, 18)),
            "kept": (a.kept_data, "results/train/new_test.csv", range(0, 10))}
    trs, names = {}, {p["tag"].split("__s")[0] for p in picks}
    for s in {p["set"] for p in picks}:
        data, csv_, seeds = sets[s]
        only = os.path.join(a.out, f".objects_{s}.csv")  # only the objects in the clips need their models
        rows = [r for r in csv.DictReader(open(csv_)) if r["name"] in names]
        with open(only, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        trs.update({t["tag"]: (t, data) for t in B.trials(only, seeds)})
        os.remove(only)
    if a.tables:
        parts = [np.load(os.path.join(a.tables, f"tab_{r.split('@')[0].replace('results/', '').replace('/', '_')}.npz"))
                 for r in a.dev.split(",")]
        tab = {k: np.concatenate([p[k] for p in parts]) for k in ("X", "C", "y", "name")}
    else:
        tab = K.table(a.dev, a.dev_data)
    todo = [p for p in picks if not os.path.exists(os.path.join(a.out, f"{p['tag']}__agpp.json"))]
    for name in sorted({trs[p["tag"]][0]["name"] for p in todo}):  # only for scenes not filmed yet
        L.MODELS[name] = K.Model(tab, name, jobs=a.jobs)
    jobs = [(trs[p["tag"]][0], trs[p["tag"]][1], k, os.path.join(a.out, f"{p['tag']}__{k}.mp4"))
            for p in picks for k in ("b0", "agpp")]
    if a.jobs == 1:
        res = {(r["tag"], r["kind"]): r for r in map(film, jobs)}
    else:
        with get_context("fork").Pool(min(a.jobs, len(jobs)), maxtasksperchild=1) as pool:
            res = {(r["tag"], r["kind"]): r for r in pool.imap_unordered(film, jobs)}
    logged = {}
    for f in a.logged.split(","):
        if os.path.exists(os.path.join(f, "parts.jsonl")):
            logged.update({r["tag"]: r for r in map(json.loads, open(os.path.join(f, "parts.jsonl")))})
    b0_log = {}
    for f in a.logged_b0.split(","):
        if os.path.exists(f):
            b0_log.update({r["tag"]: r["outcome"] for r in csv.DictReader(open(f)) if r.get("cand", "0") == "0"})
    manifest = []
    for p in picks:
        b, g = res[p["tag"], "b0"], res[p["tag"], "agpp"]
        if not all(os.path.exists(os.path.join(a.out, x["video"])) for x in (b, g)):
            print(p["tag"], "| left out: one side never moved", b["outcome"], g["outcome"], flush=True)
            continue
        both = os.path.join(a.out, p["tag"] + ".mp4")
        ff("-i", os.path.join(a.out, b["video"]), "-i", os.path.join(a.out, g["video"]), "-filter_complex",
           "[0:v]pad=iw+8:ih:0:0:white[a];[a][1:v]hstack=inputs=2:shortest=0,scale=1440:-2[v]", "-map", "[v]",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", both)
        ff("-ss", "3", "-i", both, "-frames:v", "1", "-q:v", "3", both.replace(".mp4", ".jpg"))
        gif(both, both.replace(".mp4", ".gif"), 720)
        gif(os.path.join(a.out, g["video"]), os.path.join(a.out, p["tag"] + "__agpp.gif"), 480)
        log = logged.get(p["tag"], {})
        manifest.append(dict(p, video=os.path.basename(both), b0=b, agpp=g, logged_outcome=log.get("outcome"),
                             logged_grasps=len(log.get("tries", [])), logged_t=log.get("t"),
                             logged_b0=b0_log.get(p["tag"])))
        print(p["tag"], "| detector:", b["outcome"], b["t"], "s, logged", b0_log.get(p["tag"]), "| ours:", g["outcome"], g["grasps"], "grasps", g["t"],
              "s | logged:", log.get("outcome"), len(log.get("tries", [])), round(log.get("t", 0), 1), flush=True)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
