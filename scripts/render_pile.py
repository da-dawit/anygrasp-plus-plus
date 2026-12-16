"""Videos of clearing a pile, the detector alone next to AnyGrasp++, replaying the logged runs of run_pile.py.

Same pile, same images (the detector service seeds each image by its name) and same wrist noise as the run. The camera
only reads the state. Needs the detector service running on the same queue as the run. On a machine with another CPU
the contact physics drifts within a few picks, so there it is a new run of the same pile rather than a replay.

    MUJOCO_GL=egl python scripts/render_pile.py --runs /root/pile_dev --tags pile003,pile007 --out results/pile_videos \
      --queue /root/detq --tables /root/an
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import render_lift as RV
import run_m3 as M3
import run_pile as P

RV.LABEL.setdefault("agpp_pile", "AnyGrasp++")
RV.LABEL.setdefault("agpp_sort", "AnyGrasp++")
WIDE = dict(lookat=(0.25, 0.0, 0.08), distance=2.05, azimuth=150.0, elevation=-36.0)  # tote and all three boxes


class Film(RV.Film):
    """render_lift's camera and clock; the end card says how many objects made it into the bin."""

    def close(self, text, good):
        RV.END[text] = text
        self.good_text = text if good else None
        RV.Film.close(self, text)

    def write(self, img, end=None):
        if end is not None and end == getattr(self, "good_text", None):
            end_was, RV.END["success"] = RV.END["success"], end  # green end card
            RV.Film.write(self, img, end)
            RV.END["success"] = end_was
        else:
            RV.Film.write(self, img, end)


def film(job):
    tag, kind, runs, path = job
    done = path.replace(".mp4", ".json")
    if os.path.exists(done) and os.path.exists(path):
        return json.load(open(done))
    sorting = "setup" in np.load(os.path.join(runs, "piles", tag + ".npz")).files
    if sorting:
        RV.RPL.CAM.update(WIDE)
    f = Film(path, RV.LABEL[kind])
    M3.FRAME_HOOK = f
    r = P.clear((os.path.join(runs, "piles", tag + ".npz"), runs, kind))
    text = f"{r.get('cleared', 0)} of {r.get('n', 0)} " + ("in their boxes" if sorting else "in the bin")
    f.close(text, r.get("cleared", 0) == r.get("n", -1))
    out = dict(tag=tag, kind=kind, cleared=r.get("cleared"), n=r.get("n"), picks=len(r.get("picks", [])),
               t=round(f.now, 1), video=os.path.basename(path), error=r.get("error"))
    json.dump(out, open(done, "w"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="folder of the logged run_pile.py runs")
    ap.add_argument("--tags", required=True)
    ap.add_argument("--out", default="results/pile_videos")
    ap.add_argument("--queue", required=True)
    ap.add_argument("--tables", default=None, help="the single-object ranking's tables, for agpp_pile")
    ap.add_argument("--pile-model", default=None, help="rank_pile.py's saved trees, for agpp_sort")
    ap.add_argument("--dev", default="results/pool_ref,results/pool_det,results/pool_ref_new")
    ap.add_argument("--methods", default="b0,agpp_pile", help="the two runs side by side, left first")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P.QUEUE = a.queue
    if a.tables:
        parts = [np.load(os.path.join(a.tables, f"tab_{r.replace('results/', '').replace('/', '_')}.npz"))
                 for r in a.dev.split(",")]
        P.TAB = {k: np.concatenate([q[k] for q in parts]) for k in ("X", "C", "y", "name")}  # clear() fits each pile's ranking
    if a.pile_model:
        import pickle
        P.PILE_MODEL = pickle.load(open(a.pile_model, "rb"))
    manifest = []
    for tag in a.tags.split(","):
        objs = json.loads(str(np.load(os.path.join(a.runs, "piles", tag + ".npz"))["objects"]))
        left, right = a.methods.split(",")
        res = {k: film((tag, k, a.runs, os.path.join(a.out, f"{tag}__{k}.mp4"))) for k in (left, right)}
        both = os.path.join(a.out, tag + ".mp4")
        RV.ff("-i", os.path.join(a.out, res[left]["video"]), "-i", os.path.join(a.out, res[right]["video"]),
              "-filter_complex", "[0:v]pad=iw+8:ih:0:0:white[a];[a][1:v]hstack=inputs=2:shortest=0,scale=1440:-2[v]",
              "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart", both)
        RV.ff("-ss", "3", "-i", both, "-frames:v", "1", "-q:v", "3", both.replace(".mp4", ".jpg"))
        RV.gif(both, both.replace(".mp4", ".gif"), 720, fps=10)
        manifest.append(dict(tag=tag, objects=[o["name"] for o in objs], left=res[left], right=res[right],
                             video=os.path.basename(both)))
        print(tag, {k: (v["cleared"], v["n"], v["t"]) for k, v in res.items()}, flush=True)
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
