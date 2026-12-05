"""How likely a checked grasp is to work, learned from executed grasps of other objects.

Two forests of random trees on the same features of the cloud and the grasp: one for the first grasp, and one that
also gets the CoM (the lever arm and the offset along the closing axis), for the regrasp. The CoM one is trained with
the true CoM of the executed grasps and is averaged over the CoM samples it is given.
"""
import json
import os

import numpy as np

from . import aim as A
from . import m2 as M2
from . import physics as P
from . import robot as RB
from .rig_trial import a_peak

MASS = 0.45              # mass the predicted contact cells are computed for [kg]
TREES, LEAF = 500, 10
N_COM = 60               # CoM samples used, heaviest first
FEATS = ("dstar d_vis ratio p_hold score approach width depth thick open inner deeper palm_gap height below_top top "
         "axis_tilt n_min n_max mirrored cells_min cells_max length breadth axis_along lat_vis").split()


def features(g, obj, prior):
    """Features of one grasp. g: pose, opening and the M2 features of run_pool; obj: object cloud (world)."""
    c0, V, half = prior
    R, t = np.asarray(g["R"]), np.asarray(g["t"])
    p, R_tcp = RB.grasp_to_tcp(R, t, g["depth"])
    axis = R_tcp[:, 1]
    q = (obj - t) @ R
    under = (np.abs(q[:, 1]) < A.HAND_HALF_W) & (np.abs(q[:, 2]) < A.HAND_HALF_T)       # below the palm
    gap = 100 * (q[under, 0].min() - (g["depth"] - A.PALM_TIP)) if under.any() else 5.0
    near = obj[np.linalg.norm(obj[:, :2] - p[:2], axis=1) < 0.03]
    _, info = M2.predicted_dstar(obj, p, R_tcp, g["open"], MASS, accel=a_peak())
    cells = info.get("pts_left", 0), info.get("pts_right", 0)
    ds, dv = 100 * g["dstar_pred"], 100 * g["d_vis"]
    return [ds, dv, dv / max(ds, 0.1), g["p_hold"], g["score"], g["approach_deg"], 100 * g["width"], 100 * g["depth"],
            g["thick"], g["open"], g["inner"], g.get("deeper", 0.0), np.clip(gap, -3, 5), 100 * p[2],
            100 * (near[:, 2].max() - p[2]) if len(near) else 0.0, 100 * obj[:, 2].max(), abs(axis[2]),
            min(g["n_left"], g["n_right"]), max(g["n_left"], g["n_right"]), float(info["mirrored"]), min(cells),
            max(cells), 200 * half[0], 200 * half[1], abs(axis[:2] @ V[:2, 0]), 100 * abs((c0 - p) @ axis)]


def com_features(ds, p, axis, com):
    """Lever arm, lever arm / predicted slip distance, offset along the closing axis [cm]. com (K, 3) -> (K, 3)."""
    r = np.atleast_2d(com) - p
    d = 100 * np.abs(r @ P.hinge_vector(axis)[0])
    return np.stack([d, d / max(ds, 0.1), 100 * np.abs(r @ axis)], 1)


def _scene_table(args):
    line, data = args
    r = json.loads(line)
    s = np.load(os.path.join(data, "scenes", r["tag"] + ".npz"))
    obj = M2.object_points(s["points"] @ s["R_wc"].T + s["p_wc"])
    prior = M2.com_prior(obj) if len(obj) >= 10 else None
    X, C, y = [], [], []
    for g in r["rows"]:
        if not g.get("reachable"):
            continue
        x = features(g, obj, prior)
        p, R = RB.grasp_to_tcp(np.asarray(g["R"]), np.asarray(g["t"]), g["depth"])
        X.append(x)
        C.append(com_features(x[0], p, R[:, 1], np.asarray(g["obj_com"]))[0])
        y.append(bool(g.get("success")))
    return r["rows"][0]["name"] if r["rows"] else "", X, C, y


def table(dev, data, jobs=32):
    """Features and outcomes of the executed grasps in the run folders `dev` (comma-separated). A run whose scenes are
    somewhere else than in `data` is given as run@folder."""
    from multiprocessing import Pool
    lines = []
    for d in dev.split(","):
        d, _, scenes = d.partition("@")
        runs = list(open(os.path.join(d, "parts.jsonl")))
        good = [line for line in runs if "error" not in json.loads(line)]
        if len(good) < len(runs):
            print(f"{d}: {len(runs) - len(good)} of {len(runs)} scenes failed and are left out", flush=True)
        lines += [(line, scenes or data) for line in good]
    X, C, y, name = [], [], [], []
    with Pool(jobs) as w:
        for n, x, c, s in w.imap(_scene_table, lines, chunksize=4):
            X += x
            C += c
            y += s
            name += [n] * len(x)
    return dict(X=np.array(X), C=np.array(C), y=np.array(y), name=np.array(name))


class Model:
    def __init__(self, tab, hold_out, seed=0, jobs=-1):
        """Fit without the object hold_out (a name, or several)."""
        from sklearn.ensemble import ExtraTreesClassifier
        k = ~np.isin(tab["name"], [hold_out] if isinstance(hold_out, str) else list(hold_out))
        self.hold_out = hold_out
        self.trees = []
        for X in (tab["X"], np.c_[tab["X"], tab["C"]]):
            m = ExtraTreesClassifier(TREES, min_samples_leaf=LEAF, max_features=0.5, n_jobs=jobs, random_state=seed)
            m.fit(X[k], tab["y"][k])
            m.n_jobs = 1
            self.trees.append(m)

    @staticmethod
    def design(cands, obj):
        prior = M2.com_prior(obj)
        return np.array([features(dict(c, **c["f"]), obj, prior) for c in cands])

    def first(self, cands, obj):
        """P(success) of each grasp from the image alone."""
        return self.trees[0].predict_proba(self.design(cands, obj))[:, 1]

    def known(self, cands, obj, com, w):
        """P(success) averaged over the CoM samples com (K, 3) with weights w."""
        k = np.argsort(-w)[:N_COM]
        com, w = com[k], w[k] / w[k].sum()
        X = self.design(cands, obj)
        rows = []
        for c, x in zip(cands, X):
            p, R = RB.grasp_to_tcp(c["R"], c["t"], c["depth"])
            rows.append(np.c_[np.repeat(x[None], len(com), 0), com_features(x[0], p, R[:, 1], com)])
        pr = self.trees[1].predict_proba(np.concatenate(rows))[:, 1]
        return pr.reshape(len(cands), len(com)) @ w
