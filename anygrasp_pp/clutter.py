"""What the cloud says about a grasp in a pile: the other objects around it, on top of it and between the fingers.

Only what the camera sees (the object points and which object each belongs to) goes in. Used to learn which grasps
hold in a pile (scripts/run_pile_pool.py, scripts/rank_pile.py) and to rank them (run_pile.py --method agpp_sort).
"""
import numpy as np
from scipy.spatial import cKDTree

CELL = 0.01              # footprint grid [m]
NEAR_XY = 0.06           # points within this of the grasp in x and y are looked at [m]
PAD_W, PAD_L = 0.011, 0.015          # half width and half length of the space between the pads [m]
FINGER_T, FINGER_L = 0.012, 0.045    # finger thickness, and how far it reaches from the pad center to the palm [m]
OVER = 0.01              # another object lies on this one where its points are this much higher in a cell [m]

NAMES = ("top_gap", "between_mine", "between_other", "finger_mine", "finger_other", "over_grasp", "load",
         "obj_top", "obj_pts", "wall", "n_objects")


def _keys(xy):
    c = np.floor(xy / CELL).astype(np.int64)
    return c[:, 0] * 1_000_003 + c[:, 1]


class Cloud:
    """One image's object points in the world with their object labels, ready for many grasps."""

    def __init__(self, scene, tote=None):
        """tote: (center xy, inner side) of the tote the pile lies in, or None."""
        w = scene["points"] @ scene["R_wc"].T + scene["p_wc"]
        lab = scene["labels"]
        keep = lab >= 0
        self.pts, self.lab = w[keep], lab[keep]
        self.tree = cKDTree(self.pts[:, :2])
        self.tote = tote
        self.floor = float(np.percentile(self.pts[:, 2], 1)) if len(self.pts) else 0.0
        self.n_objects = len(np.unique(self.lab))
        self._load = {}

    def load(self, k):
        """Share of object k's footprint where another object lies higher: something on it, or over it."""
        if k not in self._load:
            mine = self.lab == k
            p, q = self.pts[mine], self.pts[~mine]
            if not len(p) or not len(q):
                self._load[k] = 0.0
                return 0.0
            kp, kq = _keys(p[:, :2]), _keys(q[:, :2])
            order = np.lexsort((p[:, 2], kp))
            kp, zp = kp[order], p[order, 2]
            last = np.r_[kp[1:] != kp[:-1], True]
            cells, top = kp[last], zp[last]                  # object k's highest point per cell
            i = np.searchsorted(cells, kq)
            hit = (i < len(cells)) & (cells[np.minimum(i, len(cells) - 1)] == kq)
            over = hit & (q[:, 2] > top[np.minimum(i, len(cells) - 1)] + OVER)
            self._load[k] = float(len(np.unique(kq[over])) / len(cells))
        return self._load[k]

    def features(self, k, p_g, R_g, width):
        """Clutter features of a grasp on object k: pad center p_g, hand rotation R_g (z: approach, y: closing), opening
        width [m]. Point counts are of the camera's points, which are about 2 mm apart at this distance."""
        near = np.asarray(self.tree.query_ball_point(p_g[:2], NEAR_XY), int)
        pts, lab = self.pts[near], self.lab[near]
        mine = lab == k
        h = (pts - p_g) @ R_g                                   # hand frame: x across the pads, y closing, z approach
        side = np.abs(h[:, 0]) < PAD_W
        between = side & (np.abs(h[:, 1]) < width / 2) & (np.abs(h[:, 2]) < PAD_L)
        finger = side & (np.abs(np.abs(h[:, 1]) - width / 2 - FINGER_T / 2) < FINGER_T / 2) \
            & (h[:, 2] > -FINGER_L) & (h[:, 2] < PAD_L)
        obj = self.pts[self.lab == k]
        wall = 1.0
        if self.tote is not None:
            c, half = np.asarray(self.tote[0]), self.tote[1] / 2
            wall = float(min(half - abs(p_g[0] - c[0]), half - abs(p_g[1] - c[1])))
        return dict(top_gap=float(pts[:, 2].max() - p_g[2]) if len(pts) else 0.0,
                    between_mine=int((between & mine).sum()), between_other=int((between & ~mine).sum()),
                    finger_mine=int((finger & mine).sum()), finger_other=int((finger & ~mine).sum()),
                    over_grasp=int((~mine & (pts[:, 2] > p_g[2] + 0.02) &
                                    (np.linalg.norm(pts[:, :2] - p_g[:2], axis=1) < 0.03)).sum()),
                    load=self.load(k), obj_top=float(obj[:, 2].max() - self.floor) if len(obj) else 0.0,
                    obj_pts=int(len(obj)), wall=wall, n_objects=self.n_objects)


GRASP = ("score", "approach_deg", "width", "depth", "d_vis", "p_hold", "dstar_pred", "n_left", "n_right")


def vector(f, c):
    """One grasp's row for the pile ranking: its M2 features f (run_pool.features) and clutter features c."""
    return [float(f.get(n, 0.0)) for n in GRASP] + [float(c[n]) for n in NAMES]
