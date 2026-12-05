"""Where the weight is, from a test lift that didn't lift the object.

One end stays on the table, so the object rests on the hand and on one contact point e. The wrist gives the force F
and moment M of the hand on the object (about the TCP p). With the weight W known, the table pushes with f = W ez - F
at e, and the moments balance:

    x, y:  (c - p) x (0, 0, -W) + M + (e - p) x f = 0      one CoM c for each possible e
    z:     M_z + (e - p)_x f_y - (e - p)_y f_x = 0         e is on a line, and the line turns as the drag changes

e is searched on a grid over the visible footprint. Each grid point is weighted by the z balance over the lift and by
how likely its CoM is (inside the footprint, not too far from the visible center). The weighted CoMs are the belief.
"""
import numpy as np
from scipy.spatial import cKDTree

from . import m2 as M2

MIN_CARRY = 0.05         # the hand carries less than this share of the weight: it isn't holding the object
FULL_CARRY = 0.98        # more than this: the object is off the table and the wrist reads the CoM directly
T_TIP = 0.5              # the far end is the only contact from here on [s]
T_HOLD = 1.3             # start of the still part of the hold [s]
GRID = 0.0075            # contact grid [m]
IN_FOOT, FOOT_SD = 0.01, 0.005      # contact and CoM at most this far outside the visible footprint [m]
COM_SD = 0.04            # spread of the CoM around the visible center before touching [m]
MZ_SD = 0.01             # z balance error of one reading: sensor noise and small motion [N m]
CORR = 10                # readings this many samples apart count as independent


def com_from_contact(F, M, p, e, W):
    """Horizontal CoM (..., 2) for table contacts e (..., 3)."""
    f = np.array([0.0, 0.0, W]) - F
    T = M + np.cross(e - p, f)
    return p[:2] + np.stack([-T[..., 1], T[..., 0]], -1) / W


def com_lifted(F, M, p):
    """Horizontal CoM when the hand carries all of the weight."""
    return p[:2] + np.array([-M[1], M[0]]) / F[2]


def belief(t, F, M, p, obj, W, mz_sd=MZ_SD, com_sd=COM_SD):
    """Weighted CoM samples (c (K, 2), w (K,)) from the readings of a test lift, or None if the hand wasn't holding
    the object. t (N,), F, M, p (N, 3); obj: the object's cloud before the lift."""
    hold = t > T_HOLD
    Fh, Mh, ph = (np.median(v[hold], 0) for v in (F, M, p))
    if Fh[2] < MIN_CARRY * W:
        return None
    if Fh[2] > FULL_CARRY * W:
        return com_lifted(Fh, Mh, ph)[None], np.ones(1)
    tree = cKDTree(obj[:, :2])
    lo, hi = obj[:, :2].min(0) - IN_FOOT, obj[:, :2].max(0) + IN_FOOT
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], GRID), np.arange(lo[1], hi[1], GRID))
    e = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1)
    out = tree.query(e[:, :2])[0]
    e, out = e[out < IN_FOOT + 3 * FOOT_SD], out[out < IN_FOOT + 3 * FOOT_SD]
    c = com_from_contact(Fh, Mh, ph, e, W)
    k = t > T_TIP
    f = np.array([0.0, 0.0, W]) - F[k]
    res = M[k, 2] + (e[:, None, 0] - p[k, 0]) * f[:, 1] - (e[:, None, 1] - p[k, 1]) * f[:, 0]
    lw = -0.5 * (res ** 2).sum(1) / mz_sd ** 2 / CORR
    lw -= 0.5 * (np.maximum(out - IN_FOOT, 0) / FOOT_SD) ** 2
    lw -= 0.5 * (np.maximum(tree.query(c)[0] - IN_FOOT, 0) / FOOT_SD) ** 2
    lw -= 0.5 * ((c - M2.com_prior(obj)[0][:2]) ** 2).sum(1) / com_sd ** 2
    w = np.exp(lw - lw.max())
    keep = w > 1e-4
    return c[keep], w[keep] / w[keep].sum()


def mean(c, w):
    return (w[:, None] * c).sum(0)
