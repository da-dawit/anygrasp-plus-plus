"""Find how the object moved between two images, so grasps found in the first one can be reused."""
import numpy as np
from scipy.spatial import cKDTree

KEEP = 0.8               # share of the points used in each step, the rest is hidden or noise


def _fit(a, b):
    """Rotation and translation that best map points a onto b."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def _thin(p, n, rng):
    return p if len(p) <= n else p[rng.choice(len(p), n, replace=False)]


def icp(src, dst, R, t, iters=40):
    tree = cKDTree(dst)
    for _ in range(iters):
        q = src @ R.T + t
        dist, j = tree.query(q)
        k = np.argsort(dist)[:int(KEEP * len(src))]
        R2, t2 = _fit(src[k], dst[j[k]])
        if np.abs(R2 - R).max() < 1e-5 and np.abs(t2 - t).max() < 1e-5:
            break
        R, t = R2, t2
    return R, t


def error(src, dst, R, t):
    """Mean nearest distance over the closest KEEP share, both ways [m]."""
    q = src @ R.T + t
    out = []
    for a, b in ((q, dst), (dst, q)):
        d = np.sort(cKDTree(b).query(a)[0])
        out.append(d[:int(KEEP * len(d))].mean())
    return float(np.mean(out))


def align(old, new, yaws=range(-180, 180, 20), n=1500, seed=0):
    """(R, t, error) with new = R old + t. Starts from several turns about the vertical, so a spun object is found."""
    rng = np.random.default_rng(seed)
    a, b = _thin(old, n, rng), _thin(new, n, rng)
    best = None
    for yaw in yaws:
        c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        R0 = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        t0 = new.mean(0) - R0 @ old.mean(0)
        R, t = icp(a, b, R0, t0)
        e = error(a, b, R, t)
        if best is None or e < best[2]:
            best = (R, t, e)
    R, t = icp(_thin(old, 4 * n, rng), _thin(new, 4 * n, rng), best[0], best[1])
    return R, t, error(a, b, R, t)
