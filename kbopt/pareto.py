"""
pareto.py - non-dominated filtering and hypervolume (everything is minimised).

Design A "dominates" design B when A is no worse than B in every objective and
strictly better in at least one. The Pareto front is the set of designs that
nobody dominates: the best available trade-offs.

Hypervolume = the volume of objective space that a front dominates, measured
up to a fixed "reference point" (a deliberately bad corner). Bigger is better.
It is the standard single number for comparing two fronts, and it is what you
plot against the number of simulations to compare optimisers.
"""
from __future__ import annotations

import numpy as np


def nondominated_mask(F: np.ndarray) -> np.ndarray:
    """Boolean mask of the rows of F that no other row dominates.
    Exact duplicates are all kept."""
    F = np.asarray(F, float)
    n = F.shape[0]
    keep = np.zeros(n, bool)
    if n == 0:
        return keep
    # After a lexicographic sort, anything that dominates a row comes before it,
    # so each row only has to be compared with the rows kept so far.
    order = np.lexsort(F.T[::-1])
    front = np.empty_like(F)
    k = 0
    for i in order:
        x = F[i]
        fr = front[:k]
        if k and np.any(np.all(fr <= x, axis=1) & np.any(fr < x, axis=1)):
            continue
        front[k] = x
        k += 1
        keep[i] = True
    return keep


def _hv2(F: np.ndarray, ref: np.ndarray) -> float:
    o = np.argsort(F[:, 0], kind="stable")
    f1, f2 = F[o, 0], F[o, 1]
    best = np.minimum.accumulate(f2)                      # lowest f2 seen so far
    prev = np.concatenate(([ref[1]], best[:-1]))
    return float(np.sum((ref[0] - f1) * np.clip(prev - f2, 0.0, None)))


def _hv3(F: np.ndarray, ref: np.ndarray) -> float:
    """Sweep along the third objective. A 2-D "staircase" (the non-dominated
    set of the first two objectives among the points passed so far) is kept
    sorted, together with the area it dominates; the volume is that area
    integrated along the third objective."""
    import bisect
    o = np.argsort(F[:, 2], kind="stable")
    pts = F[o].tolist()
    xs: list = []          # staircase: x ascending ...
    ys: list = []          # ... y descending
    area, vol = 0.0, 0.0
    rx, ry, rz = float(ref[0]), float(ref[1]), float(ref[2])
    for n, (x, y, z) in enumerate(pts):
        i = bisect.bisect_left(xs, x)
        dominated = (i > 0 and ys[i - 1] <= y) or (i < len(xs) and xs[i] == x and ys[i] <= y)
        if not dominated:
            h = ys[i - 1] if i > 0 else ry          # current boundary height just left of x
            cur, j = x, i
            while j < len(xs) and ys[j] >= y:        # staircase points the new one dominates
                area += (xs[j] - cur) * (h - y)
                cur, h = xs[j], ys[j]
                j += 1
            end = xs[j] if j < len(xs) else rx
            area += (end - cur) * (h - y)
            xs[i:j] = [x]
            ys[i:j] = [y]
        z_next = pts[n + 1][2] if n + 1 < len(pts) else rz
        vol += area * (z_next - z)
    return vol


def hypervolume(F: np.ndarray, ref) -> float:
    """Exact hypervolume of the points F with respect to the reference point.
    Points that are not strictly better than `ref` in every objective are ignored."""
    ref = np.asarray(ref, float)
    F = np.asarray(F, float).reshape(-1, len(ref))
    F = F[np.all(F < ref, axis=1)]
    if F.shape[0] == 0:
        return 0.0
    m = F.shape[1]
    if m == 1:
        return float(ref[0] - F[:, 0].min())
    if m == 2:
        return _hv2(F, ref)
    if m == 3:
        return _hv3(F, ref)
    # more objectives: slice along the last one; between two consecutive values
    # the dominated region is a prism whose base is a lower-dimensional hypervolume
    F = F[nondominated_mask(F)]
    F = F[np.argsort(F[:, -1], kind="stable")]
    edges = np.concatenate((F[1:, -1], [ref[-1]]))
    vol = 0.0
    for i in range(F.shape[0]):
        thick = edges[i] - F[i, -1]
        if thick > 0:
            vol += thick * hypervolume(F[: i + 1, :-1], ref[:-1])
    return float(vol)


def normalise(F: np.ndarray, ideal, nadir) -> np.ndarray:
    """Scale each objective so that `ideal` maps to 0 and `nadir` to 1."""
    ideal, nadir = np.asarray(ideal, float), np.asarray(nadir, float)
    span = np.where(nadir > ideal, nadir - ideal, 1.0)
    return (np.asarray(F, float) - ideal) / span
