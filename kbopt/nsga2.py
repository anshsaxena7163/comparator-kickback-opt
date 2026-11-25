"""
nsga2.py - NSGA-II (Deb, Pratap, Agarwal, Meyarivan, IEEE Trans. Evol. Comput.
2002) and a random-search baseline. Self-contained: numpy only.

How NSGA-II works, in five lines
--------------------------------
1. Start with N random designs and simulate them.
2. Make N children: pick parents by tournament, mix them (crossover), nudge
   them (mutation). Simulate the children.
3. Pool parents and children (2N designs) and sort them into "fronts":
   front 0 = designs nobody beats, front 1 = beaten only by front 0, ...
4. Keep the best N: whole fronts first; where a front does not fit, keep its
   most isolated members ("crowding distance") so the trade-off curve stays
   evenly covered.
5. Repeat from 2.

Constraints use Deb's rule: a feasible design always beats an infeasible one;
two infeasible designs are compared by how badly they violate.

The search works on x in [0, 1] per variable; the Problem maps x to a width.

Cross-check for the paper: pymoo ships a reference NSGA-II. Running both on
the same problem and getting similar hypervolume is a cheap credibility point.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

EvalFn = Callable[[np.ndarray, int], Tuple[np.ndarray, np.ndarray]]


# ---------------------------------------------------------------------------
# sorting
# ---------------------------------------------------------------------------
def domination_matrix(F: np.ndarray, CV: np.ndarray) -> np.ndarray:
    """D[i, j] is True when design i beats design j (constraint-domination)."""
    feas = CV <= 0
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    pareto = le & lt
    fi, fj = feas[:, None], feas[None, :]
    return (fi & ~fj) | (~fi & ~fj & (CV[:, None] < CV[None, :])) | (fi & fj & pareto)


def sort_fronts(F: np.ndarray, CV: np.ndarray) -> List[np.ndarray]:
    """Split the designs into fronts (list of index arrays, best first)."""
    D = domination_matrix(F, CV)
    n_beaten_by = D.sum(axis=0).astype(int)
    left = np.ones(len(F), bool)
    fronts = []
    while left.any():
        cur = np.nonzero(left & (n_beaten_by == 0))[0]
        if cur.size == 0:                       # cannot happen; guards against numeric oddities
            cur = np.nonzero(left)[0]
        fronts.append(cur)
        left[cur] = False
        n_beaten_by -= D[cur].sum(axis=0)
    return fronts


def crowding_distance(F: np.ndarray) -> np.ndarray:
    """How isolated each design is inside its front (bigger = more isolated).
    The extreme designs of each objective get infinity so they are never lost."""
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        o = np.argsort(F[:, k], kind="stable")
        f = F[o, k]
        span = f[-1] - f[0]
        d[o[0]] = d[o[-1]] = np.inf
        if span > 0:
            d[o[1:-1]] += (f[2:] - f[:-2]) / span
    return d


def rank_and_crowd(F: np.ndarray, CV: np.ndarray):
    fronts = sort_fronts(F, CV)
    rank = np.empty(len(F), int)
    crowd = np.empty(len(F))
    for r, idx in enumerate(fronts):
        rank[idx] = r
        crowd[idx] = crowding_distance(F[idx])
    return fronts, rank, crowd


# ---------------------------------------------------------------------------
# variation operators (all on the unit box [0, 1])
# ---------------------------------------------------------------------------
def latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """n points that cover every variable's range evenly."""
    X = np.empty((n, d))
    for j in range(d):
        X[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return X


def tournament(rank: np.ndarray, crowd: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    a, b = rng.integers(0, len(rank), n), rng.integers(0, len(rank), n)
    a_wins = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] >= crowd[b]))
    return np.where(a_wins, a, b)


def sbx(p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator, eta: float = 15.0, pc: float = 0.9):
    """Simulated binary crossover: children land near the parents, closer when eta is larger."""
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > pc:
        return c1, c2
    for j in range(len(p1)):
        if rng.random() > 0.5 or abs(p1[j] - p2[j]) < 1e-12:
            continue
        y1, y2 = min(p1[j], p2[j]), max(p1[j], p2[j])
        u = rng.random()

        def spread(beta: float) -> float:
            alpha = 2.0 - beta ** (-(eta + 1.0))
            if u <= 1.0 / alpha:
                return (u * alpha) ** (1.0 / (eta + 1.0))
            return (1.0 / (2.0 - u * alpha)) ** (1.0 / (eta + 1.0))

        bq = spread(1.0 + 2.0 * (y1 - 0.0) / (y2 - y1))
        a = 0.5 * ((y1 + y2) - bq * (y2 - y1))
        bq = spread(1.0 + 2.0 * (1.0 - y2) / (y2 - y1))
        b = 0.5 * ((y1 + y2) + bq * (y2 - y1))
        a, b = float(np.clip(a, 0.0, 1.0)), float(np.clip(b, 0.0, 1.0))
        if rng.random() < 0.5:
            a, b = b, a
        c1[j], c2[j] = a, b
    return c1, c2


def poly_mutation(x: np.ndarray, rng: np.random.Generator, eta: float = 20.0, pm: Optional[float] = None) -> np.ndarray:
    """Polynomial mutation: each variable is nudged with probability pm (default 1/n_var)."""
    y = x.copy()
    pm = 1.0 / len(x) if pm is None else pm
    for j in range(len(x)):
        if rng.random() >= pm:
            continue
        u, v = rng.random(), y[j]
        if u < 0.5:
            val = 2.0 * u + (1.0 - 2.0 * u) * (1.0 - v) ** (eta + 1.0)
            dq = val ** (1.0 / (eta + 1.0)) - 1.0
        else:
            val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * v ** (eta + 1.0)
            dq = 1.0 - val ** (1.0 / (eta + 1.0))
        y[j] = float(np.clip(v + dq, 0.0, 1.0))
    return y


# ---------------------------------------------------------------------------
# the optimisers
# ---------------------------------------------------------------------------
def nsga2(evaluate: EvalFn, n_var: int, pop: int = 48, gens: int = 40, seed: int = 0,
          init: Optional[np.ndarray] = None, callback: Optional[Callable] = None) -> Dict[str, np.ndarray]:
    """Run NSGA-II. `evaluate(X, gen)` returns (F, CV). `init` may hold designs
    (rows in [0, 1]) to plant in the first generation, e.g. a hand sizing.
    Returns the final population: {"X", "F", "CV", "rank"}."""
    if pop % 2:
        pop += 1
    rng = np.random.default_rng(seed)
    X = latin_hypercube(pop, n_var, rng)
    if init is not None:
        init = np.atleast_2d(init)[:pop]
        X[: len(init)] = init
    F, CV = evaluate(X, 0)
    fronts, rank, crowd = rank_and_crowd(F, CV)
    if callback:
        callback(0, X, F, CV, rank)
    for gen in range(1, gens + 1):
        parents = tournament(rank, crowd, pop, rng)
        kids = []
        for i in range(0, pop, 2):
            c1, c2 = sbx(X[parents[i]], X[parents[i + 1]], rng)
            kids += [poly_mutation(c1, rng), poly_mutation(c2, rng)]
        Q = np.array(kids)
        FQ, CVQ = evaluate(Q, gen)
        X, F, CV = np.vstack((X, Q)), np.vstack((F, FQ)), np.concatenate((CV, CVQ))
        fronts, rank, crowd = rank_and_crowd(F, CV)
        keep: List[int] = []
        for idx in fronts:
            if len(keep) + len(idx) <= pop:
                keep += idx.tolist()
            else:
                order = idx[np.argsort(-crowd[idx], kind="stable")]
                keep += order[: pop - len(keep)].tolist()
                break
        keep = np.array(keep)
        X, F, CV = X[keep], F[keep], CV[keep]
        fronts, rank, crowd = rank_and_crowd(F, CV)
        if callback:
            callback(gen, X, F, CV, rank)
    return {"X": X, "F": F, "CV": CV, "rank": rank}


def random_search(evaluate: EvalFn, n_var: int, n_evals: int, seed: int = 0, batch: int = 48,
                  callback: Optional[Callable] = None) -> Dict[str, np.ndarray]:
    """Baseline: the same simulation budget spent on uniformly random designs.
    If NSGA-II cannot beat this, the optimiser is not earning its keep."""
    rng = np.random.default_rng(seed)
    Xs, Fs, CVs = [], [], []
    done, gen = 0, 0
    while done < n_evals:
        n = min(batch, n_evals - done)
        X = rng.random((n, n_var))
        F, CV = evaluate(X, gen)
        Xs.append(X), Fs.append(F), CVs.append(CV)
        done += n
        if callback:
            callback(gen, X, F, CV, None)
        gen += 1
    X, F, CV = np.vstack(Xs), np.vstack(Fs), np.concatenate(CVs)
    _, rank, _ = rank_and_crowd(F, CV) if len(F) <= 4000 else (None, np.zeros(len(F), int), None)
    return {"X": X, "F": F, "CV": CV, "rank": rank}
