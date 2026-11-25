"""
analysis.py - post-processing of the evaluation logs.

Everything here works on the CSV logs written by Evaluator. Because each
logged design carries its metrics at EVERY source condition, a design can be
re-scored at any source without new simulations.

Vocabulary
----------
pool        every distinct design found in the logs you load (all runs together)
front at A  the designs of the pool that are Pareto-optimal for
            (energy, delay, kickback) when the comparator is driven by source A
excess kickback of design x at B
            K_B(x) divided by the lowest K_B of any pool design that uses no
            more energy and is no slower than x at B. 1.0 = nothing better is
            known; 3.0 = the same energy and speed were available with one
            third of the kickback. This is the paper's most readable number:
            take the front for source A, drive it from source B, and report
            how much kickback was left on the table.
"""
from __future__ import annotations

import json
import re
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import BASELINE, METRIC_KEYS, MIN_IN_AREA, TB, VAR_NAMES, YUAN_FIX
from .pareto import hypervolume, nondominated_mask, normalise


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_logs(paths: Sequence[str]) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """Read evaluation logs. Returns (long table, {run name: meta dict})."""
    frames, metas = [], {}
    for p in paths:
        if p.endswith(".final.csv") or not os.path.exists(p) or os.path.basename(p).startswith("sens_"):
            continue                    # final populations repeat the log; sens_* are 03_sensitivity tables
        df = pd.read_csv(p)
        if df.empty or not {"run", "source", "eval_id"} <= set(df.columns):
            continue                    # not an optimisation log
        frames.append(df)
        mp = p[:-4] + ".meta.json"
        if os.path.exists(mp):
            with open(mp) as fh:
                m = json.load(fh)
            metas[m.get("run", str(df["run"].iloc[0]))] = m
        else:                           # no .meta.json: read the settings off the run name
            run = str(df["run"].iloc[0])
            mt = re.match(r"^(nsga2|random)_(.+?)_(kb_[a-z_]+?)_s(\d+)$", run)
            if mt:
                metas[run] = {"run": run, "algo": mt.group(1), "mode": mt.group(2).replace("-", ":", 1),
                              "kb": mt.group(3), "seed": int(mt.group(4)), "pop": 48, "from_name": True}
    if not frames:
        raise SystemExit("no evaluation logs found")
    return pd.concat(frames, ignore_index=True), metas


def to_wide(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (run, eval_id). Columns: widths, gen, ok, and a
    (metric, source) pair for every metric at every source."""
    idx = ["run", "eval_id", "gen", "ok"] + VAR_NAMES
    wide = df.set_index(idx + ["source"])[METRIC_KEYS].unstack("source")
    return wide.reset_index()


def pool_designs(wide: pd.DataFrame) -> pd.DataFrame:
    """Distinct designs (by widths) across all runs."""
    key = [(v, "") for v in VAR_NAMES]
    return wide.drop_duplicates(subset=key).reset_index(drop=True)


def tb_params(metas: Dict[str, dict]) -> dict:
    """Thresholds used for feasibility. Taken from the run metadata when
    present, otherwise from the current config."""
    tb = TB()
    p = dict(vdd=tb.vdd, max_delay=tb.max_delay, vod_ok_frac=tb.vod_ok_frac,
             vrst_ok_frac=tb.vrst_ok_frac, lsb=tb.lsb, vid=tb.vid)
    for m in metas.values():
        p.update({k: m["tb"][k] for k in p if k in m.get("tb", {})})
        break
    return p


# ---------------------------------------------------------------------------
# scoring (must agree with evaluate.Problem - tests/test_all.py checks it)
# ---------------------------------------------------------------------------
def feasible(wide: pd.DataFrame, srcs: Sequence[str], p: dict) -> np.ndarray:
    ok = wide[("ok", "")].to_numpy() == 1
    area = wide[("w_in", "")].to_numpy(float) * wide[("l_in", "")].to_numpy(float)
    ok &= area >= MIN_IN_AREA * (1 - 1e-9)
    for s in srcs:
        d = wide[("delay", s)].to_numpy(float)
        ok &= np.isfinite(d) & (d <= p["max_delay"])
        ok &= wide[("vod_end", s)].to_numpy(float) >= p["vod_ok_frac"] * p["vdd"]
        ok &= wide[("vrst_min", s)].to_numpy(float) >= p["vrst_ok_frac"] * p["vdd"]
    return ok


def find_design(wide: pd.DataFrame, widths: Dict[str, float]) -> np.ndarray:
    """Row numbers of `wide` whose sizing equals `widths`."""
    m = np.ones(len(wide), bool)
    for v in VAR_NAMES:
        m &= np.isclose(wide[(v, "")].to_numpy(float), widths[v])
    return np.nonzero(m)[0]


def baseline_ref(wide: pd.DataFrame, srcs: Sequence[str], kb: str) -> Optional[Dict[str, float]]:
    """Kickback of the hand-sized BASELINE at each source (None if it is not in the logs)."""
    m = np.zeros(len(wide), bool)
    m[find_design(wide, BASELINE)] = True
    if not m.any():
        return None
    row = wide[m].iloc[0]
    return {s: float(row[(kb, s)]) for s in srcs}


def score(wide: pd.DataFrame, mode: str, kb: str, p: dict,
          ref: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Objectives F (n, n_obj) and feasibility mask for a mode
    ('fixed:NAME', 'ed:NAME', 'robust' or 'robust:A,B')."""
    kind, _, arg = mode.partition(":")
    all_src = list(wide["energy"].columns)
    if kind in ("fixed", "ed"):
        srcs = [arg]
    else:
        srcs = [a.strip() for a in arg.split(",")] if arg else all_src
    feas = feasible(wide, srcs, p)
    E = np.column_stack([wide[("energy", s)].to_numpy(float) for s in srcs])
    D = np.column_stack([wide[("delay", s)].to_numpy(float) for s in srcs])
    K = np.column_stack([wide[(kb, s)].to_numpy(float) for s in srcs])
    if kind == "robust":
        if ref is None:
            raise ValueError("robust scoring needs the baseline design in the logs")
        K = K / np.array([ref[s] for s in srcs])
        F = np.column_stack([E.mean(axis=1), D.max(axis=1), K.max(axis=1)])
    elif kind == "fixed":
        F = np.column_stack([E[:, 0], D[:, 0], K[:, 0]])
    else:
        F = np.column_stack([E[:, 0], D[:, 0]])
    feas &= np.all(np.isfinite(F), axis=1)
    return F, feas


def front_indices(F: np.ndarray, feas: np.ndarray) -> np.ndarray:
    """Row numbers of the feasible, non-dominated designs."""
    idx = np.nonzero(feas)[0]
    if idx.size == 0:
        return idx
    return idx[nondominated_mask(F[idx])]


# ---------------------------------------------------------------------------
# comparing fronts
# ---------------------------------------------------------------------------
def excess_kickback(F: np.ndarray, feas: np.ndarray, subset: np.ndarray, front: np.ndarray,
                    tol: float = 0.01) -> np.ndarray:
    """For each design in `subset`: its kickback divided by the lowest kickback
    among designs that are at least as good in energy AND delay (within `tol`).
    F columns: energy, delay, kickback. `front` holds the row numbers of the
    Pareto front for these objectives - searching it is enough, because any
    better design is itself beaten or matched by a front member. Infeasible
    members of `subset` get nan."""
    E, D, K = F[front, 0], F[front, 1], F[front, 2]
    out = np.full(len(subset), np.nan)
    for n, i in enumerate(subset):
        if not feas[i]:
            continue
        m = (E <= F[i, 0] * (1 + tol)) & (D <= F[i, 1] * (1 + tol))
        out[n] = F[i, 2] / min(K[m].min(), F[i, 2]) if m.any() else 1.0
    return out


def hv_norm(F: np.ndarray, subset: np.ndarray, ideal: np.ndarray, nadir: np.ndarray) -> float:
    """Hypervolume of `subset` after scaling each objective to [0, 1] between
    ideal and nadir; reference point 1.1 in every objective."""
    if len(subset) == 0:
        return 0.0
    return hypervolume(normalise(F[subset], ideal, nadir), [1.1] * F.shape[1])


def cross_evaluation(pool: pd.DataFrame, srcs: Sequence[str], kb: str, p: dict,
                     extra_sets: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, pd.DataFrame]:
    """Rows: 'the designs you would shortlist if you assumed source A'.
    Columns: 'the source that actually drives the comparator'.

    Returns these tables:
      excess_median  median excess kickback factor (1.0 = nothing lost)
      excess_p90     90th percentile of the same
      hv_ratio       hypervolume kept (1.0 = nothing lost)
      overlap        share of designs in common between the two fronts (Jaccard)
      infeasible     share of the row's designs that fail a constraint at the column source
    """
    scored = {s: score(pool, f"fixed:{s}", kb, p) for s in srcs}
    fronts = {s: front_indices(*scored[s]) for s in srcs}
    sets: Dict[str, np.ndarray] = {f"front@{s}": fronts[s] for s in srcs}
    if extra_sets:
        sets.update(extra_sets)
    names = list(sets)
    tabs = {k: pd.DataFrame(index=names, columns=list(srcs), dtype=float)
            for k in ("excess_median", "excess_p90", "hv_ratio", "overlap", "infeasible")}
    for b in srcs:
        F, feas = scored[b]
        fb = fronts[b]
        if fb.size == 0:
            continue
        ideal, nadir = F[fb].min(axis=0), F[fb].max(axis=0)
        hv_b = hv_norm(F, fb, ideal, nadir)
        for name, sub in sets.items():
            if len(sub) == 0:
                continue
            ex = excess_kickback(F, feas, sub, fb)
            good = sub[feas[sub]]
            tabs["infeasible"].loc[name, b] = 1.0 - len(good) / len(sub)
            if np.isfinite(ex).any():
                tabs["excess_median"].loc[name, b] = np.nanmedian(ex)
                tabs["excess_p90"].loc[name, b] = np.nanpercentile(ex, 90)
            tabs["hv_ratio"].loc[name, b] = hv_norm(F, good, ideal, nadir) / hv_b if hv_b > 0 else np.nan
            a, c = set(sub.tolist()), set(fb.tolist())
            tabs["overlap"].loc[name, b] = len(a & c) / max(1, len(a | c))
    return tabs


def convergence(wide_run: pd.DataFrame, mode: str, kb: str, p: dict, ideal, nadir,
                step: int, ref: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Hypervolume reached after n simulations, for one run (rows in eval order)."""
    w = wide_run.sort_values(("eval_id", "")).reset_index(drop=True)
    F, feas = score(w, mode, kb, p, ref)
    ns, hvs = [], []
    step = max(step, len(w) // 20)                      # about twenty points on the curve
    for n in list(range(step, len(w), step)) + [len(w)]:
        idx = np.nonzero(feas[:n])[0]
        ns.append(n)
        hvs.append(hv_norm(F, idx, ideal, nadir))
    return np.array(ns), np.array(hvs)


# ---------------------------------------------------------------------------
# designing to a specification
# ---------------------------------------------------------------------------
def spec_designs(pool: pd.DataFrame, srcs: Sequence[str], kb: str, p: dict,
                 k_spec: Optional[float] = None, d_spec: Optional[float] = None):
    """The designer's view: "kickback below k_spec volts and delay below d_spec
    seconds - what is the cheapest sizing?"

    For each source: the lowest-energy pool design that meets the spec with
    that source. Plus one design that meets it with EVERY source ("all").

    Returns (picks, k_spec, d_spec, auto) where picks maps a source name (or
    "all") to a pool row number, or to None when nothing in the pool meets the
    spec. When a limit is not given it is chosen automatically:
        d_spec = three times the fastest feasible delay in the pool
        k_spec = 1.1 x the lowest kickback the most demanding source can reach
                 (so that the spec is reachable everywhere but tight somewhere)
    """
    scored = {s: score(pool, f"fixed:{s}", kb, p) for s in srcs}
    auto = []
    if d_spec is None:
        d_spec = 3.0 * min(F[feas, 1].min() for F, feas in scored.values() if feas.any())
        auto.append("delay")
    if k_spec is None:
        floors = [F[feas & (F[:, 1] <= d_spec), 2].min() for F, feas in scored.values()
                  if (feas & (F[:, 1] <= d_spec)).any()]
        k_spec = 1.1 * max(floors)
        auto.append("kickback")
    meets = {s: feas & (F[:, 2] <= k_spec) & (F[:, 1] <= d_spec) for s, (F, feas) in scored.items()}
    picks: Dict[str, Optional[int]] = {}
    for s in srcs:
        idx = np.nonzero(meets[s])[0]
        picks[s] = int(idx[np.argmin(scored[s][0][idx, 0])]) if idx.size else None
    every = np.all(np.column_stack([meets[s] for s in srcs]), axis=1)
    idx = np.nonzero(every)[0]
    if idx.size:
        e_mean = np.mean(np.column_stack([scored[s][0][idx, 0] for s in srcs]), axis=1)
        picks["all"] = int(idx[np.argmin(e_mean)])
    else:
        picks["all"] = None
    return picks, k_spec, d_spec, auto, scored
