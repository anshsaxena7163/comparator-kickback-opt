"""
evaluate.py - from a sizing to numbers the optimiser can use.

Evaluator   widths -> metrics at EVERY source condition (one ngspice run),
            with a cache (never simulate the same sizing twice) and a CSV log
            (one row per design and source; this log is your raw data).
Problem     picks which of those metrics are the objectives and which are
            constraints, for a given experiment ("mode").

Because every evaluation already contains every source, re-scoring a design at
a different source impedance later costs nothing. The cross-evaluation
experiment in the paper is therefore pure post-processing.
"""
from __future__ import annotations

import csv
import hashlib
import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import BASELINE, DEFAULT_KB, METRIC_KEYS, MIN_IN_AREA, SOURCES, TB, VAR_NAMES, VARS, Source
from .metrics import measure
from .netlist import WAVE_COLS, build_deck, snap
from .sim import SimError, run_testbench
from .toy_model import toy_metrics

LOG_COLS = ["run", "backend", "cfg", "eval_id", "gen"] + VAR_NAMES + ["source", "ok"] + METRIC_KEYS + ["err"]
BIG = 1e30


@dataclass
class Result:
    widths: Dict[str, float]
    ok: bool
    per_source: Dict[str, Dict[str, float]] = field(default_factory=dict)
    err: str = ""


def cfg_hash(tb: TB, sources: Sequence[Source]) -> str:
    """Short fingerprint of the settings that change the numbers. Results are
    only reused from a log whose fingerprint matches."""
    d = {k: v for k, v in tb.__dict__.items() if k not in ("ngspice", "timeout_s", "pdk_lib")}
    text = repr(sorted(d.items())) + repr([s.__dict__ for s in sources])
    return hashlib.sha1(text.encode()).hexdigest()[:8]


class Evaluator:
    def __init__(self, tb: TB = TB(), sources: Sequence[Source] = tuple(SOURCES),
                 backend: str = "ngspice", log_path: Optional[str] = None,
                 workers: int = 1, run_name: str = "run"):
        if backend not in ("ngspice", "toy"):
            raise ValueError("backend must be 'ngspice' or 'toy'")
        self.tb, self.sources, self.backend = tb, list(sources), backend
        self.log_path, self.workers, self.run_name = log_path, max(1, workers), run_name
        self.cfg = cfg_hash(tb, self.sources)
        self.cache: Dict[Tuple[float, ...], Result] = {}
        self.n_sim = 0                  # simulations actually run (cache misses)
        self._eval_id = 0
        self._lock = threading.Lock()
        if log_path and os.path.exists(log_path):
            self._load_log(log_path)

    # ---- helpers ----------------------------------------------------------
    def snap_widths(self, widths: Dict[str, float]) -> Dict[str, float]:
        return {v: round(snap(float(widths[v]), self.tb.w_grid), 6) for v in VAR_NAMES}

    def key(self, widths: Dict[str, float]) -> Tuple[float, ...]:
        w = self.snap_widths(widths)
        return tuple(w[v] for v in VAR_NAMES)

    # ---- one evaluation -----------------------------------------------------
    def _simulate(self, w: Dict[str, float]) -> Result:
        if self.backend == "toy":
            return Result(w, True, {s.name: toy_metrics(w, s, self.tb) for s in self.sources})
        deck, files = build_deck(w, self.sources, self.tb)
        try:
            waves = run_testbench(deck, files, WAVE_COLS, self.tb)
            per = {s.name: measure(wv, self.tb) for s, wv in zip(self.sources, waves)}
            return Result(w, True, per)
        except (SimError, ValueError) as exc:
            return Result(w, False, {}, str(exc).replace("\n", " | ")[:500])

    def evaluate(self, widths: Dict[str, float], gen: int = -1) -> Result:
        w = self.snap_widths(widths)
        k = tuple(w[v] for v in VAR_NAMES)
        with self._lock:
            if k in self.cache:
                return self.cache[k]
        res = self._simulate(w)
        with self._lock:
            if k not in self.cache:
                self.cache[k] = res
                self.n_sim += 1
                self._log(res, gen)
            return self.cache[k]

    def evaluate_many(self, widths_list: Sequence[Dict[str, float]], gen: int = -1) -> List[Result]:
        if self.workers == 1 or len(widths_list) < 2:
            return [self.evaluate(w, gen) for w in widths_list]
        # Threads are enough: the heavy lifting happens in separate ngspice processes.
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(lambda w: self.evaluate(w, gen), widths_list))

    # ---- CSV log --------------------------------------------------------------
    def _log(self, res: Result, gen: int) -> None:
        if not self.log_path:
            return
        new = not os.path.exists(self.log_path)
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        with open(self.log_path, "a", newline="") as fh:
            wr = csv.writer(fh)
            if new:
                wr.writerow(LOG_COLS)
            head = [self.run_name, self.backend, self.cfg, self._eval_id, gen] + [res.widths[v] for v in VAR_NAMES]
            for s in self.sources:
                m = res.per_source.get(s.name, {})
                wr.writerow(head + [s.name, int(res.ok)] + [repr(float(m.get(k, float("nan")))) for k in METRIC_KEYS]
                            + [res.err])
        self._eval_id += 1

    def _load_log(self, path: str) -> None:
        """Resume: pull earlier results with identical settings into the cache."""
        rows: Dict[Tuple[float, ...], Dict] = {}
        names = {s.name for s in self.sources}
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                self._eval_id = max(self._eval_id, int(r["eval_id"]) + 1)
                if r["cfg"] != self.cfg or r["backend"] != self.backend or r["source"] not in names:
                    continue
                k = tuple(float(r[v]) for v in VAR_NAMES)
                e = rows.setdefault(k, {"ok": r["ok"] == "1", "err": r["err"], "per": {}})
                e["per"][r["source"]] = {m: float(r[m]) for m in METRIC_KEYS}
        for k, e in rows.items():
            if not e["ok"] or set(e["per"]) == names:
                self.cache[k] = Result(dict(zip(VAR_NAMES, k)), e["ok"], e["per"] if e["ok"] else {}, e["err"])


# ---------------------------------------------------------------------------
# Objectives and constraints
# ---------------------------------------------------------------------------
class Problem:
    """What the optimiser minimises.

    mode
      "fixed:R1k"        energy, delay, kickback - all taken with source R1k
      "ed:R1k"           energy and delay only (kickback ignored): the
                         "conventional" two-objective baseline
      "robust"           energy (mean over sources), delay (worst source),
                         kickback = worst source of [kickback / kickback of the
                         hand-sized BASELINE at that same source]
      "robust:R100,R1k"  the same, restricted to the listed sources

    Why the robust kickback is normalised: raw kickback grows with source
    impedance, so a plain worst case is always the highest-impedance source and
    "robust" would silently turn into "fixed at the largest Rs". Dividing by
    the baseline's kickback at each source puts all sources on the same scale:
    the objective reads "worst-case kickback relative to the hand design".

    kb   which kickback number is the objective (see metrics.py). Default
         kb_dm_dec: differential disturbance between clock edge and decision.
    Sources of kind "ideal" never enter an objective (their kickback is 0).

    Constraints (all must hold at every source the mode uses):
      * the decision is made, with the right sign, within tb.max_delay
      * both outputs are back near VDD after reset
      * input-pair gate area w_in * l_in >= MIN_IN_AREA (the offset floor)
    A design that breaks them is never preferred to one that does not.
    """

    def __init__(self, ev: Evaluator, mode: str = "robust", kb: str = DEFAULT_KB):
        self.ev, self.mode, self.kb = ev, mode, kb
        if kb not in METRIC_KEYS:
            raise ValueError(f"unknown kickback metric {kb!r}")
        kind, _, arg = mode.partition(":")
        names = [s.name for s in ev.sources if s.kind != "ideal"]
        if kind in ("fixed", "ed"):
            if arg not in names:
                raise ValueError(f"mode {mode!r}: source must be one of {names}")
            self.src = [arg]
        elif kind == "robust":
            self.src = [a.strip() for a in arg.split(",")] if arg else names
            bad = [a for a in self.src if a not in names]
            if bad:
                raise ValueError(f"mode {mode!r}: unknown sources {bad}")
        else:
            raise ValueError(f"unknown mode {mode!r}")
        self.kind = kind
        self.obj_names = ["energy", "delay"] if kind == "ed" else ["energy", "delay", "kickback"]
        self.n_obj, self.n_var = len(self.obj_names), len(VARS)
        self.lo = np.array([v.lo for v in VARS])
        self.hi = np.array([v.hi for v in VARS])
        self.ref: Dict[str, float] = {}
        if kind == "robust":
            base = ev.evaluate(BASELINE, gen=-1)
            if not base.ok:
                raise RuntimeError(f"the BASELINE sizing failed to simulate: {base.err}")
            self.ref = {s: base.per_source[s][kb] for s in self.src}
            if not all(math.isfinite(v) and v > 0 for v in self.ref.values()):
                raise RuntimeError(f"baseline kickback is not usable as a reference: {self.ref}")

    # widths are searched on a log scale: going from 0.5 to 1 um matters as
    # much as going from 10 to 20 um
    def decode(self, x01: np.ndarray) -> Dict[str, float]:
        x = np.clip(np.asarray(x01, float), 0.0, 1.0)
        w = self.lo * (self.hi / self.lo) ** x
        return {v: float(wi) for v, wi in zip(VAR_NAMES, w)}

    def encode(self, widths: Dict[str, float]) -> np.ndarray:
        w = np.array([widths[v] for v in VAR_NAMES])
        return np.clip(np.log(w / self.lo) / np.log(self.hi / self.lo), 0.0, 1.0)

    def violation(self, res: Result) -> float:
        if not res.ok:
            return 1e3
        tb, cv = self.ev.tb, 0.0
        area = res.widths["w_in"] * res.widths["l_in"]
        cv += max(0.0, MIN_IN_AREA / area - 1.0)
        for s in self.src:
            m = res.per_source[s]
            cv += 1.0 if not math.isfinite(m["delay"]) else max(0.0, m["delay"] / tb.max_delay - 1.0)
            cv += max(0.0, tb.vod_ok_frac - m["vod_end"] / tb.vdd)
            cv += max(0.0, tb.vrst_ok_frac - m["vrst_min"] / tb.vdd)
        return cv

    def objectives(self, res: Result) -> List[float]:
        if not res.ok:
            return [BIG] * self.n_obj
        ms = [res.per_source[s] for s in self.src]
        if self.kind == "robust":
            f = [float(np.mean([m["energy"] for m in ms])), max(m["delay"] for m in ms),
                 max(m[self.kb] / self.ref[s] for s, m in zip(self.src, ms))]
        else:
            m = ms[0]
            f = [m["energy"], m["delay"]] + ([m[self.kb]] if self.kind == "fixed" else [])
        return [v if math.isfinite(v) else BIG for v in f]

    def __call__(self, X: np.ndarray, gen: int = -1) -> Tuple[np.ndarray, np.ndarray]:
        """X: (n, n_var) array in [0, 1]. Returns objectives F (n, n_obj) and
        constraint violation CV (n,), zero meaning feasible."""
        results = self.ev.evaluate_many([self.decode(x) for x in X], gen)
        F = np.array([self.objectives(r) for r in results], float)
        CV = np.array([self.violation(r) for r in results], float)
        return F, CV
