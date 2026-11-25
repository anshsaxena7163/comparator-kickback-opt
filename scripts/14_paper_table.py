#!/usr/bin/env python3
"""
14_paper_table.py - re-simulate Table I of the paper and check it.

    python scripts/14_paper_table.py                 (tt, 27 degC, +10 mV; about a minute)

Simulates the eight StrongARM rows of Table I (the JKU row comes from script 11)
with the six optimisation sources plus the two 10:1 sources, and prints each
number next to the value printed in the paper:
    E, t_d        energy and delay with the balanced 1 kOhm source
    kick @5:1     peak differential kickback (kb_dm_pk) with the 5k/1k source
    decisions     bal. (1 kOhm and SAR 1:1), 2:1, 5:1, SAR 5:1, 10:1
                  ok = correct within the delay limit; WRONG = output ends with
                  the wrong sign; slow = right sign but not complete in time
Numbers agree if within 2 % (energy, delay) or 3 % (kickback); decisions must
match exactly. Ends with "TABLE I REPRODUCED" or a list of the mismatches.

Writes results/table1/paper_table.csv.
"""
import _path  # noqa: F401
import argparse
import csv
import math
import os
import sys

from kbopt.cli import add_common, make_tb
from kbopt.config import BASELINE, SOURCES, SOURCES_BEYOND, VAR_NAMES, YUAN_FIX, YUAN_SCALED
from kbopt.evaluate import Evaluator


def W(w_in, l_in, w_tail, l_tail, w_ln, w_lp, w_rso, w_rsi):
    return dict(w_in=w_in, l_in=l_in, w_tail=w_tail, l_tail=l_tail, w_ln=w_ln, w_lp=w_lp, w_rso=w_rso, w_rsi=w_rsi)


# name, sizing, values printed in Table I: E (fJ), t_d (ps), kick @5:1 (mV),
# decisions (bal., 2:1, 5:1, SAR 5:1, 10:1); None = not given in the paper
TABLE = [
    ("Hand design",        BASELINE,                                     264, 179, 295, ["ok", "WRONG", "WRONG", "WRONG", "WRONG"]),
    ("Yuan, literal",      YUAN_FIX,                                     689, 581, 457, ["ok", "WRONG", "WRONG", "WRONG", "WRONG"]),
    ("Yuan, scaled",       YUAN_SCALED,                                  170, 4155, 150, ["slow", "slow", "slow", "slow", "slow"]),
    ("E-D only, fastest",  W(13.61, 0.15, 18.61, 0.15, 2.5, 0.86, 0.62, 0.6), 292, 148, 197, ["ok", "WRONG", "WRONG", "WRONG", "WRONG"]),
    ("E-D only, lowest E", W(5.96, 0.21, 0.76, 0.15, 0.57, 0.53, 0.45, 0.43), 110, 393, 131, ["ok", "WRONG", "WRONG", "WRONG", "WRONG"]),
    ("Robust A",           W(2.45, 0.50, 0.43, 0.65, 0.52, 0.76, 0.45, 0.44), 104, 1372, 140, ["ok", "ok", "ok", "ok", "WRONG"]),
    ("Robust B",           W(2.96, 0.41, 0.45, 0.77, 0.62, 0.83, 0.50, 1.04), 117, 1459, 187, ["ok", "ok", "ok", "ok", "WRONG"]),
    ("Robust C",           W(2.04, 0.59, 0.43, 0.91, 0.77, 1.02, 0.54, 0.47), 111, 1825, 144, ["ok", "ok", "ok", "ok", "WRONG"]),
]
COLS = ["bal.", "2:1", "5:1", "SAR 5:1", "10:1"]


def status(m, tb):
    """The paper's rule: correct = right sign, >= 90 % of VDD, crossed VDD/2 within
    the delay limit, and reset. WRONG = output ends with the wrong sign (the kick
    flipped the decision). Anything else with the right sign is a timing failure."""
    if not math.isfinite(m["vod_end"]) or m["vod_end"] < 0:
        return "WRONG"
    if m["vrst_min"] < tb.vrst_ok_frac * tb.vdd:
        return "no reset"
    if m["vod_end"] >= tb.vod_ok_frac * tb.vdd and math.isfinite(m["delay"]) and m["delay"] <= tb.max_delay:
        return "ok"
    return "slow"


def worst(states):
    """Combine several sources into one table cell: WRONG beats slow beats ok."""
    for s in ("WRONG", "no reset", "slow"):
        if s in states:
            return s
    return "ok"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    a = ap.parse_args()
    tb = make_tb(a)
    sources = list(SOURCES) + list(SOURCES_BEYOND)
    ev = Evaluator(tb, sources, backend=a.backend, workers=a.workers)
    results = ev.evaluate_many([d[1] for d in TABLE])

    out_dir = os.path.join(a.out, "table1")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "paper_table.csv")
    problems = []
    print(f"Table I check: corner {tb.corner}, {tb.temp_c:g} degC, vid {tb.vid * 1e3:+g} mV, "
          f"delay limit {tb.max_delay * 1e9:g} ns\n")
    print(f"{'design':<20}{'E fJ (paper)':>15}{'t_d ps (paper)':>17}{'kick mV (paper)':>17}   decisions bal/2:1/5:1/SAR5:1/10:1")
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["name"] + VAR_NAMES + ["E_fJ", "d_ps", "kb_5k_mV"] + COLS)
        for (name, w, e0, d0, k0, st0), res in zip(TABLE, results):
            if not res.ok:
                problems.append(f"{name}: simulation failed ({res.err[:120]})")
                print(f"{name:<20} SIMULATION FAILED")
                continue
            p = res.per_source
            e, d, k = p["R1k"]["energy"] * 1e15, p["R1k"]["delay"] * 1e12, p["Rp5k_n1k"]["kb_dm_pk"] * 1e3
            st = [worst([status(p["R1k"], tb), status(p["SAR_eq"], tb)]),
                  status(p["Rp2k_n1k"], tb), status(p["Rp5k_n1k"], tb), status(p["SAR_p5k"], tb),
                  worst([status(p["Rp10k_n1k"], tb), status(p["SAR_p10k"], tb)])]
            wr.writerow([name] + [w[v] for v in VAR_NAMES] + [f"{e:.2f}", f"{d:.1f}", f"{k:.1f}"] + st)
            print(f"{name:<20}{e:>8.0f} ({e0:>4}){d:>10.0f} ({d0:>4}){k:>10.0f} ({k0:>4})   {'/'.join(st)}")
            for lab, x, x0, tol in (("E", e, e0, 0.02), ("t_d", d, d0, 0.02), ("kick", k, k0, 0.03)):
                if not (math.isfinite(x) and abs(x - x0) <= tol * x0 + 0.5):
                    problems.append(f"{name}: {lab} {x:.1f} vs paper {x0} (more than {tol:.0%} apart)")
            for col, s, s0 in zip(COLS, st, st0):
                if s0 is not None and s != s0:
                    problems.append(f"{name}: {col} is '{s}', paper says '{s0}'")

    print(f"\nrows -> {path}\n")
    if problems:
        print("DIFFERENCES FROM THE PAPER:")
        for pr in problems:
            print("  - " + pr)
        return 1
    print("TABLE I REPRODUCED: every number within tolerance, every decision as printed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
