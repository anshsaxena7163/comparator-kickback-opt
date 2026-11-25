#!/usr/bin/env python3
"""
09_offset_mc.py - Monte Carlo input offset of chosen designs (SKY130 mismatch).

Why
---
Every run keeps the input pair above a minimum area (config.MIN_IN_AREA) as a
stand-in for offset, and the robust designs sit right at that floor. This
script measures the offset those designs actually have, so the paper can
report sigma(Vos) next to energy, delay and kickback.

How (details in kbopt/offset.py)
--------------------------------
The "tt_mm" library section gives every transistor its own random mismatch.
One deck holds --copies independent copies of a design; ideal inputs step
the differential input by --step every clock cycle from -vmax to +vmax, and
each copy's offset is where its decision flips. --decks decks with different
seeds give copies x decks samples per design.

Usage
-----
    python scripts/09_offset_mc.py                      # the reference designs
    python scripts/09_offset_mc.py --from-csv results/table_spec_designs.csv --n 7
    python scripts/09_offset_mc.py --widths w_in=3,l_in=0.41,w_tail=0.45,l_tail=0.8
Outputs: offset_mc.csv (one row per sample) and a summary table on screen.
"""
import argparse
import csv
import dataclasses
import math
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from kbopt.cli import add_common, make_tb, parse_widths  # noqa: E402
from kbopt.config import REFERENCE_DESIGNS, VAR_NAMES  # noqa: E402
from kbopt.offset import offset_deck, parse_offsets  # noqa: E402
from kbopt.sim import SimError, run_deck  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--widths", action="append", default=[], help="a sizing; may be given several times")
    ap.add_argument("--from-csv", default=None, help="CSV with one column per width")
    ap.add_argument("--n", type=int, default=4, help="how many rows to take from --from-csv")
    ap.add_argument("--copies", type=int, default=20, help="comparator copies (samples) per deck")
    ap.add_argument("--decks", type=int, default=10, help="decks (seeds) per design")
    ap.add_argument("--vmax", type=float, default=0.040, help="input ramp goes from -vmax to +vmax (V)")
    ap.add_argument("--step", type=float, default=0.001, help="input step per clock cycle (V)")
    ap.add_argument("--mm-corner", default="tt_mm", help="library section with mismatch switched on")
    a = ap.parse_args()
    if a.backend != "ngspice":
        sys.exit("this script needs the real simulator (--backend ngspice)")

    designs = []
    for t in a.widths:
        designs.append((t or "hand baseline", parse_widths(t)))
    if a.from_csv:
        seen = set()
        with open(a.from_csv, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    w = {v: float(r[v]) for v in VAR_NAMES}
                except (KeyError, ValueError):
                    continue
                key = tuple(w.values())
                if all(math.isfinite(x) for x in key) and key not in seen:
                    seen.add(key)
                    designs.append((r.get("") or r.get("source") or f"row {len(seen)}", w))
                if len(seen) >= a.n:
                    break
    if not designs:
        designs = list(REFERENCE_DESIGNS.items())

    tb = dataclasses.replace(make_tb(a), corner=a.mm_corner, tmax=max(make_tb(a).tmax, 5e-12))
    jobs = [(di, seed) for di in range(len(designs)) for seed in range(1, a.decks + 1)]
    n_samp = a.copies * a.decks
    print(f"{len(designs)} design(s) x {a.decks} deck(s) x {a.copies} copies = {n_samp} samples each; "
          f"ramp +/-{a.vmax * 1e3:g} mV in {a.step * 1e3:g} mV steps; library section {a.mm_corner}")

    def run(job):
        di, seed = job
        text, vids, _ = offset_deck(designs[di][1], tb, a.copies, a.vmax, a.step, seed=1000 * di + seed)
        try:
            wd, log = run_deck(text, tb)
            shutil.rmtree(wd, ignore_errors=True)
        except SimError as exc:
            return di, seed, [float("nan")] * a.copies, str(exc)[:200]
        return di, seed, parse_offsets(log, a.copies, vids, tb.vdd), ""

    os.makedirs(a.out, exist_ok=True)
    rows, errors = [], []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for k, (di, seed, offs, err) in enumerate(pool.map(run, jobs), 1):
            if err:
                errors.append(f"design {di} seed {seed}: {err}")
            rows += [(di, seed, c, o) for c, o in enumerate(offs)]
            print(f"\r  {k}/{len(jobs)} decks", end="", flush=True)
    print()
    with open(os.path.join(a.out, "offset_mc.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["design", "label", "seed", "copy", "offset_v"] + VAR_NAMES)
        for di, seed, c, o in rows:
            wr.writerow([di, designs[di][0], seed, c, o] + [designs[di][1][v] for v in VAR_NAMES])

    print(f"\n  {'design':<28} {'in-pair area':>12} {'samples':>8} {'out of range':>13} {'mean':>8} {'sigma':>8} "
          f"{'95% CI of sigma':>17}")
    for di, (label, w) in enumerate(designs):
        o = np.array([r[3] for r in rows if r[0] == di], float)
        ok = o[np.isfinite(o)]
        bad = len(o) - len(ok)
        if len(ok) < 3:
            print(f"  {str(label)[:28]:<28} {w['w_in'] * w['l_in']:9.2f} um2 {len(ok):8d} {bad:13d}   too few samples")
            continue
        s = ok.std(ddof=1)
        # chi-square interval for sigma, normal approximation for large n
        lo, hi = s / (1 + 1.96 / math.sqrt(2 * (len(ok) - 1))), s / (1 - 1.96 / math.sqrt(2 * (len(ok) - 1)))
        print(f"  {str(label)[:28]:<28} {w['w_in'] * w['l_in']:9.2f} um2 {len(ok):8d} {bad:13d} "
              f"{ok.mean() * 1e3:6.2f} mV {s * 1e3:5.2f} mV   {lo * 1e3:5.2f}-{hi * 1e3:5.2f} mV")
    if any(np.isnan([r[3] for r in rows])):
        print(f"\n  'out of range' = the decision did not flip exactly once within +/-{a.vmax * 1e3:g} mV; if this is "
              "more than a few, raise --vmax.")
    for e in errors[:5]:
        print("  simulation error:", e)
    print(f"\nsamples -> {os.path.join(a.out, 'offset_mc.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
