#!/usr/bin/env python3
"""
02_baseline.py - simulate ONE sizing and look at it.

    python scripts/02_baseline.py                          # the BASELINE from config.py
    python scripts/02_baseline.py --widths w_in=16,w_tail=4

Writes
    results/baseline_metrics.csv     the numbers, one row per source
    results/baseline_waveforms.png   what the circuit actually does

Do not skip the picture. Numbers from a testbench you have not looked at are
how wrong papers get written. Check, in the figure:
  (a) both outputs sit at VDD during reset, exactly one falls after the clock
      rises, and both are back at VDD before the next clock edge
  (b) nodes P and Q fall first, then the outputs split
  (c) the input disturbance starts at the clock edge - not before it
"""
import _path  # noqa: F401
import argparse
import csv
import os
import sys

import numpy as np

from kbopt.cli import add_common, eng, make_tb, parse_widths, pick_sources
from kbopt.config import METRIC_KEYS
from kbopt.evaluate import Evaluator
from kbopt.metrics import measure
from kbopt.netlist import WAVE_COLS, build_deck
from kbopt.sim import SimError, run_testbench


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--widths", default="", help="e.g. w_in=12,w_tail=6 (others from BASELINE)")
    ap.add_argument("--name", default="baseline", help="prefix of the output files")
    ap.add_argument("--keep", action="store_true", help="keep the ngspice working directory (deck + log)")
    ap.add_argument("--check-timestep", action="store_true",
                    help="also simulate with a finer and a coarser time step and show how much the numbers move")
    a = ap.parse_args()
    tb, sources, w = make_tb(a), pick_sources(a), parse_widths(a.widths)
    os.makedirs(a.out, exist_ok=True)

    waves = None
    if a.backend == "toy":
        res = Evaluator(tb, sources, backend="toy").evaluate(w)
        per = res.per_source
        print("toy backend: numbers only, there are no waveforms to plot")
    else:
        deck, files = build_deck(w, sources, tb)
        deck_path = os.path.join(a.out, f"{a.name}_deck.spice")
        with open(deck_path, "w") as fh:
            fh.write(deck)
        print(f"deck written to {deck_path} (open it: it is the exact circuit being simulated)")
        try:
            waves = run_testbench(deck, files, WAVE_COLS, tb, keep=a.keep)
        except SimError as exc:
            print(f"simulation failed:\n{exc}")
            return 1
        per = {s.name: measure(wv, tb) for s, wv in zip(sources, waves)}

    path = os.path.join(a.out, f"{a.name}_metrics.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["source"] + METRIC_KEYS)
        for s in sources:
            wr.writerow([s.name] + [repr(float(per[s.name][k])) for k in METRIC_KEYS])
    print(f"\n{'source':<8} {'energy':>9} {'(supply':>9} {'+clock)':>9} {'delay':>9} {'DM peak':>9} {'DM in dec.':>10} "
          f"{'CM peak':>9} {'residue':>9}")
    for s in sources:
        m = per[s.name]
        print(f"{s.name:<8} {eng(m['energy'], 'J'):>9} {eng(m['e_vdd'], 'J'):>9} {eng(m['e_clk'], 'J'):>9} "
              f"{eng(m['delay'], 's'):>9} {eng(m['kb_dm_pk'], 'V'):>9} {eng(m['kb_dm_dec'], 'V'):>10} "
              f"{eng(m['kb_cm_pk'], 'V'):>9} {eng(m['kb_res'], 'V'):>9}")
    print(f"\nmetrics -> {path}")

    if a.check_timestep and a.backend == "ngspice":
        # Numerical accuracy: if halving the time step moves a metric by more than
        # a percent or two, the step is too coarse for that metric. Kickback is the
        # sensitive one. Report the step you used, and this check, in the paper.
        import dataclasses
        print(f"\ntime-step check (maximum step now {eng(tb.tmax, 's')}): change relative to the finest step")
        variants = {f: Evaluator(dataclasses.replace(tb, tmax=tb.tmax * f), sources).evaluate(w) for f in (0.5, 1.0, 2.5)}
        fine = variants[0.5]
        if not all(v.ok for v in variants.values()):
            print("  one of the runs failed: " + " | ".join(v.err for v in variants.values() if not v.ok))
        else:
            print(f"  {'source':<8} {'step':>8} {'energy':>8} {'delay':>8} {'DM peak':>8} {'CM peak':>8}")
            for s in sources:
                for f in (1.0, 2.5):
                    d = [variants[f].per_source[s.name][k] / fine.per_source[s.name][k] - 1
                         for k in ("energy", "delay", "kb_dm_pk", "kb_cm_pk")]
                    print(f"  {s.name:<8} {eng(tb.tmax * f, 's'):>8} " + " ".join(f"{x * 100:+7.2f}%" for x in d))
            print("  If the present step is within about 1 % everywhere you can try a larger TB.tmax in\n"
                  "  config.py to save time; if it is not, make it smaller.")

    if waves is not None:
        from kbopt import plots
        import matplotlib.pyplot as plt
        plots.setup()
        st = plots.source_styles(sources)
        t0, t1 = tb.t_meas - 0.05 * tb.period, tb.t_meas + tb.period
        fig, ax = plt.subplots(3, 1, figsize=(7.0, 7.4), sharex=True, constrained_layout=True)
        wv = waves[0]
        m = (wv["time"] >= t0) & (wv["time"] <= t1)
        tn = (wv["time"][m] - tb.t_meas) * 1e9
        ax[0].plot(tn, wv["clk"][m], color=plots.MUTED, lw=1.0, label="clock")
        ax[0].plot(tn, wv["outp"][m], color=plots.IDENT[0], label="outp")
        ax[0].plot(tn, wv["outn"][m], color=plots.IDENT[1], label="outn")
        ax[0].set_ylabel("V")
        ax[0].set_title(f"(a) clock and outputs  (source {sources[0].name})", loc="left")
        ax[0].legend(ncol=3, loc="center right")
        ax[1].plot(tn, wv["p"][m], color=plots.IDENT[0], label="P")
        ax[1].plot(tn, wv["q"][m], color=plots.IDENT[1], label="Q")
        ax[1].plot(tn, wv["tail"][m], color=plots.IDENT[2], label="tail")
        ax[1].set_ylabel("V")
        ax[1].set_title("(b) internal nodes", loc="left")
        ax[1].legend(ncol=3, loc="center right")
        floor = 1e-7
        for s, wvs in zip(sources, waves):
            mm = (wvs["time"] >= t0) & (wvs["time"] <= t1)
            k = dict(st[s.name]); k.pop("marker")
            ax[2].plot((wvs["time"][mm] - tb.t_meas) * 1e9, np.maximum(np.abs(wvs["vid"][mm] - tb.vid), floor), **k)
        ax[2].set_yscale("log")
        ax[2].set_ylabel("|input error|  (V)")
        ax[2].set_xlabel("time after the measured clock edge (ns)")
        ax[2].set_title("(c) differential disturbance at the comparator input, |(inp - inn) - Vid|", loc="left")
        ax[2].legend(ncol=2, loc="upper right")
        fig_path = plots.finish(fig, os.path.join(a.out, f"{a.name}_waveforms.png"))
        print(f"figure  -> {fig_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
