#!/usr/bin/env python3
"""
08_switch_resistance.py - how unequal are real SAR DAC switches in SKY130?

Why this exists
---------------
The optimisation assumes the comparator's two inputs can see source
resistances of 2-5 kOhm against 1 kOhm. Yuan (MWSCAS 2024; IEEE OJCAS 2025)
showed where such imbalance comes from in a SAR ADC: in the LSB conversion
of a top-plate-sampled capacitor DAC, every bottom plate on one side is held
at the reference VR through one switch type, while the other side's bottom
plates sit at ground through another. The two halves therefore present
different switch resistances to the comparator. He also wrote that this
asymmetry "manifests only when the supply voltage is low". This script
checks that claim in SKY130, at our supply and at a reduced one, so the
paper can say which imbalances real switches produce.

What it does
------------
For each supply, it measures the small-signal channel resistance of a
1 um / 0.15 um switch (Yuan used 1 um / 0.13 um) passing a DC voltage V,
for V from 0 to VDD:
    NMOS   gate at VDD, body at 0     (passes low voltages well)
    PMOS   gate at 0,   body at VDD   (passes high voltages well)
    TG     NMOS and PMOS in parallel  (a transmission gate, for reference)
    TGr    a conventionally ratioed transmission gate: the PMOS is
           --pmos-ratio times wider than the NMOS (default 3), the usual
           way designers balance the two halves
R is found from the current with 5 mV across the switch.

Then it forms the ratio the comparator actually sees in Yuan's worst case
(one side's switches pass VR, the other side's pass ground), for his two
switch styles:
    SW1 = PMOS to VR, NMOS to ground    ratio = R_PMOS(VR) / R_NMOS(0)
    SW2 = NMOS to VR, NMOS to ground    ratio = R_NMOS(VR) / R_NMOS(0)
Equal switch widths are assumed on both paths, as in Yuan's Fig. 5.

Outputs (in --out): switch_resistance.csv, switch_resistance.png, and a
table on screen.

Usage
-----
    python scripts/08_switch_resistance.py                 # 1.8, 1.2 and 1.0 V
    python scripts/08_switch_resistance.py --vdds 1.8,1.2,1.0,0.9
"""
import argparse
import csv
import os
import re
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kbopt import plots  # noqa: E402
from kbopt.cli import add_common, make_tb  # noqa: E402
from kbopt.netlist import header_lines, mos  # noqa: E402
from kbopt.sim import SimError, run_deck  # noqa: E402

DV = 0.005          # volts across the switch for the small-signal measurement
W_SW, L_SW = 1.0, 0.15


def deck(vdd, volts, tb, ratio=3.0):
    """One deck: one copy of each switch per passed voltage, all at once."""
    lines = [f"* switch resistance, VDD={vdd}"] + header_lines(tb)
    lines += [f"Vdd vdd 0 DC {vdd}"]
    names = []
    for k, v in enumerate(volts):
        a, b = f"a{k}", f"b{k}"
        lines += [f"Vs{k} {a} 0 DC {v:.6g}"]
        # NMOS alone
        lines += [f"Vdn{k} dn{k} 0 DC {v + DV:.6g}",
                  mos(f"N{k}", f"dn{k}", "vdd", a, "0", "n", W_SW, tb, L_SW)]
        # PMOS alone (its own source node, so currents stay separate)
        lines += [f"Vsp{k} sp{k} 0 DC {v:.6g}", f"Vdp{k} dp{k} 0 DC {v + DV:.6g}",
                  mos(f"P{k}", f"dp{k}", "0", f"sp{k}", "vdd", "p", W_SW, tb, L_SW)]
        lines += [f"Vsq{k} sq{k} 0 DC {v:.6g}", f"Vdq{k} dq{k} 0 DC {v + DV:.6g}",
                  mos(f"Q{k}", f"dq{k}", "0", f"sq{k}", "vdd", "p", W_SW * ratio, tb, L_SW)]
        names += [f"vdn{k}#branch", f"vdp{k}#branch", f"vdq{k}#branch"]
    lines += [".control", "set noaskquit", "op"]
    lines += [f"print {n}" for n in names]
    lines += ["quit", ".endc", ".end", ""]
    return "\n".join(lines), names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--vdds", default="1.8,1.2,1.0", help="supplies to test, comma-separated, in volts")
    ap.add_argument("--points", type=int, default=37, help="passed voltages per supply")
    ap.add_argument("--pmos-ratio", type=float, default=3.0, help="PMOS/NMOS width ratio of the ratioed transmission gate")
    a = ap.parse_args()
    if a.backend != "ngspice":
        sys.exit("this script needs the real simulator (--backend ngspice)")
    tb = make_tb(a)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for vdd in [float(x) for x in a.vdds.split(",")]:
        volts = np.linspace(0.0, vdd - DV, a.points)
        text, names = deck(vdd, volts, tb, a.pmos_ratio)
        try:
            wd, log = run_deck(text, tb)
            shutil.rmtree(wd, ignore_errors=True)
        except SimError as exc:
            sys.exit(f"simulation failed at VDD={vdd}: {exc}")
        cur = {}
        for n in names:
            m = re.search(re.escape(n) + r"\s*=\s*([-+0-9.eE]+)", log)
            cur[n] = abs(float(m.group(1))) if m else float("nan")
        for k, v in enumerate(volts):
            i_n, i_p = cur[f"vdn{k}#branch"], cur[f"vdp{k}#branch"]
            r_n = DV / i_n if i_n > 0 else float("inf")
            r_p = DV / i_p if i_p > 0 else float("inf")
            r_tg = DV / (i_n + i_p) if (i_n + i_p) > 0 else float("inf")
            i_q = cur[f"vdq{k}#branch"]
            r_tgr = DV / (i_n + i_q) if (i_n + i_q) > 0 else float("inf")
            rows.append([vdd, v, r_n, r_p, r_tg, r_tgr])

    with open(os.path.join(a.out, "switch_resistance.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["vdd", "v_passed", "r_nmos", "r_pmos", "r_tg", "r_tg_ratioed"])
        wr.writerows(rows)

    R = np.array(rows)
    print(f"Switch {W_SW:g} um / {L_SW:g} um. Ratio = resistance the comparator sees on the VR side\n"
          f"over the ground side, in Yuan's LSB worst case (higher = more imbalance).")
    for vdd in sorted(set(R[:, 0]), reverse=True):
        S = R[R[:, 0] == vdd]
        rn0 = S[0, 2]
        print(f"\nVDD = {vdd:g} V   (NMOS to ground: {rn0 / 1e3:.2f} kOhm)")
        print(f"  {'VR':>6}  {'R_NMOS(VR)':>11} {'R_PMOS(VR)':>11} {'R_TG(VR)':>9}   {'SW1 ratio':>9} {'SW2 ratio':>9}"
              f" {'TG ratio':>9} {'TGr ratio':>9}")
        for frac in (0.25, 0.4, 0.5, 0.6, 0.7, 0.8):
            i = int(np.argmin(np.abs(S[:, 1] - frac * vdd)))
            v, rn, rp, rtg, rtgr = S[i, 1:6]
            print(f"  {v:6.2f}  {rn / 1e3:9.2f} k {rp / 1e3:9.2f} k {rtg / 1e3:7.2f} k   "
                  f"{rp / rn0:9.2f} {rn / rn0:9.2f} {rtg / rn0:9.2f} {rtgr / rn0:9.2f}")
        print(f"  worst ratio over VR: TG {S[:, 4].max() / rn0:.1f}:1, ratioed TG "
              f"(PMOS {a.pmos_ratio:g}x) {S[:, 5].max() / rn0:.1f}:1")

    vdds = sorted(set(R[:, 0]), reverse=True)
    fig, axes = plt.subplots(1, len(vdds), figsize=(2.6 * len(vdds) + 0.6, 3.0), constrained_layout=True,
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, vdd in zip(axes, vdds):
        S = R[R[:, 0] == vdd]
        rn0 = S[0, 2]
        ax.plot(S[:, 1], S[:, 3] / rn0, color=plots.IDENT[0], lw=2, label="SW1: PMOS to VR")
        ax.plot(S[:, 1], S[:, 2] / rn0, color=plots.IDENT[1], lw=2, label="SW2: NMOS to VR")
        ax.plot(S[:, 1], S[:, 4] / rn0, color=plots.INK2, lw=1, ls="--", label="transmission gate")
        for r in (2, 5):
            ax.axhline(r, color=plots.INK2, lw=0.6, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(0.3, 100)
        ax.set_xlabel("reference voltage VR (V)")
        ax.set_title(f"VDD = {vdd:g} V", loc="left", fontsize=8.5)
    axes[0].set_ylabel("R(VR side) / R(ground side)")
    for ax in axes:
        plots.plain_log(ax, x=False, yticks=(0.5, 1, 2, 5, 10, 20, 50, 100))
    axes[0].legend(loc="upper left", fontsize=7, frameon=False)
    print("\nfigure ->", plots.finish(fig, os.path.join(a.out, "switch_resistance.png"), a.backend))
    print("Dotted lines mark the 2:1 and 5:1 imbalances the optimiser is asked to handle.")


if __name__ == "__main__":
    main()
