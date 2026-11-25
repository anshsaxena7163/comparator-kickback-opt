#!/usr/bin/env python3
"""
07_current_signature.py - can one simulation predict kickback for ANY source?

    python scripts/07_current_signature.py
    python scripts/07_current_signature.py --widths l_tail=2

Needs ngspice (not the toy backend). One run simulates the same sizing driven
by (a) ideal sources, which records the kickback currents, and (b) every
source in config.SOURCES, which records the real disturbances. Then:

  1. fit the input capacitance C_in once, on the balanced 1 kOhm source
  2. predict the disturbance on every other source from the ideal-source
     currents alone (kbopt/current.py)
  3. compare predicted and simulated peak differential disturbance

If the prediction is within ~10-20 % everywhere, sweeping source imbalance
(Yuan's 1-5 kOhm, SAR switch resistances that change with the code) no longer
needs new simulations, and you have a source-independent way to describe a
comparator's kickback. That would be a methods contribution worth a section.
If it fails at large imbalance, the comparator is reacting to its own
disturbance (non-linear), which is a finding too. Report either honestly.

Writes current_signature.csv and current_signature.png in --out.
"""
import _path  # noqa: F401
import argparse
import csv
import math
import os
import sys

import numpy as np

from kbopt import plots
from kbopt.cli import add_common, eng, make_tb, parse_widths, pick_sources
from kbopt.config import IDEAL
from kbopt.current import disturbance_cap, disturbance_res, disturbance_sar, fit_cin
from kbopt.metrics import measure
from kbopt.netlist import WAVE_COLS, build_deck
from kbopt.sim import SimError, run_testbench


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--widths", default="", help="sizing (default BASELINE), e.g. l_tail=2")
    ap.add_argument("--fit-on", default="R1k", help="source used to fit C_in")
    a = ap.parse_args()
    if a.backend == "toy":
        raise SystemExit("this script needs waveforms: run it with ngspice (it has no toy mode)")
    tb, w = make_tb(a), parse_widths(a.widths)
    sources = [s for s in pick_sources(a) if s.kind != "ideal"]
    fit_src = next((s for s in sources if s.name == a.fit_on), None)
    if fit_src is None or fit_src.kind != "res":
        raise SystemExit(f"--fit-on must name a resistive source among {[s.name for s in sources]}")
    os.makedirs(a.out, exist_ok=True)

    deck, files = build_deck(w, [IDEAL] + sources, tb)
    try:
        waves = run_testbench(deck, files, WAVE_COLS, tb)
    except SimError as exc:
        print(f"simulation failed:\n{exc}")
        return 1
    ideal, real = waves[0], dict(zip([s.name for s in sources], waves[1:]))
    t = ideal["time"]
    ip, i_n = ideal["isp"], ideal["isn"]
    t0, t1 = tb.t_meas - tb.guard, tb.t_fall          # clock edge to end of evaluation
    print(f"ideal source: peak kickback current {eng(np.max(np.abs(ip)), 'A')} (+ input), "
          f"{eng(np.max(np.abs(i_n)), 'A')} (- input)")

    # 1. fit C_in on the balanced source: the + input's own disturbance, rebuilt from v_cm and v_id
    wf = real[fit_src.name]
    e_p_sim = (wf["vcm"] - tb.vcm) + 0.5 * (wf["vid"] - tb.vid)
    c_in, ferr = fit_cin(t, ip, fit_src.rs, wf["time"], e_p_sim, (t0, t1))
    print(f"fitted input capacitance C_in = {eng(c_in, 'F')} on {fit_src.name} (rms error {ferr * 100:.1f} % of peak)")

    # 2-3. predict every source
    rows, show = [], None
    for s in sources:
        if s.kind == "res":
            tt, ep = disturbance_res(t, ip, s.rs, c_in)
            _, en = disturbance_res(t, i_n, s.r_neg, c_in)
        elif s.kind == "sar":
            tt, ep = disturbance_sar(t, ip, s.c, s.rs, c_in)
            _, en = disturbance_sar(t, i_n, s.c, s.r_neg, c_in)
        else:
            tt = t
            ep = disturbance_cap(t, ip, s.c, c_in, tb.t_hold)
            en = disturbance_cap(t, i_n, s.c, c_in, tb.t_hold)
        pred = ep - en
        sim = real[s.name]["vid"] - tb.vid
        m_p = (tt >= t0) & (tt <= t1)
        m_s = (real[s.name]["time"] >= t0) & (real[s.name]["time"] <= t1)
        pk_pred = float(np.max(np.abs(pred[m_p])))
        pk_sim = float(np.max(np.abs(sim[m_s])))
        ratio = pk_pred / pk_sim if pk_sim > 0 else float("nan")
        mm = measure(real[s.name], tb)
        rows.append([s.name, pk_sim, pk_pred, ratio, mm["kb_clk"], mm["kb_out"]])
        if s.kind != "cap" and (show is None or s.rs / s.r_neg > show[0].rs / show[0].r_neg):
            show = (s, tt[m_p], pred[m_p], real[s.name]["time"][m_s], sim[m_s])

    print(f"\n{'source':<11} {'simulated pk':>13} {'predicted pk':>13} {'pred/sim':>9}")
    for r in rows:
        flag = "" if 0.8 <= r[3] <= 1.25 else "   <- off by more than 20-25 %"
        print(f"{r[0]:<11} {eng(r[1], 'V'):>13} {eng(r[2], 'V'):>13} {r[3]:9.2f}{flag}")
    with open(os.path.join(a.out, "current_signature.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["source", "sim_peak_V", "pred_peak_V", "ratio", "kb_clk_V", "kb_out_V", "c_in_F"])
        for r in rows:
            wr.writerow(r + [c_in])

    import matplotlib.pyplot as plt
    plots.setup()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    m = (t >= t0) & (t <= t1)
    ax[0].plot((t[m] - tb.t_meas) * 1e9, ip[m] * 1e6, color=plots.IDENT[0], label="+ input")
    ax[0].plot((t[m] - tb.t_meas) * 1e9, i_n[m] * 1e6, color=plots.IDENT[1], label="− input")
    ax[0].set_xlabel("time after clock edge (ns)"), ax[0].set_ylabel("kickback current (µA)")
    ax[0].set_title("(a) currents with ideal sources", loc="left"), ax[0].legend()
    if show:
        s, tp, pp, ts, ss = show
        ax[1].plot((ts - tb.t_meas) * 1e9, ss * 1e3, color=plots.INK2, label="simulated")
        ax[1].plot((tp - tb.t_meas) * 1e9, pp * 1e3, "--", color=plots.IDENT[0], label="predicted from currents")
        ax[1].set_title(f"(b) {plots.source_label(s)}", loc="left", fontsize=8.5)
        ax[1].set_xlabel("time after clock edge (ns)"), ax[1].set_ylabel("differential disturbance (mV)")
        ax[1].legend()
    print("\nfigure ->", plots.finish(fig, os.path.join(a.out, "current_signature.png")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
