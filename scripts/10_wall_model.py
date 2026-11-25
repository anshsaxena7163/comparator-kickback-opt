#!/usr/bin/env python3
"""
10_wall_model.py - an analytical model of the "delay wall", tested by simulation.

The model
---------
1. Charge.  When the clock edge pulls the tail node down, the input pair's
   gate capacitance injects a charge Q into EACH input (common mode).
2. Area law.  An input node fed through a source resistance R obeys
   C dv/dt = i_kick - v/R, so the area under its voltage disturbance is
   integral(v dt) = R * (Q - C v(T)) -> R*Q once the node has recovered,
   whatever C is. The DIFFERENTIAL disturbance therefore has area
        A = Q * (R+ - R-) = Q * dR.
3. Decision rule.  A StrongARM integrates its input on the internal nodes
   until the latch fires, so it decides correctly when
        vid * T_int > k * A          (k absorbs the time weighting of gm)
4. Delay wall.  Hence the shortest integration time that survives:
        T_min = k * Q * dR / vid.
   Q grows with the input pair's gate area (W*L) while offset falls as
   1/sqrt(W*L), so T_min * sigma_os^2 is roughly fixed for a given dR/vid:
   robustness to imbalance is paid in delay (or offset), not in energy.

The test
--------
Designs spread along the balanced-source and robust fronts of the pooled
optimisation logs are simulated with an ideal source (to measure Q), a
balanced 1 kOhm source (to measure T_int), and unbalanced sources with dR
from 0.5 to 6 kOhm, at several input sizes. The script reports how well
  (a) the measured disturbance area matches Q * dR, and
  (b) the rule vid*T_int > k*Q*dR predicts which decisions come out right,
fits k, and predicts the wall for smaller inputs.

Usage
-----
    python scripts/10_wall_model.py                    # designs from results/*.csv
    python scripts/10_wall_model.py --n-per-front 6 --vids 0.002,0.005,0.01,0.02
Outputs: wall_model.csv, fig_wall_model.png and a summary on screen.
"""
import argparse
import csv
import dataclasses
import glob
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kbopt import analysis as an  # noqa: E402
from kbopt import plots  # noqa: E402
from kbopt.cli import add_common, make_tb  # noqa: E402
from kbopt.config import SOURCES, VAR_NAMES, Source  # noqa: E402
from kbopt.metrics import first_crossing, integrate, measure  # noqa: E402
from kbopt.netlist import WAVE_COLS, build_deck  # noqa: E402
from kbopt.sim import run_testbench  # noqa: E402


def pick_designs(paths, n_per_front, kb):
    df, metas = an.load_logs(paths)
    wide = an.to_wide(df)
    pool = an.pool_designs(wide)
    p = an.tb_params(metas)
    names = [s for s in (x.name for x in SOURCES) if s in pool["energy"].columns]
    out = []
    for mode in ("fixed:" + names[0], "robust"):
        ref = an.baseline_ref(pool, names, kb) if mode == "robust" else None
        F, feas = an.score(pool, mode, kb, p, ref)
        idx = an.front_indices(F, feas)
        if not len(idx):
            continue
        order = idx[np.argsort(F[idx, 1])]
        for i in order[np.linspace(0, len(order) - 1, min(n_per_front, len(order))).astype(int)]:
            out.append((mode, {v: float(pool[v].iloc[i]) for v in VAR_NAMES}))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--runs", nargs="*", default=None, help="optimisation logs to take designs from (default results/*.csv)")
    ap.add_argument("--n-per-front", type=int, default=6, help="designs taken from each front")
    ap.add_argument("--vids", default="0.002,0.005,0.01,0.02", help="input sizes in volts")
    ap.add_argument("--dr", default="500,1000,2000,4000,6000", help="extra resistance on the higher input, ohms")
    ap.add_argument("--kb", default="kb_dm_dec")
    a = ap.parse_args()
    if a.backend != "ngspice":
        sys.exit("this script needs the real simulator (--backend ngspice)")
    base_tb = make_tb(a)
    paths = a.runs or sorted(p for p in glob.glob(os.path.join(a.out, "*.csv"))
                             if not os.path.basename(p).startswith(("sens_", "table_", "wall_", "offset_")))
    designs = pick_designs(paths, a.n_per_front, a.kb)
    if not designs:
        sys.exit("no designs found: run the optimisation first, or give --runs")
    r0 = 1e3
    srcs = [Source("I0", "ideal", 0), Source("R1k", "res", r0)] + \
           [Source(f"Rp{int(r0 + float(d))}_n1k", "res", r0 + float(d), rs_n=r0) for d in a.dr.split(",")]
    vids = [float(v) for v in a.vids.split(",")]
    jobs = [(di, v) for di in range(len(designs)) for v in vids]
    print(f"{len(designs)} designs x {len(vids)} input sizes x {len(srcs)} sources")

    def run(job):
        di, vid = job
        tb = dataclasses.replace(base_tb, vid=vid)
        deck, files = build_deck(designs[di][1], srcs, tb)
        try:
            W = run_testbench(deck, files, WAVE_COLS, tb)
        except Exception as exc:          # one failed deck must not stop the rest
            print(f"\n  design {di} vid {vid}: {str(exc)[:120]}")
            return []
        rows = []
        for s, w in zip(srcs, W):
            m = measure(w, tb)
            t = w["time"]
            t_clk = first_crossing(t, w["clk"], tb.vdd / 2, tb.t_meas - tb.guard, tb.t_fall)
            t0 = t_clk - tb.t_edge
            vod = w["outp"] - w["outn"]
            t_reg = first_crossing(t, np.abs(vod), 0.05 * tb.vdd, t_clk, tb.t_fall)
            if not math.isfinite(t_reg):
                t_reg = tb.t_fall
            rows.append(dict(design=di, front=designs[di][0], vid=vid, source=s.name, rp=s.rs, rn=s.r_neg,
                             delay=m["delay"], vod_end=m["vod_end"], t_int=t_reg - t_clk,
                             qp=integrate(t, -w["isp"], t0, t_reg), qn=integrate(t, -w["isn"], t0, t_reg),
                             area=integrate(t, w["vid"] - vid, t0, t_reg), energy=m["energy"],
                             **designs[di][1]))
        return rows

    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for k, rr in enumerate(pool.map(run, jobs), 1):
            rows += rr
            print(f"\r  {k}/{len(jobs)} decks", end="", flush=True)
    print()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "wall_model.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    # ---- analysis -------------------------------------------------------
    key = lambda r: (r["design"], r["vid"])  # noqa: E731
    Q = {key(r): 0.5 * (r["qp"] + r["qn"]) for r in rows if r["source"] == "I0"}
    Tb = {key(r): r["t_int"] for r in rows if r["source"] == "R1k"}
    imb = [r for r in rows if r["rp"] > r["rn"] and key(r) in Q and key(r) in Tb]
    for r in imb:
        r["Q"], r["T_bal"], r["dR"] = Q[key(r)], Tb[key(r)], r["rp"] - r["rn"]
        r["correct"] = r["vod_end"] > 0
    if not imb:
        sys.exit("no usable results")

    print("\n(a) AREA LAW: measured differential disturbance area / (Q * dR), median per design")
    print(f"   {'design':>6} {'front':<14} {'T_int (bal.)':>12} {'Q (fC)':>8} {'area / Q.dR':>12}")
    for di in sorted({r["design"] for r in imb}):
        rr = [r for r in imb if r["design"] == di]
        ratio = np.median([-r["area"] / (r["Q"] * r["dR"]) for r in rr])
        print(f"   {di:6d} {rr[0]['front']:<14} {np.median([r['T_bal'] for r in rr]) * 1e12:9.0f} ps "
              f"{np.median([r['Q'] for r in rr]) * 1e15:8.2f} {ratio:12.3f}")
    print("   (close to 1 = law holds; below 1 = the latch fires before the input has recovered)")

    meas_ok = np.mean([(r["vid"] * r["t_int"] + r["area"] > 0) == r["correct"] for r in imb])
    print(f"\n(b) DECISION RULE with the measured disturbance, vid*T_int > area: agrees in {meas_ok:.1%} "
          f"of {len(imb)} cases")
    ks = np.linspace(0.05, 2.0, 391)
    acc = [np.mean([(r["vid"] * r["T_bal"] > k * r["Q"] * r["dR"]) == r["correct"] for r in imb]) for k in ks]
    k_best = float(ks[int(np.argmax(acc))])
    share = np.mean([r["correct"] for r in imb])
    print(f"(c) PREDICTED RULE, vid*T_bal > k*Q*dR (Q from the ideal source, T_bal from the balanced one):")
    print(f"    best k = {k_best:.2f}, agrees in {max(acc):.1%} of {len(imb)} cases "
          f"({share:.0%} of the cases decide correctly)")

    print("\n(d) PREDICTED WALL: shortest integration time that survives, T_min = k*Q*dR/vid,")
    print("    for the robust-front design with the smallest Q:")
    rob = [r for r in imb if r["front"] == "robust"] or imb
    qmin = min(r["Q"] for r in rob)
    print(f"    Q = {qmin * 1e15:.2f} fC")
    for dR in (1e3, 4e3, 9e3):
        print("    dR = " + f"{dR / 1e3:g} kOhm: " + "  ".join(
            f"vid {v * 1e3:g} mV -> {k_best * qmin * dR / v * 1e9:.2f} ns" for v in (0.01, 0.005, 0.002, 0.001)))

    # ---- figure ---------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), constrained_layout=True)
    ax = axes[0]
    for front, mk, col in (("robust", "o", plots.IDENT[0]), ("fixed", "s", plots.IDENT[1])):
        rr = [r for r in imb if r["front"].startswith(front)]
        if rr:
            ax.scatter([r["Q"] * r["dR"] * 1e12 for r in rr], [-r["area"] * 1e12 for r in rr], s=14, marker=mk,
                       color=col, label={"robust": "robust front", "fixed": "balanced-source front"}[front])
    lim = [1e-1, max(r["Q"] * r["dR"] for r in imb) * 1e12 * 1.5]
    ax.plot(lim, lim, color=plots.INK2, lw=0.8, ls="--")
    ax.set_xscale("log"), ax.set_yscale("log")
    plots.plain_log(ax, xticks=plots.NICE, yticks=plots.NICE)
    ax.set_xlabel("Q·ΔR, predicted (mV·ns)"), ax.set_ylabel("measured disturbance area (mV·ns)")
    ax.set_title("(a) Area law", loc="left", fontsize=8.5)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    ax = axes[1]
    x = np.array([k_best * r["Q"] * r["dR"] / (r["vid"] * r["T_bal"]) for r in imb])
    ok = np.array([r["correct"] for r in imb])
    y = np.array([r["vid"] * 1e3 for r in imb]) * np.exp(np.random.default_rng(0).normal(0, 0.06, len(imb)))
    ax.scatter(x[ok], y[ok], s=14, marker="o", color=plots.IDENT[2], label="decided correctly")
    ax.scatter(x[~ok], y[~ok], s=16, marker="x", color=plots.IDENT[1], label="decided wrongly")
    ax.axvline(1.0, color=plots.INK2, lw=0.8, ls="--")
    ax.set_xscale("log"), ax.set_yscale("log")
    plots.plain_log(ax, xticks=(0.01, 0.1, 1, 10, 100, 1000), yticks=(1, 2, 5, 10, 20, 50))
    ax.set_xlabel("k·Q·ΔR / (vid·T_int)"), ax.set_ylabel("input vid (mV, jittered)")
    ax.set_title(f"(b) Decision rule, k = {k_best:.2f}: {max(acc):.1%} agreement", loc="left", fontsize=8.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.09), ncol=2, fontsize=7, frameon=False)
    print("\nfigure ->", plots.finish(fig, os.path.join(a.out, "fig_wall_model.png"), a.backend))
    print("data   ->", os.path.join(a.out, "wall_model.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
