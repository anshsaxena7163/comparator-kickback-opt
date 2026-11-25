#!/usr/bin/env python3
"""
03_sensitivity.py - the go / no-go experiment. Run it BEFORE any optimisation.

    python scripts/03_sensitivity.py

A few hundred simulations (minutes to an hour). It answers the question the
whole paper rests on:

    Does the way kickback depends on transistor sizes change with the source
    impedance, and in particular with IMBALANCE between the two inputs?

Why that is the right question. Energy and delay hardly depend on the source.
If kickback factorises, kickback(sizing, source) = f(sizing) x g(source), then
changing the source only rescales one objective, the ranking of designs never
changes, and the Pareto-optimal sizings are the same for every source. There
would be nothing for source-aware sizing to find.

Part A  - symmetric source sweep of the baseline, with the first-order
          crossover model V = A (Rs/Rc)(1 - exp(-Rc/Rs)) fitted to it.
          -> sens_source_sweep.png (model-versus-simulation figure)
Part A2 - imbalance sweep (1 kOhm on one input, 1-50 kOhm on the other, both
          orientations), clock and output kickback separated, for the
          baseline and both versions of Yuan's fix (literal and scaled).
          -> sens_imbalance.png, sens_imbalance.csv
Part B  - each size swept alone, kickback at every source divided by its
          baseline value. Curves on top of each other = separable.
          -> sens_width_sweeps.png, sens_separability.csv
Part C  - tail length alone at the most imbalanced source: kickback, delay and
          energy. Tests Yuan's "no speed penalty" observation.
          -> sens_tail_length.png, sens_tail_length.csv
Part D  - tail width x length grid against the imbalanced sources, including
          the "beyond sizing" 10:1 ones: which tails decide correctly, and at
          what delay. -> sens_tail_grid.png, sens_tail_grid.csv

The verdict thresholds (1.15 and 1.5) are rules of thumb: look at the figures.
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
from kbopt.config import DEFAULT_KB, SOURCES_BEYOND, VARS, YUAN_FIX, YUAN_SCALED, Source
from kbopt.evaluate import Evaluator


def crossover(rs, a, rc):
    x = rc / np.asarray(rs, float)
    return a * (1.0 - np.exp(-x)) / x


def fit_crossover(rs, v):
    """Least squares in log space. Returns (A, Rc, worst ratio between model and data)."""
    rs, v = np.asarray(rs, float), np.asarray(v, float)
    try:
        from scipy.optimize import least_squares
        f = lambda q: np.log(crossover(rs, math.exp(q[0]), math.exp(q[1]))) - np.log(v)  # noqa: E731
        sol = least_squares(f, [math.log(v.max()), math.log(np.sqrt(rs.min() * rs.max()))])
        a, rc = math.exp(sol.x[0]), math.exp(sol.x[1])
    except ImportError:                      # coarse grid search instead
        best = (np.inf, v.max(), rs[0])
        for rc in np.logspace(np.log10(rs.min()) - 1, np.log10(rs.max()) + 1, 400):
            shape = crossover(rs, 1.0, rc)
            a = math.exp(np.mean(np.log(v) - np.log(shape)))
            err = np.sum((np.log(a * shape) - np.log(v)) ** 2)
            if err < best[0]:
                best = (err, a, rc)
        _, a, rc = best
    ratio = crossover(rs, a, rc) / v
    return a, rc, float(np.max(np.maximum(ratio, 1 / ratio)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--widths", default="", help="sizing to sweep around (default BASELINE)")
    ap.add_argument("--kb", default=DEFAULT_KB, help="kickback metric (see kbopt/metrics.py)")
    ap.add_argument("--points", type=int, default=7, help="values per width in part B")
    ap.add_argument("--rs-min", type=float, default=100.0)
    ap.add_argument("--rs-max", type=float, default=1e6)
    a = ap.parse_args()
    tb, sources, base = make_tb(a), pick_sources(a), parse_widths(a.widths)
    os.makedirs(a.out, exist_ok=True)
    import matplotlib.pyplot as plt
    plots.setup()

    # ------------------------------------------------------------------ A
    print("Part A: source sweep at the baseline sizing")
    rs = np.logspace(math.log10(a.rs_min), math.log10(a.rs_max), 13)
    cs = np.logspace(math.log10(20e-15), math.log10(2e-12), 9)
    sweep = [Source(f"r{i}", "res", float(r)) for i, r in enumerate(rs)] + \
            [Source(f"c{i}", "cap", 100.0, float(c)) for i, c in enumerate(cs)]
    res = Evaluator(tb, sweep, backend=a.backend).evaluate(base)
    if not res.ok:
        print(f"simulation failed: {res.err}")
        return 1
    g = lambda name, key: np.array([res.per_source[s.name][key] for s in sweep if s.name.startswith(name)])  # noqa: E731
    dm_r, cm_r, pre_r = g("r", a.kb), g("r", "kb_cm_pk"), g("r", "kb_pre")
    dm_c, cm_c = g("c", a.kb), g("c", "kb_cm_pk")
    settled = pre_r <= 0.1 * dm_r                       # points where the source recovers within one period
    fa, frc, ferr = fit_crossover(rs[settled], dm_r[settled]) if settled.sum() >= 4 else (np.nan, np.nan, np.nan)
    print(f"  {'Rs':>10} {'DM kick':>10} {'CM kick':>10} {'left over before edge':>22}")
    for r, d, c, p_ in zip(rs, dm_r, cm_r, pre_r):
        print(f"  {eng(r, 'Ohm'):>10} {eng(d, 'V'):>10} {eng(c, 'V'):>10} {eng(p_, 'V'):>22}" + ("" if p_ <= 0.1 * d else "   <- not settled"))
    if math.isfinite(fa):
        print(f"  crossover model fit: plateau A = {eng(fa, 'V')}, corner Rc = {eng(frc, 'Ohm')}, "
              f"worst model/simulation ratio = {ferr:.2f}x")
        print("  (a ratio near 1 means the two-parameter model explains the simulation; if it is far\n"
              "   from 1 the simple model is missing something - that is a finding, not a failure)")
    with open(os.path.join(a.out, "sens_source_sweep.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["kind", "rs_ohm", "c_farad", a.kb, "kb_cm_pk", "kb_pre"])
        for s in sweep:
            m = res.per_source[s.name]
            wr.writerow([s.kind, s.rs, s.c, m[a.kb], m["kb_cm_pk"], m["kb_pre"]])

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    ax[0].loglog(rs, dm_r, "o-", color=plots.IDENT[0], label="differential (simulated)")
    ax[0].loglog(rs, cm_r, "s-", color=plots.IDENT[1], label="common mode (simulated)")
    if math.isfinite(fa):
        rr = np.logspace(math.log10(rs[0]), math.log10(rs[-1]), 200)
        ax[0].loglog(rr, crossover(rr, fa, frc), "--", color=plots.INK2, lw=1.2, label="crossover model (fit)")
    if (~settled).any():
        ax[0].axvspan(rs[~settled][0], rs[-1], color=plots.GRID, alpha=0.6, lw=0)
        lo_y, hi_y = ax[0].get_ylim()
        ax[0].text(rs[~settled][0] * 1.15, math.sqrt(lo_y * hi_y) * 0.3, "not settled within one period",
                   fontsize=7, color=plots.INK2, rotation=90, va="center", ha="left")
    ax[0].set_xlabel("source resistance Rs (Ω)"), ax[0].set_ylabel("peak kickback (V)")
    ax[0].set_title("(a) resistive source", loc="left")
    ax[0].legend(loc="lower center", bbox_to_anchor=(0.56, 0.0))
    ax[1].loglog(cs * 1e15, dm_c, "o-", color=plots.IDENT[0], label="differential")
    ax[1].loglog(cs * 1e15, cm_c, "s-", color=plots.IDENT[1], label="common mode")
    ax[1].set_xlabel("hold capacitance Cs (fF)"), ax[1].set_ylabel("peak kickback (V)")
    ax[1].set_title("(b) input held on a capacitor", loc="left"), ax[1].legend(loc="upper right")
    print("  figure ->", plots.finish(fig, os.path.join(a.out, "sens_source_sweep.png"), a.backend))

    # ------------------------------------------------------------------ A2
    print("\nPart A2: IMBALANCE sweep - 1 kOhm on one input, 1-50 kOhm on the other (Yuan 2025)")
    print("         for the baseline and both versions of Yuan's fix (literal: long tail; scaled: his narrow long tail)")
    ratios = np.array([1, 1.5, 2, 3, 5, 7, 10, 20, 50])
    imb = [Source(f"h{i}", "res", 1e3 * r, rs_n=1e3) for i, r in enumerate(ratios)] + \
          [Source(f"l{i}", "res", 1e3, rs_n=1e3 * r) for i, r in enumerate(ratios)]
    designs = {"baseline": base,
               "Yuan literal": dict(base, l_tail=YUAN_FIX["l_tail"]),
               "Yuan scaled": dict(base, w_tail=YUAN_SCALED["w_tail"], l_tail=YUAN_SCALED["l_tail"])}
    curves = {}
    for nm, wd in designs.items():
        r_ = Evaluator(tb, imb, backend=a.backend).evaluate(wd)
        if not r_.ok:
            print(f"  {nm}: simulation failed: {r_.err}")
            continue
        curves[nm] = {k: (np.array([r_.per_source[f"h{i}"][k] for i in range(len(ratios))]),
                          np.array([r_.per_source[f"l{i}"][k] for i in range(len(ratios))]))
                      for k in ("kb_clk", "kb_out", "kb_against", "flip", "delay", "energy")}
    print(f"  {'design':<10} {'R(+)/R(-)':>9} {'clock kick':>11} {'output kick':>12} {'against':>9} {'flip':>5} {'delay':>9}")
    for nm, c in curves.items():
        for i, r in enumerate(ratios):
            print(f"  {nm:<10} {r:9.1f} {eng(c['kb_clk'][0][i], 'V'):>11} {eng(c['kb_out'][0][i], 'V'):>12} "
                  f"{eng(c['kb_against'][0][i], 'V'):>9} {'YES' if c['flip'][0][i] else '':>5} {eng(c['delay'][0][i], 's'):>9}")
    with open(os.path.join(a.out, "sens_imbalance.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["design", "orientation", "ratio", "kb_clk", "kb_out", "kb_against", "flip", "delay", "energy"])
        for nm, c in curves.items():
            for o, oname in ((0, "larger R on + input"), (1, "larger R on - input")):
                for i, r in enumerate(ratios):
                    wr.writerow([nm, oname, r] + [c[k][o][i] for k in ("kb_clk", "kb_out", "kb_against", "flip",
                                                                       "delay", "energy")])
    if curves:
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), constrained_layout=True, sharey=True)
        for o, axx, ttl in ((0, ax[0], "(a) larger resistance on the + input (harmful)"),
                            (1, ax[1], "(b) larger resistance on the − input")):
            for k, (nm, c) in enumerate(curves.items()):
                axx.loglog(ratios, np.maximum(c["kb_clk"][o], 1e-7), "-", marker=plots.IDENT_MARK[k],
                           color=plots.IDENT[k], label=f"{nm}: clock kickback")
                axx.loglog(ratios, np.maximum(c["kb_out"][o], 1e-7), "--", marker=plots.IDENT_MARK[k],
                           color=plots.IDENT[k], label=f"{nm}: output kickback", markerfacecolor="white")
            axx.axhline(abs(tb.vid), color=plots.INK2, lw=0.8, ls=":")
            axx.text(ratios[0], abs(tb.vid) * 1.1, f" input = {abs(tb.vid) * 1e3:g} mV", fontsize=7, color=plots.INK2)
            axx.set_xlabel("resistance ratio (larger / 1 kΩ)"), axx.set_title(ttl, loc="left", fontsize=8.5)
            plots.plain_log(axx, y=False, xticks=plots.NICE)
        ax[0].set_ylabel("peak differential disturbance (V)")
        ax[1].legend(loc="lower right", fontsize=7)
        print("  figure ->", plots.finish(fig, os.path.join(a.out, "sens_imbalance.png"), a.backend))

    # ------------------------------------------------------------------ B
    print(f"\nPart B: one size at a time ({a.points} values each), all sources in config.SOURCES")
    ev = Evaluator(tb, sources, backend=a.backend, workers=a.workers,
                   log_path=os.path.join(a.out, "sens_width_sweeps.csv"), run_name="sensitivity")
    ref = ev.evaluate(base)
    if not ref.ok:
        print(f"baseline failed: {ref.err}")
        return 1
    st = plots.source_styles(sources)
    ncol = 4 if len(VARS) > 6 else 3
    nrow = int(np.ceil(len(VARS) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.45 * ncol, 2.35 * nrow + 0.5), constrained_layout=True,
                             sharey=True, squeeze=False)
    for axx in axes.ravel()[len(VARS):]:
        axx.set_visible(False)
    rows = []
    for v, axx in zip(VARS, axes.ravel()):
        ws = np.unique(np.round(np.append(np.logspace(math.log10(v.lo), math.log10(v.hi), a.points), base[v.name]), 2))
        results = ev.evaluate_many([dict(base, **{v.name: float(w)}) for w in ws])
        norm = {s.name: np.array([r.per_source[s.name][a.kb] / ref.per_source[s.name][a.kb] if r.ok else np.nan
                                  for r in results]) for s in sources}
        stack = np.array([norm[s.name] for s in sources])
        ok = np.all(np.isfinite(stack), axis=0) & (stack.min(axis=0) > 0)
        spread = float(np.max(stack[:, ok].max(axis=0) / stack[:, ok].min(axis=0))) if ok.any() else float("nan")
        rows.append((v.name, v.what, spread))
        for s in sources:
            axx.plot(ws, norm[s.name], **dict(st[s.name], markersize=3.5, linewidth=1.3))
        axx.axvline(base[v.name], color=plots.AXIS, lw=0.8, zorder=0)
        axx.set_xscale("log"), axx.set_yscale("log")
        axx.set_title(f"{v.name}  (spread {spread:.2f}x)", loc="left")
        axx.set_xlabel("length (um)" if v.name.startswith("l_") else "width (um)")
    for v, axx in zip(VARS, axes.ravel()):                 # after all panels: the y axis is shared
        plots.plain_log(axx, xticks=plots.NICE, yticks=plots.NICE)
    for axx in axes[:, 0]:
        axx.set_ylabel("kickback / baseline")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=min(4, len(sources)))
    print("  figure ->", plots.finish(fig, os.path.join(a.out, "sens_width_sweeps.png"), a.backend))

    with open(os.path.join(a.out, "sens_separability.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["variable", "device", "spread"])
        wr.writerows(rows)
    print(f"\n  {'variable':<8} {'device':<34} {'spread across sources':>22}")
    for name, what, sp in rows:
        print(f"  {name:<8} {what[:34]:<34} {sp:>21.2f}x")
    # ------------------------------------------------------------------ C
    print("\nPart C: Yuan's claim - does a longer tail cut clock kickback WITHOUT slowing the comparator?")
    worst_src = max((s for s in sources if s.kind == "res"), key=lambda s: s.rs / s.r_neg, default=None)
    if worst_src is not None:
        lt_var = next(v for v in VARS if v.name == "l_tail")
        lts = np.unique(np.round(np.append(np.logspace(math.log10(lt_var.lo), math.log10(lt_var.hi), a.points),
                                           base["l_tail"]), 3))
        rc = ev.evaluate_many([dict(base, l_tail=float(x)) for x in lts])
        r0 = ref.per_source[worst_src.name]
        print(f"  source {worst_src.name}; values relative to the baseline (l_tail = {base['l_tail']:g} um)")
        print(f"  {'l_tail':>7} {'clock kick':>11} {'output kick':>12} {'delay':>7} {'energy':>7}")
        rowsC = []
        for x, r_ in zip(lts, rc):
            if not r_.ok:
                continue
            m_ = r_.per_source[worst_src.name]
            q = [m_[k] / r0[k] if r0[k] > 0 else float("nan") for k in ("kb_clk", "kb_out", "delay", "energy")]
            rowsC.append([x] + q)
            print(f"  {x:7.2f} {q[0]:10.2f}x {q[1]:11.2f}x {q[2]:6.2f}x {q[3]:6.2f}x")
        with open(os.path.join(a.out, "sens_tail_length.csv"), "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["l_tail_um", "kb_clk_rel", "kb_out_rel", "delay_rel", "energy_rel"])
            wr.writerows(rowsC)
        if rowsC:
            R = np.array(rowsC)
            fig, ax = plt.subplots(figsize=(4.2, 3.0), constrained_layout=True)
            for k, (col, lab) in enumerate(((1, "clock kickback"), (2, "output kickback"), (3, "delay"), (4, "energy"))):
                ax.plot(R[:, 0], R[:, col], marker=plots.IDENT_MARK[k], color=plots.IDENT[k], label=lab)
            ax.axhline(1.0, color=plots.AXIS, lw=0.8)
            ax.set_xscale("log"), ax.set_yscale("log")
            plots.plain_log(ax, xticks=plots.NICE, yticks=plots.NICE)
            ax.set_xlabel("tail length (um)"), ax.set_ylabel("relative to baseline")
            ax.set_title(f"Tail length, source {plots.source_label(worst_src)}", loc="left", fontsize=8.5)
            ax.legend(loc="best", fontsize=7)
            print("  figure ->", plots.finish(fig, os.path.join(a.out, "sens_tail_length.png"), a.backend))
        print("  Yuan reported no delay penalty in one example. If delay rises here, his claim does not carry\n"
              "  over to this circuit and supply, and finding the best compromise is a job for the optimiser.")

    # ------------------------------------------------------------------ D
    print("\nPart D: tail width x length grid. Does ANY tail fix the wrong decisions, and at what delay?")
    imb_src = [s for s in sources if s.r_neg != s.rs and s.rs > s.r_neg] + list(SOURCES_BEYOND)
    bal_src = next((s for s in sources if s.r_neg == s.rs and s.kind == "res"), Source("R1k", "res", 1e3))
    grid_src = [bal_src] + imb_src
    wts, lts_d = (0.42, 1.0, 2.0, 4.0, 8.0), (0.15, 0.5, 1.0, 2.0, 3.0)
    cells = [(w_, l_) for w_ in wts for l_ in lts_d]
    evd = Evaluator(tb, grid_src, backend=a.backend, workers=a.workers)
    rd = evd.evaluate_many([dict(base, w_tail=w_, l_tail=l_) for w_, l_ in cells])
    def status(m):
        if m["vod_end"] < 0:
            return "WRONG"                      # kickback flipped the decision
        if m["vod_end"] >= tb.vod_ok_frac * tb.vdd and math.isfinite(m["delay"]) and m["delay"] <= tb.max_delay:
            return "yes"
        return "slow"                           # right way, but not within the delay limit
    print(f"  delay at {bal_src.name}; then at each unbalanced source: yes = correct within {eng(tb.max_delay, 's')},\n"
          f"  slow = correct but over the limit, WRONG = kickback flipped the decision")
    print(f"  {'W_tail':>6} {'L_tail':>6} {'delay':>9}  " + " ".join(f"{s.name:>10}" for s in imb_src))
    rowsD = []
    for (w_, l_), r_ in zip(cells, rd):
        if not r_.ok:
            print(f"  {w_:6.2f} {l_:6.2f}  simulation failed")
            continue
        d0 = r_.per_source[bal_src.name]["delay"]
        sts = [status(r_.per_source[s.name]) for s in imb_src]
        print(f"  {w_:6.2f} {l_:6.2f} {eng(d0, 's'):>9}  " + " ".join(f"{x:>10}" for x in sts))
        rowsD.append([w_, l_, d0, r_.per_source[bal_src.name]["energy"]] + sts
                     + [r_.per_source[s.name]["delay"] for s in imb_src]
                     + [r_.per_source[s.name]["kb_against"] for s in imb_src])
    with open(os.path.join(a.out, "sens_tail_grid.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["w_tail_um", "l_tail_um", "delay_balanced", "energy_balanced"]
                    + [f"status_{s.name}" for s in imb_src] + [f"delay_{s.name}" for s in imb_src]
                    + [f"kb_against_{s.name}" for s in imb_src])
        wr.writerows(rowsD)
    if rowsD:
        nimb = len(imb_src)
        R = np.array([r[:4] for r in rowsD], float)
        ncorrect = np.array([sum(x == "yes" for x in r[4:4 + nimb]) for r in rowsD])
        fig, ax = plt.subplots(figsize=(4.6, 3.2), constrained_layout=True)
        for k in range(nimb + 1):
            sel = ncorrect == k
            if sel.any():
                ax.scatter(R[sel, 2] * 1e12, R[sel, 3] * 1e15, s=26, marker=plots.IDENT_MARK[k % len(plots.IDENT_MARK)],
                           color=plots.IDENT[k % len(plots.IDENT)], label=f"correct at {k} of {nimb}")
        ax.axvline(tb.max_delay * 1e12, color=plots.INK2, lw=0.8, ls=":")
        ax.set_xscale("log"), ax.set_yscale("log")
        plots.plain_log(ax, xticks=plots.NICE, yticks=plots.NICE)
        ax.set_xlabel(f"delay at {bal_src.name} (ps)"), ax.set_ylabel("energy (fJ)")
        ax.set_title("Tail width x length grid", loc="left", fontsize=8.5)
        ax.legend(loc="best", fontsize=7)
        print("  figure ->", plots.finish(fig, os.path.join(a.out, "sens_tail_grid.png"), a.backend))
    print(f"  Sources {', '.join(s.name for s in SOURCES_BEYOND)} are the 'beyond sizing' cases: they are not\n"
          "  optimisation targets. If no row decides them correctly, that limit is itself a result.")

    worst = np.nanmax([r[2] for r in rows])
    print("\nVERDICT (rule of thumb - look at the figure before believing it)")
    if worst < 1.15:
        print(f"  largest spread {worst:.2f}x: kickback is close to separable. The best sizing will barely\n"
              "  depend on the source, so source-aware optimisation has little to find. STOP and rethink\n"
              "  (other kickback metric? --kb kb_dm_dec or kb_res; wider source range? add capacitance at\n"
              "  the input?) before spending days on optimisation runs.")
    elif worst < 1.5:
        print(f"  largest spread {worst:.2f}x: a moderate effect. Worth a small optimisation run to see whether\n"
              "  the fronts actually differ; keep expectations (and the paper's claims) modest.")
    else:
        print(f"  largest spread {worst:.2f}x: the sizing-kickback relation clearly changes with the source.\n"
              "  The hypothesis is alive: go on to 04_optimize.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
