#!/usr/bin/env python3
"""
05_analyze.py - turn the evaluation logs into the paper's tables and figures.

    python scripts/05_analyze.py                      # everything in results/
    python scripts/05_analyze.py --runs results/nsga2_*.csv

No simulations are run. All designs from all the logs you pass are pooled;
every statement is about that pool (see kbopt/analysis.py for the vocabulary).

Writes, in --out:
    analysis_report.txt     all tables below, as text
    table_cross_*.csv       cross-evaluation tables
    fig_cross_excess.png    HEADLINE: kickback left on the table when the
                            comparator is sized for one source and driven by another
    fig_fronts.png          Pareto fronts, one panel per source
    fig_sizing.png          how the optimal widths move with the source
    fig_spec_energy.png     cheapest design that meets a kickback budget, per source
    fig_convergence.png     hypervolume against simulations, NSGA-II vs random search

How to read the headline table. Row "front@R1k", column "R100k", value 2.4
means: take the designs that are Pareto-optimal for a 1 kOhm source; drive
them from 100 kOhm instead; the median one has 2.4 times more kickback than
another known design with the same (or lower) energy and delay. The diagonal
is 1.0 by construction. If the whole table is close to 1.0, the best sizing
does not depend on the source and the hypothesis is refuted - report that
honestly; it is still a result.
"""
import _path  # noqa: F401
import argparse
import glob
import io
import os
import sys

import numpy as np
import pandas as pd

from kbopt import analysis as an
from kbopt import plots
from kbopt.config import ALL_SOURCES, DEFAULT_KB, VAR_NAMES, VARS, YUAN_FIX, YUAN_SCALED, Source


def ordered_sources(names, metas):
    known = {s.name: s for s in ALL_SOURCES}
    for m in metas.values():
        for d in m.get("sources", []):
            known[d["name"]] = Source(**d)
    srcs = [known[n] for n in names if n in known and known[n].kind != "ideal"]
    return plots.order_sources(srcs)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None, help="evaluation logs (default: <out>/*.csv)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--kb", default=DEFAULT_KB, help="kickback metric to analyse")
    ap.add_argument("--k-spec-lsb", type=float, default=None, help="kickback budget in LSB for section 9 (default: automatic)")
    ap.add_argument("--d-spec-ps", type=float, default=None, help="delay limit in ps for section 9 (default: automatic)")
    a = ap.parse_args()
    paths = a.runs if a.runs else sorted(glob.glob(os.path.join(a.out, "*.csv")))
    paths = [p for p in paths if not os.path.basename(p).startswith(("table_", "sens_", "baseline", "verify"))]
    df, metas = an.load_logs(paths)
    backend = "toy" if (df["backend"] == "toy").any() else "ngspice"
    wide = an.to_wide(df)
    pool = an.pool_designs(wide)
    p = an.tb_params(metas)
    srcs = ordered_sources(list(wide["energy"].columns), metas)
    names = [s.name for s in srcs]
    label = {s.name: plots.source_label(s) for s in srcs}
    out = io.StringIO()

    def say(text=""):
        print(text)
        out.write(text + "\n")

    if backend == "toy":
        say("*** TOY-MODEL DATA: this report tests the software. None of it is a result. ***\n")
    pd.set_option("display.width", 200, "display.max_columns", 30, "display.float_format", lambda v: f"{v:.3g}")

    # ---- 1. runs ---------------------------------------------------------
    say("1. RUNS")
    rows = []
    for run, g in wide.groupby(("run", ""), sort=True):
        m = metas.get(run, {})
        rows.append({"run": run, "algo": m.get("algo", "?"), "mode": m.get("mode", "?"), "seed": m.get("seed", "?"),
                     "designs": len(g), "failed": int((g[("ok", "")] != 1).sum())})
    say(pd.DataFrame(rows).to_string(index=False))
    say(f"\npool: {len(pool)} distinct designs from {len(rows)} runs; kickback metric: {a.kb}")

    # ---- 2. fronts and cross-evaluation ------------------------------------
    scored = {s: an.score(pool, f"fixed:{s}", a.kb, p) for s in names}
    fronts = {s: an.front_indices(*scored[s]) for s in names}
    extra = {}
    ref = an.baseline_ref(pool, names, a.kb)
    if ref is not None and all(np.isfinite(v) and v > 0 for v in ref.values()):
        Fr, fr = an.score(pool, "robust", a.kb, p, ref)
        extra["robust front"] = an.front_indices(Fr, fr)
        base_row = np.ones(len(pool), bool)
        from kbopt.config import BASELINE
        for v in VAR_NAMES:
            base_row &= np.isclose(pool[(v, "")].to_numpy(float), BASELINE[v])
        extra["hand baseline"] = np.nonzero(base_row)[0][:1]
    for ref_name, dsg in (("Yuan fix (literal)", YUAN_FIX), ("Yuan fix (scaled)", YUAN_SCALED)):
        hit = an.find_design(pool, dsg)
        if len(hit):
            extra[ref_name] = hit[:1]
    Fe, fe = an.score(pool, f"ed:{names[0]}", a.kb, p)
    extra["energy+delay only"] = an.front_indices(Fe, fe)
    tabs = an.cross_evaluation(pool, names, a.kb, p, extra)

    say("\n2. PARETO FRONTS (designs of the pool that are optimal for each source)")
    for s in names:
        F = scored[s][0][fronts[s]]
        if len(F):
            say(f"   {s:<8} {len(F):4d} designs   energy {F[:, 0].min() * 1e15:7.1f}..{F[:, 0].max() * 1e15:7.1f} fJ   "
                f"delay {F[:, 1].min() * 1e12:6.1f}..{F[:, 1].max() * 1e12:6.1f} ps   "
                f"kickback {F[:, 2].min() / p['lsb']:8.3g}..{F[:, 2].max() / p['lsb']:8.3g} LSB")
    for k, sub in extra.items():
        say(f"   {k:<18} {len(sub):4d} designs")

    titles = {
        "excess_median": "3. EXCESS KICKBACK, median (rows: sized for; columns: driven by; 1.0 = nothing lost)",
        "excess_p90": "4. EXCESS KICKBACK, 90th percentile",
        "hv_ratio": "5. HYPERVOLUME KEPT (1.0 = nothing lost)",
        "overlap": "6. SHARE OF DESIGNS IN COMMON WITH THE COLUMN'S OWN FRONT",
        "infeasible": "7. SHARE OF THE ROW'S DESIGNS THAT BREAK A CONSTRAINT AT THE COLUMN SOURCE",
    }
    for k, title in titles.items():
        say("\n" + title)
        say(tabs[k].to_string())
        tabs[k].to_csv(os.path.join(a.out, f"table_cross_{k}.csv"))
    ex = tabs["excess_median"].loc[[f"front@{s}" for s in names], names].to_numpy(float)
    off = ex[~np.eye(len(names), dtype=bool)]
    if np.isfinite(off).any():
        say(f"\n   off-diagonal excess kickback (fixed-source fronts): median {np.nanmedian(off):.2f}x, "
            f"largest {np.nanmax(off):.2f}x")
        if "robust front" in extra and len(extra["robust front"]):
            rb = tabs["excess_median"].loc["robust front", names].to_numpy(float)
            say(f"   robust front, same measure: median {np.nanmedian(rb):.2f}x, largest {np.nanmax(rb):.2f}x")

    # ---- 3. sizing ------------------------------------------------------------
    say("\n8. MEDIAN WIDTH (um) ON EACH FRONT")
    groups = {f"front@{s}": fronts[s] for s in names}
    groups.update({k: v for k, v in extra.items() if k not in ("hand baseline", "Yuan fix (literal)", "Yuan fix (scaled)")})
    tab = pd.DataFrame({g: [float(np.median(pool[(v, "")].to_numpy(float)[idx])) if len(idx) else np.nan
                            for v in VAR_NAMES] for g, idx in groups.items()}, index=VAR_NAMES).T
    say(tab.to_string())
    say("   Medians over a whole front mix low-energy and high-speed designs; use them as a first look only.")

    # ---- 4. designing to a spec ------------------------------------------------
    picks, k_spec, d_spec, auto, _ = an.spec_designs(
        pool, names, a.kb, p,
        None if a.k_spec_lsb is None else a.k_spec_lsb * p["lsb"],
        None if a.d_spec_ps is None else a.d_spec_ps * 1e-12)
    say(f"\n9. DESIGNING TO A SPEC: kickback <= {k_spec / p['lsb']:.3g} LSB, delay <= {d_spec * 1e12:.0f} ps"
        + (f"   [{' and '.join(auto)} limit chosen automatically; set --k-spec-lsb / --d-spec-ps]" if auto else ""))
    say("   Each row is the lowest-energy design in the pool that meets the spec with the named source.")
    say("   Right-hand block: its kickback, as a multiple of the budget, with every source (above 1 = spec broken).")
    rows9 = {}
    for key in names + ["all"]:
        i = picks[key]
        row = {}
        if i is None:
            rows9["every source" if key == "all" else key] = {"energy_fJ": np.nan}
            continue
        src_for_e = names if key == "all" else [key]
        row["energy_fJ"] = float(np.mean([scored[s][0][i, 0] for s in src_for_e])) * 1e15
        row["delay_ps"] = float(max(scored[s][0][i, 1] for s in src_for_e)) * 1e12
        for v in VAR_NAMES:
            row[v] = float(pool[(v, "")].iloc[i])
        for s in names:
            row["K@" + s] = scored[s][0][i, 2] / k_spec
        rows9["every source" if key == "all" else key] = row
    t9 = pd.DataFrame(rows9).T
    say(t9.to_string())
    t9.to_csv(os.path.join(a.out, "table_spec_designs.csv"))
    e_all = t9.loc["every source", "energy_fJ"] if "every source" in t9.index else np.nan
    if np.isfinite(e_all):
        pen = e_all / t9.loc[names, "energy_fJ"].astype(float)
        say("   energy of the every-source design relative to each single-source design (the price of not knowing the source):")
        say("   " + "   ".join(f"{s} {v:.2f}x" for s, v in pen.items() if np.isfinite(v)))
    else:
        say("   no pool design meets this spec with every source.")

    # ---- figures ------------------------------------------------------------
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    plots.setup()
    st = plots.source_styles(srcs)

    # (a) headline heat map
    rows_h = [f"front@{s}" for s in names] + [k for k in ("robust front", "energy+delay only", "hand baseline", "Yuan fix (literal)", "Yuan fix (scaled)")
                                                if k in extra]
    M = tabs["excess_median"].loc[rows_h, names].to_numpy(float)
    fig, ax = plt.subplots(figsize=(1.6 + 0.78 * len(names), 1.3 + 0.36 * len(rows_h)), constrained_layout=True)
    vmax = max(2.0, np.nanmax(M))
    im = ax.imshow(np.where(np.isfinite(M), M, np.nan), cmap=plots.SEQ, norm=LogNorm(vmin=1.0, vmax=vmax), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                dark = np.log(M[i, j]) / np.log(vmax) > 0.5
                ax.text(j, i, f"{M[i, j]:.2f}" if M[i, j] < 100 else f"{M[i, j]:.0f}", ha="center", va="center",
                        fontsize=8, color="#ffffff" if dark else plots.INK)
    ax.set_xticks(range(len(names)), [label[s] for s in names], rotation=35, ha="right")
    ax.set_yticks(range(len(rows_h)), [("front for " + label[r[6:]]) if r.startswith("front@") else r for r in rows_h])
    ax.set_xlabel("source actually driving the comparator")
    ax.set_title("Excess kickback factor (median); 1.00 = no better design known", loc="left")
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, len(names)), minor=True), ax.set_yticks(np.arange(-0.5, len(rows_h)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2), ax.tick_params(which="minor", length=0)
    if len(rows_h) > len(names):
        ax.axhline(len(names) - 0.5, color=plots.INK2, lw=0.8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    plots.plain_colorbar(fig.colorbar(im, ax=ax, shrink=0.8, label="times the best known"),
                         ticks=(1, 1.2, 1.5, 2, 3, 5, 10, 20, 50, 100))
    say("\nfigure -> " + plots.finish(fig, os.path.join(a.out, "fig_cross_excess.png"), backend))

    # (b) fronts, one panel per source
    n = len(names)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.9 * ncol + 0.9, 2.3 * nrow + 0.4), constrained_layout=True,
                             squeeze=False)
    allF = np.vstack([scored[s][0][fronts[s]] for s in names if len(fronts[s])])
    dn = LogNorm(vmin=allF[:, 1].min() * 1e12, vmax=allF[:, 1].max() * 1e12)
    sc = None
    for axx, s in zip(axes.ravel(), names):
        F = scored[s][0][fronts[s]]
        if len(F):
            sc = axx.scatter(F[:, 0] * 1e15, F[:, 2] / p["lsb"], c=F[:, 1] * 1e12, cmap=plots.SEQ, norm=dn, s=14,
                             edgecolors="white", linewidths=0.4)
        if "hand baseline" in extra and len(extra["hand baseline"]):
            b = scored[s][0][extra["hand baseline"][0]]
            axx.scatter([b[0] * 1e15], [b[2] / p["lsb"]], marker="*", s=90, color=plots.IDENT[1],
                        edgecolors="white", linewidths=0.6, zorder=5, label="hand baseline")
        for k, (lab, mk) in enumerate((("Yuan fix (literal)", "D"), ("Yuan fix (scaled)", "^"))):
            if lab in extra:
                b = scored[s][0][extra[lab][0]]
                axx.scatter([b[0] * 1e15], [b[2] / p["lsb"]], marker=mk, s=40, color=plots.IDENT[2 + k],
                            edgecolors="white", linewidths=0.6, zorder=5, label=lab)
        axx.set_xscale("log"), axx.set_yscale("log")
        axx.set_title(label[s], loc="left", fontsize=8)
    for axx in axes.ravel()[n:]:
        axx.set_visible(False)
    fig.supxlabel("energy per comparison (fJ)", fontsize=9, color=plots.INK2)
    for axx in axes[:, 0]:
        axx.set_ylabel("kickback (LSB)")
    for axx in axes.ravel()[:n]:
        plots.plain_log(axx, xticks=plots.NICE, yticks=plots.NICE)
    if sc is not None:
        plots.plain_colorbar(fig.colorbar(sc, ax=axes, shrink=0.7, label="delay (ps)"))
    seen = {}
    for axx in axes.ravel()[:n]:                     # one legend entry per reference design, from any panel
        for h_, l_ in zip(*axx.get_legend_handles_labels()):
            seen.setdefault(l_, h_)
    if seen:
        fig.legend(list(seen.values()), list(seen.keys()), loc="outside upper left", ncol=len(seen), frameon=False)
    say("figure -> " + plots.finish(fig, os.path.join(a.out, "fig_fronts.png"), backend))

    # (c) sizing against source
    nv = len(VARS)
    ncv = 4 if nv > 6 else 3
    fig, axes = plt.subplots(int(np.ceil(nv / ncv)), ncv, figsize=(2.45 * ncv, 2.3 * int(np.ceil(nv / ncv))),
                             constrained_layout=True, squeeze=False)
    for axx in axes.ravel()[nv:]:
        axx.set_visible(False)
    for v, axx in zip(VARS, axes.ravel()):
        for i, s in enumerate(names):
            vals = pool[(v.name, "")].to_numpy(float)[fronts[s]]
            if not len(vals):
                continue
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            lo_, hi_ = np.percentile(vals, [5, 95])
            c = st[s]["color"]
            axx.plot([i, i], [lo_, hi_], color=c, lw=1.0, solid_capstyle="butt")
            axx.plot([i, i], [q1, q3], color=c, lw=6, solid_capstyle="butt")
            axx.plot([i - 0.28, i + 0.28], [med, med], color="white", lw=1.6)
        axx.axhline(v.lo, color=plots.AXIS, lw=0.8, ls=":"), axx.axhline(v.hi, color=plots.AXIS, lw=0.8, ls=":")
        axx.set_yscale("log")
        plots.plain_log(axx, x=False, y=True, yticks=plots.NICE)
        axx.set_xticks(range(n), [plots.short_label(x) for x in srcs], rotation=40, ha="right")
        axx.set_title(v.name, loc="left")
        axx.grid(axis="x", visible=False)
    for axx in axes[:, 0]:
        axx.set_ylabel("size on the front (um)")
    fig.suptitle("Optimal sizes against source (+ input / − input resistance): median (white), middle half "
                 "(thick), 5-95 % (thin); dotted = search bounds", fontsize=8.5, x=0.5, ha="center")
    say("figure -> " + plots.finish(fig, os.path.join(a.out, "fig_sizing.png"), backend))

    # (c2) energy needed to meet the spec
    e9 = t9.loc[names, "energy_fJ"].astype(float).to_numpy()
    if np.isfinite(e9).any():
        fig, ax = plt.subplots(figsize=(0.75 * n + 1.6, 2.9), constrained_layout=True)
        ax.bar(range(n), np.nan_to_num(e9), width=0.62, color=plots.IDENT[0])
        for i, v in enumerate(e9):
            ax.text(i, v if np.isfinite(v) else 0, f"{v:.0f}" if np.isfinite(v) else "not met", ha="center", va="bottom",
                    fontsize=8, color=plots.INK)
        if np.isfinite(e_all):
            ax.axhline(e_all, color=plots.INK2, lw=1.2, ls="--")
            ax.text(n - 0.5, e_all, f"one design for every source: {e_all:.0f} fJ ", ha="right", va="bottom", fontsize=8,
                    color=plots.INK2)
        ax.set_xticks(range(n), [label[s] for s in names], rotation=35, ha="right")
        ax.set_ylabel("lowest energy that meets the spec (fJ)")
        ax.set_title(f"Kickback <= {k_spec / p['lsb']:.3g} LSB, delay <= {d_spec * 1e12:.0f} ps", loc="left")
        ax.grid(axis="x", visible=False)
        say("figure -> " + plots.finish(fig, os.path.join(a.out, "fig_spec_energy.png"), backend))

    # (d) convergence
    conv = {}
    rob_ref = None
    if "robust front" in extra and len(extra["robust front"]):
        Fr_, _ = an.score(pool, "robust", a.kb, p, ref)
        rob_ref = Fr_[extra["robust front"]]
    for run, g in wide.groupby(("run", ""), sort=True):
        m = metas.get(run)
        if not m:
            continue
        if m["mode"] == "robust" and rob_ref is not None:      # robust runs: reference = pooled robust front
            s, F = "robust", rob_ref
        elif m["mode"].startswith("fixed:") and m["mode"][6:] in names and len(fronts[m["mode"][6:]]):
            s = m["mode"][6:]
            F = scored[s][0][fronts[s]]
        else:
            continue
        ns, hv = an.convergence(g, m["mode"], a.kb, p, F.min(axis=0), F.max(axis=0), step=int(m.get("pop", 40)),
                                ref=ref if m["mode"] == "robust" else None)
        conv.setdefault(s, {}).setdefault(m["algo"], []).append((ns, hv))
    label.setdefault("robust", "robust (worst case over all sources)")
    both = [s for s in ["robust"] + list(names) if s in conv and len(conv[s]) >= 2]
    if both:
        say("\n10. HYPERVOLUME AT THE END OF THE BUDGET (mean over seeds; reference = pooled front)")
        fig, axes = plt.subplots(1, len(both), figsize=(3.3 * len(both), 2.9), constrained_layout=True, squeeze=False)
        for axx, s in zip(axes[0], both):
            for k, algo in enumerate(("nsga2", "random")):
                if algo not in conv[s]:
                    continue
                runs_ = conv[s][algo]
                L = min(len(ns) for ns, _ in runs_)
                ns = runs_[0][0][:L]
                H = np.array([hv[:L] for _, hv in runs_])
                axx.plot(ns, H.mean(axis=0), color=plots.IDENT[k], marker=plots.IDENT_MARK[k], markevery=max(1, L // 8),
                         label={"nsga2": "NSGA-II", "random": "random search"}[algo] + f" ({len(runs_)} seed{'s' if len(runs_) > 1 else ''})")
                if len(runs_) > 1:
                    axx.fill_between(ns, H.min(axis=0), H.max(axis=0), color=plots.IDENT[k], alpha=0.15, lw=0)
                say(f"   {s:<8} {algo:<7} {H[:, -1].mean():.4f}  (min {H[:, -1].min():.4f}, max {H[:, -1].max():.4f}, "
                    f"{len(runs_)} seeds, {ns[-1]} simulations)")
            axx.set_xlabel("simulations"), axx.set_title(label[s], loc="left")
            axx.legend(loc="upper left", frameon=False)
        axes[0, 0].set_ylabel("hypervolume (normalised)")
        say("figure -> " + plots.finish(fig, os.path.join(a.out, "fig_convergence.png"), backend))
    else:
        say("\n(no source has both an NSGA-II and a random-search run: convergence figure skipped)")

    # (e) price of robustness: lowest energy against a delay budget
    by_name = {x.name: x for x in ALL_SOURCES}
    bal = [s for s in names if s in by_name and by_name[s].r_neg == by_name[s].rs]
    harm = sorted([s for s in names if s in by_name and by_name[s].rs > by_name[s].r_neg],
                  key=lambda s: (by_name[s].kind != "res", by_name[s].rs / by_name[s].r_neg))
    if bal and harm:
        E_ = np.column_stack([scored[s][0][:, 0] for s in names])
        D_ = np.column_stack([scored[s][0][:, 1] for s in names])
        OK_ = np.column_stack([scored[s][1] for s in names])
        col = {s: i for i, s in enumerate(names)}
        groups = [("balanced source only", bal)] + [(f"balanced + {plots.short_label(by_name[s])}", bal + [s]) for s in harm]
        groups.append(("every source", list(names)))
        budgets = np.geomspace(100e-12, 3e-9, 60)
        say("\n11. PRICE OF ROBUSTNESS: lowest energy that works with a set of sources, against a delay budget")
        say("    (a design counts only if it decides correctly within the budget with every source in the set;")
        say("     its energy is the largest over those sources)")
        say(f"   {'sources':<34} {'fastest possible':>16} {'energy there':>13} {'lowest energy':>14}")
        curves = []
        for gname, gs in groups:
            ix = [col[s] for s in gs]
            ok = OK_[:, ix].all(axis=1)
            dmax, emax = D_[:, ix].max(axis=1), E_[:, ix].max(axis=1)
            y = np.array([emax[ok & (dmax <= b)].min() if (ok & (dmax <= b)).any() else np.nan for b in budgets])
            curves.append((gname, y))
            if ok.any():
                i_fast = np.nanargmin(np.where(ok, dmax, np.nan))
                say(f"   {gname:<34} {dmax[i_fast] * 1e12:13.0f} ps {emax[i_fast] * 1e15:10.0f} fJ "
                    f"{np.nanmin(np.where(ok, emax, np.nan)) * 1e15:11.0f} fJ")
            else:
                say(f"   {gname:<34} {'none':>16}")
        fig, ax = plt.subplots(figsize=(5.2, 3.3), constrained_layout=True)
        for k, (gname, y) in enumerate(curves):
            last = k == len(curves) - 1
            ax.step(budgets * 1e12, y * 1e15, where="post", lw=2 if not last else 1.6,
                    color=plots.INK2 if last else plots.IDENT[k % len(plots.IDENT)],
                    ls="--" if last else "-", label=gname)
        ax.set_xscale("log"), ax.set_yscale("log")
        plots.plain_log(ax, xticks=plots.NICE, yticks=plots.NICE)
        ax.set_xlabel("delay budget (ps)"), ax.set_ylabel("lowest energy that works (fJ)")
        ax.set_title("Price of robustness to source imbalance", loc="left", fontsize=9)
        ax.legend(loc="upper right", fontsize=7, frameon=False)
        say("figure -> " + plots.finish(fig, os.path.join(a.out, "fig_price.png"), backend))

    with open(os.path.join(a.out, "analysis_report.txt"), "w") as fh:
        fh.write(out.getvalue())
    print(f"\nreport -> {os.path.join(a.out, 'analysis_report.txt')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
