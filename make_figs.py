"""Paper figures at IEEE column width, as vector PDF, from the saved results."""
import csv
import glob
import sys

import numpy as np

sys.path.insert(0, ".")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kbopt import analysis as an  # noqa: E402
from kbopt import plots  # noqa: E402
from kbopt.config import ALL_SOURCES  # noqa: E402

# Run from the project folder:  python make_figs.py
# Inputs (all produced by the simulation scripts on your own machine):
#   results/switch/switch_resistance.csv   <- scripts/08_switch_resistance.py --out results/switch
#   results/*.csv                          <- the NSGA-II / random runs (scripts/04_optimize.py)
#   results/wall/wall_model.csv            <- scripts/10_wall_model.py --out results/wall
import os
SWITCH_CSV = "results/switch/switch_resistance.csv"
RUNS_GLOB = "results/*.csv"
WALL_CSV = "results/wall/wall_model.csv"
OUT = "paper/figs/"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "pdf.fonttype": 42})
C1, C2, C3, INK = plots.IDENT[0], plots.IDENT[1], plots.IDENT[2], plots.INK2


def save(fig, name):
    fig.savefig(OUT + name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- switches
rows = [list(map(float, r)) for r in list(csv.reader(open(SWITCH_CSV)))[1:]]
R = np.array(rows)
fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2), sharey=True, constrained_layout=True)
for ax, vdd in zip(axes, (1.8, 1.2)):
    S = R[np.isclose(R[:, 0], vdd)]
    rn0 = S[0, 2]
    # the transmission gate follows the lower of the two curves, so draw it as a
    # wide grey band underneath them rather than a line that would be hidden
    ax.plot(S[:, 1], S[:, 4] / rn0, color="0.78", lw=4.0, solid_capstyle="butt", zorder=1,
            label="transmission gate")
    ax.plot(S[:, 1], S[:, 3] / rn0, color=C1, lw=1.2, zorder=3, label="SW1: PMOS to $V_R$")
    ax.plot(S[:, 1], S[:, 2] / rn0, color=C2, lw=1.2, zorder=3, label="SW2: NMOS to $V_R$")
    if S.shape[1] > 5:   # ratioed transmission gate (PMOS 3x wider), if script 08 produced it
        ax.plot(S[:, 1], S[:, 5] / rn0, color=INK, lw=0.9, ls="--", zorder=4, label="TG, PMOS 3$\\times$ wider")
    i = int(np.argmax(S[:, 4]))
    ax.annotate(f"TG peak {S[i, 4] / rn0:,.0f}:1", (S[i, 1], S[i, 4] / rn0), xytext=(6, 2),
                textcoords="offset points", ha="left", fontsize=6.2, color=INK)
    for r in (2, 5):
        ax.axhline(r, color=INK, lw=0.5, ls=":", zorder=2)
    ax.set_yscale("log"), ax.set_ylim(0.5, 5000), ax.set_xlim(0, vdd)
    ax.set_xlabel("$V_R$ (V)")
    ax.set_title(f"$V_{{DD}}$ = {vdd:g} V", loc="left")
    plots.plain_log(ax, x=False, yticks=(1, 10, 100, 1000))
axes[0].set_ylabel("$R_{V_R\\,\\mathrm{side}}/R_{\\mathrm{gnd\\,side}}$")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h[1:] + h[:1], l[1:] + l[:1], loc="outside lower center", ncol=2, frameon=False,
           handlelength=1.6, columnspacing=1.0)
save(fig, "fig_switch.pdf")

# ---------------------------------------------------------------- price of robustness
paths = sorted(glob.glob(RUNS_GLOB))
df, metas = an.load_logs(paths)
pool = an.pool_designs(an.to_wide(df))
p = an.tb_params(metas)
names = ["R1k", "Rp2k_n1k", "Rp5k_n1k", "Rp1k_n5k", "SAR_eq", "SAR_p5k"]
sc = {s: an.score(pool, f"fixed:{s}", "kb_dm_dec", p) for s in names}
E = np.column_stack([sc[s][0][:, 0] for s in names])
D = np.column_stack([sc[s][0][:, 1] for s in names])
OK = np.column_stack([sc[s][1] for s in names])
col = {s: i for i, s in enumerate(names)}
groups = [("balanced sources only", ["R1k", "SAR_eq"], C1, "-"),
          ("+ 2 k$\\Omega$ / 1 k$\\Omega$", ["R1k", "SAR_eq", "Rp2k_n1k"], C2, "-"),
          ("+ 5 k$\\Omega$ / 1 k$\\Omega$ and SAR 5:1 (all)", names, C3, "-")]
budgets = np.geomspace(100e-12, 2.5e-9, 80)
fig, ax = plt.subplots(figsize=(3.5, 2.05), constrained_layout=True)
for g, gs, c, ls in groups:
    ix = [col[s] for s in gs]
    ok = OK[:, ix].all(axis=1)
    dmax, emax = D[:, ix].max(axis=1), E[:, ix].max(axis=1)
    # exact staircase: evaluate the lowest energy at every delay where it can change,
    # so the curve starts at the fastest correct design instead of at a grid point
    bs = np.unique(np.concatenate([dmax[ok & (dmax <= budgets[-1])], [budgets[-1]]]))
    y = np.array([emax[ok & (dmax <= b)].min() for b in bs])
    ax.step(bs * 1e12, y * 1e15, where="post", lw=1.5, color=c, ls=ls, label=g)
    i = np.nanargmin(np.where(ok, dmax, np.nan))
    ax.scatter([dmax[i] * 1e12], [emax[i] * 1e15], s=14, color=c, zorder=5)
    ax.annotate(f"fastest: {dmax[i] * 1e12:.0f} ps", (dmax[i] * 1e12, emax[i] * 1e15), xytext=(-3, 5),
                textcoords="offset points", fontsize=6.3, color=c, ha="right", va="bottom")
ax.set_xscale("log"), ax.set_yscale("log"), ax.set_ylim(90, 700), ax.set_xlim(90, 2600)
plots.plain_log(ax, xticks=(100, 200, 500, 1000, 2000), yticks=(100, 200, 300, 500))
ax.set_xlabel("delay budget (ps)"), ax.set_ylabel("lowest energy that works (fJ)")
ax.legend(loc="upper right", frameon=False)
save(fig, "fig_price.pdf")

# ---------------------------------------------------------------- wall model
rows = list(csv.DictReader(open(WALL_CSV)))
for r in rows:
    for k in r:
        try:
            r[k] = float(r[k])
        except ValueError:
            pass
key = lambda r: (r["design"], r["vid"])  # noqa: E731
Q = {key(r): 0.5 * (r["qp"] + r["qn"]) for r in rows if r["source"] == "I0"}
Tb = {key(r): r["t_int"] for r in rows if r["source"] == "R1k"}
imb = [r for r in rows if r["rp"] > r["rn"]]
for r in imb:
    r["Q"], r["T"], r["dR"], r["ok"] = Q[key(r)], Tb[key(r)], r["rp"] - r["rn"], r["vod_end"] > 0
k = 0.69  # fitted by scripts/10_wall_model.py on the user's data
acc = np.mean([(r["vid"] * r["T"] > k * r["Q"] * r["dR"]) == r["ok"] for r in imb])
print(f"wall model agreement {acc:.4f} over {len(imb)}")
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.25), constrained_layout=True)
ax = axes[0]
for fr, mk, c, lab in (("robust", "o", C1, "robust front"), ("fixed", "s", C2, "balanced-source front")):
    rr = [r for r in imb if r["front"].startswith(fr)]
    ax.scatter([r["Q"] * r["dR"] * 1e12 for r in rr], [-r["area"] * 1e12 for r in rr], s=8, marker=mk, color=c,
               label=lab, linewidths=0)
lim = [0.3, 150]
ax.plot(lim, lim, color=INK, lw=0.7, ls="--")
ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlim(lim), ax.set_ylim(0.3, 40)
plots.plain_log(ax, xticks=(1, 2, 5, 10, 20, 50, 100), yticks=(0.5, 1, 2, 5, 10, 20))
ax.set_xlabel("predicted area $Q\\,\\Delta R$ (mV$\\cdot$ns)")
ax.set_ylabel("measured area (mV$\\cdot$ns)")
ax.set_title("(a) Area law", loc="left")
ax.legend(loc="upper left", frameon=False)
ax = axes[1]
x = np.array([k * r["Q"] * r["dR"] / (r["vid"] * r["T"]) for r in imb])
ok = np.array([r["ok"] for r in imb])
y = np.array([r["vid"] * 1e3 for r in imb]) * np.exp(np.random.default_rng(0).normal(0, 0.06, len(imb)))
ax.scatter(x[ok], y[ok], s=8, marker="o", color=C3, label="decided correctly", linewidths=0)
ax.scatter(x[~ok], y[~ok], s=10, marker="x", color=C2, label="decided wrongly", linewidths=0.8)
ax.axvline(1, color=INK, lw=0.7, ls="--")
ax.set_xscale("log"), ax.set_yscale("log")
plots.plain_log(ax, xticks=(0.1, 1, 10, 100), yticks=(2, 5, 10, 20))
ax.set_xlabel("$k\\,Q\\,\\Delta R\\,/\\,(v_\\mathrm{id}\\,T_\\mathrm{int})$")
ax.set_ylabel("$v_\\mathrm{id}$ (mV, jittered)")
ax.set_title("(b) Decision rule", loc="left")
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, ncol=1, borderaxespad=0, handletextpad=0.3)
save(fig, "fig_wall.pdf")
ISF_CURVES, ISF_K = "results/isf/isf_curves.csv", "results/isf/isf_k.csv"
if os.path.exists(ISF_CURVES) and os.path.exists(ISF_K):
    cases = list(csv.DictReader(open(ISF_K)))
    for r in cases:
        for f in ("vid", "dr", "k_isf", "Q", "T_int"):
            r[f] = float(r[f])
        for f in ("pred_fit", "correct"):
            r[f] = r[f] == "True"
    t10 = {r["design"]: r["T_int"] for r in cases if abs(r["vid"] - 0.01) < 1e-9}
    curves = list(csv.DictReader(open(ISF_CURVES)))
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.35), constrained_layout=True)
    ax = axes[0]
    for d in sorted({r["design"] for r in curves}, key=int):
        rr = [r for r in curves if r["design"] == d]
        rob = rr[0]["front"] == "robust"
        T = t10[d]
        ax.plot([float(r["tau_s"]) / T for r in rr], [float(r["g_per_s"]) * T for r in rr], lw=0.9,
                color=C1 if rob else C2, alpha=0.85)
    ax.set_xlim(-0.2, 3.0), ax.set_ylim(-0.1, 3.2)
    ax.set_xlabel("$t\\,/\\,T_\\mathrm{int}$ (10 mV)")
    ax.set_ylabel("$g\\,T_\\mathrm{int}$")
    ax.set_title("(a) ISF", loc="left")
    ax = axes[1]
    band = [r for r in cases if 0.5 <= r["vid"] * r["T_int"] / (0.69 * r["Q"] * r["dr"]) <= 2]
    rng = np.random.default_rng(0)
    for r in band:                                   # one jitter per case, shared by its marker and its ring
        r["x"] = r["vid"] * 1e3 * np.exp(rng.normal(0, 0.07))
    for fr, mk, c in (("robust", "o", C1), ("fixed", "s", C2)):
        rr = [r for r in band if r["front"].startswith(fr)]
        ax.scatter([r["x"] for r in rr], [r["k_isf"] for r in rr], s=7, marker=mk, color=c, linewidths=0, zorder=3)
    fs = [r for r in band if r["pred_fit"] and not r["correct"]]
    ax.scatter([r["x"] for r in fs], [r["k_isf"] for r in fs], s=26, facecolors="none",
               edgecolors=INK, linewidths=0.6, zorder=4)
    ax.axhline(0.69, color=INK, lw=0.7, ls="--")
    ax.axhline(0.9, color=INK, lw=0.7, ls=":")
    for yv, lab in ((0.69, "0.69"), (0.9, "0.9")):
        ax.annotate(lab, (1.0, yv), xycoords=("axes fraction", "data"), xytext=(2, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=6.2, color=INK, annotation_clip=False)
    ax.set_xscale("log"), ax.set_xlim(1.5, 30), ax.set_ylim(0.2, 1.4)
    plots.plain_log(ax, y=False, xticks=(2, 5, 10, 20))
    ax.set_xlabel("$v_\\mathrm{id}$ (mV)")
    ax.set_ylabel("$k_\\mathrm{ISF}$")
    ax.set_title("(b) $k$ near the boundary", loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C1, lw=0.9, marker="o", ms=3, mew=0, label="robust front"),
               Line2D([], [], color=C2, lw=0.9, marker="s", ms=3, mew=0, label="balanced-source front"),
               Line2D([], [], ls="none", marker="o", ms=5, mfc="none", mec=INK, mew=0.6,
                      label="false-safe with $k$ = 0.69")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, handlelength=1.4,
               columnspacing=0.8, handletextpad=0.4)
    save(fig, "fig_isf.pdf")
    print(f"ISF figure: {len(band)} near-boundary cases, {len(fs)} false-safe with k = 0.69")
else:
    print("(no results/isf: Fig. 5 skipped; run scripts/15_isf_k.py)")
