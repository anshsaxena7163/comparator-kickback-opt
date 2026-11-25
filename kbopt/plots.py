"""
plots.py - one look for every figure.

Colour is used for one job per figure:
  * source impedance is an ORDER (small -> large), so resistive sources share
    one blue ramp, light to dark, and capacitive sources one orange ramp.
    Line style and marker repeat the distinction (solid/circle vs dashed/
    square), so the figures still read in greyscale print.
  * optimisers / experiment types are IDENTITIES: fixed colours in a fixed
    order, each with its own marker.
The ramps and the first four identity colours were checked with a
colour-blindness / contrast validator; if you change them, re-check.
"""
from __future__ import annotations

import os
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")                      # write files, never open a window
import matplotlib.pyplot as plt            # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_hex  # noqa: E402

from .config import Source                 # noqa: E402

INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
IDENT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]      # fixed order, never cycled
IDENT_MARK = ["o", "s", "^", "D"]
RES_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]   # light -> dark = low -> high Rs
CAP_RAMP = ["#ee9a72", "#d35322", "#8a3510"]              # light -> dark = large -> small Cs (worse)
SEQ = LinearSegmentedColormap.from_list("kb_blue", ["#b7d3f6", "#3987e5", "#0d366b"])


def setup() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 5.5,
        "legend.frameon": False,
    })


def _ramp(anchors: Sequence[str], n: int):
    if n == len(anchors):
        return list(anchors)
    cmap = LinearSegmentedColormap.from_list("r", list(anchors))
    if n == 1:
        return [to_hex(cmap(0.6))]
    return [to_hex(cmap(i / (n - 1))) for i in range(n)]


def _si(x: float, unit: str) -> str:
    for scale, pre in ((1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"), (1e-12, "p"), (1e-15, "f")):
        if abs(x) >= scale * 0.9999:
            return f"{x / scale:g} {pre}{unit}"
    return f"{x:g} {unit}"


def source_label(s: Source) -> str:
    if s.kind == "ideal":
        return "ideal source"
    if s.kind == "res":
        if s.rs_n is not None and s.rs_n != s.rs:
            return f"Rs = {_si(s.rs, 'Ω')} (+) / {_si(s.rs_n, 'Ω')} (−)"
        return f"Rs = {_si(s.rs, 'Ω')}"
    if s.kind == "sar":
        return f"SAR {_si(s.c, 'F')}: {_si(s.rs, 'Ω')} (+) / {_si(s.r_neg, 'Ω')} (−)"
    return f"held on {_si(s.c, 'F')}"


def short_label(s: Source) -> str:
    """Compact tick label: 1k, 5k/1k, SAR 10k/1k, C 50f."""
    def k(r):
        return _si(r, "").replace(" ", "")
    if s.kind == "res":
        return k(s.rs) if s.r_neg == s.rs else f"{k(s.rs)}/{k(s.r_neg)}"
    if s.kind == "sar":
        return f"SAR {k(s.rs)}/{k(s.r_neg)}"
    if s.kind == "cap":
        return f"C {_si(s.c, '').replace(' ', '')}"
    return "ideal"


def _imbalance(s: Source) -> float:
    """Signed log-imbalance: > 0 when the larger resistance is on the + input."""
    import math
    return math.log(max(s.rs, 1e-3) / max(s.r_neg, 1e-3))


def order_sources(sources: Sequence[Source]):
    """Resistive by imbalance (balanced first, harmful ascending, then helpful),
    then SAR by imbalance, then held capacitors, then symmetric level sweep."""
    def key(s):
        if s.kind == "res":
            im = _imbalance(s)
            return (0, 0 if im >= 0 else 1, abs(im), s.rs)
        if s.kind == "sar":
            return (1, 0, _imbalance(s), s.c)
        return (2, 0, -s.c, s.rs)
    return sorted(sources, key=key)


def source_styles(sources: Sequence[Source]) -> Dict[str, dict]:
    """name -> matplotlib keyword arguments (color, linestyle, marker, label).
    Resistive sources: blue ramp, light = balanced, dark = most imbalanced.
    SAR / held-capacitor sources: orange ramp, dashed, square markers."""
    srcs = order_sources([s for s in sources if s.kind != "ideal"])
    res = [s for s in srcs if s.kind == "res"]
    other = [s for s in srcs if s.kind != "res"]
    out = {}
    for s, c in zip(res, _ramp(RES_RAMP, len(res)) if res else []):
        out[s.name] = dict(color=c, linestyle="-", marker="o", label=source_label(s))
    for s, c in zip(other, _ramp(CAP_RAMP, len(other)) if other else []):
        out[s.name] = dict(color=c, linestyle="--", marker="s", label=source_label(s))
    for s in sources:
        if s.kind == "ideal":
            out[s.name] = dict(color=MUTED, linestyle=":", marker="x", label=source_label(s))
    return out


def finish(fig, path: str, backend: str = "ngspice") -> str:
    """Save the figure. Anything produced by the toy model is stamped so that
    it cannot be mistaken for a result."""
    if backend == "toy":
        fig.text(0.5, 0.5, "TOY MODEL\nnot a result", ha="center", va="center", fontsize=34,
                 color="#d03b3b", alpha=0.16, rotation=25, weight="bold", zorder=100)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def plain_log(ax, x: bool = True, y: bool = True, xticks=None, yticks=None) -> None:
    """Log axes with ordinary numbers on the ticks (0.5, 1, 2, 5 ...) instead of
    powers of ten, and no labels on the minor ticks."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    for on, axis, ticks, lim, setlim in ((x, ax.xaxis, xticks, ax.get_xlim(), ax.set_xlim),
                                         (y, ax.yaxis, yticks, ax.get_ylim(), ax.set_ylim)):
        if not on:
            continue
        if ticks is not None:
            inside = [t for t in ticks if lim[0] <= t <= lim[1]]
            if inside:
                axis.set_ticks(inside)
                setlim(lim)                      # setting ticks must not stretch the axis
        axis.set_major_formatter(fmt)
        axis.set_minor_formatter(NullFormatter())


NICE = tuple(m * 10.0 ** e for e in range(-4, 5) for m in (1, 2, 5))


def plain_colorbar(cb, ticks=NICE) -> None:
    """Ordinary numbers on a logarithmic colour bar."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    lo, hi = cb.mappable.norm.vmin, cb.mappable.norm.vmax
    inside = [t for t in ticks if lo <= t <= hi]
    if len(inside) < 2:
        inside = [lo, hi]
    cb.set_ticks(inside)
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 100 else f"{v:g}"))
    cb.ax.yaxis.set_minor_formatter(NullFormatter())
