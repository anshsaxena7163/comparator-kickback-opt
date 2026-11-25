"""
netlist.py - writes the ngspice deck (the "testbench") for one candidate sizing.

The trick that makes the whole study affordable
-----------------------------------------------
Loading the SKY130 model library is the slow part of every ngspice run. So one
deck contains ONE COPY OF THE COMPARATOR PER SOURCE CONDITION, all simulated in
the same transient run. Copy k has its own supply, clock and input sources (so
its energy can be measured separately) and every node name ends in _k.

Circuit: StrongARM latch, NMOS input pair
-----------------------------------------
    device  drain  gate  source  role
    M0      tail   clk   gnd     clocked tail switch            (w_tail, l_tail)
    M1      p      inp   tail    input pair                     (w_in, l_in)
    M2      q      inn   tail    input pair                     (w_in, l_in)
    M3      outn   outp  p       cross-coupled NMOS             (w_ln)
    M4      outp   outn  q       cross-coupled NMOS             (w_ln)
    M5      outn   outp  vdd     cross-coupled PMOS             (w_lp)
    M6      outp   outn  vdd     cross-coupled PMOS             (w_lp)
    M7, M8  outn / outp  <- vdd  reset switches, gate = clk     (w_rso)
    M9, M10 p / q        <- vdd  reset switches, gate = clk     (w_rsi)

clk low  = reset: all four nodes p, q, outp, outn are pulled to VDD.
clk high = evaluate: with inp > inn, node p falls first, so outn goes to 0 and
           outp returns to VDD. The sign of (outp - outn) equals the sign of
           (inp - inn).

Two kinds of kickback (Yuan, IEEE OJCAS 2025)
---------------------------------------------
clock kickback   when the clock rises, M0 pulls the tail node down; it couples
                 to both inputs through Cgs of M1/M2. Common-mode, unless the
                 two inputs see different source impedances.
output kickback  during regeneration P/Q and the outputs swing rail to rail;
                 couples through Cgd. Differential.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

from .config import TB, Source, VAR_NAMES

# Names of the waveform columns written for each source condition, in order.
# isp, isn: current of the ideal source on each input (ngspice sign convention:
# positive INTO the source's + terminal, i.e. the comparator is pulling current
# OUT of the input when the value is positive).
WAVE_COLS = ["clk", "vid", "vcm", "outp", "outn", "ivdd", "iclk", "p", "q", "tail", "isp", "isn"]


def snap(w: float, grid: float) -> float:
    """Round a width to the layout grid (never below one grid step)."""
    return max(grid, round(w / grid) * grid)


def _g(x: float) -> str:
    return f"{x:.6g}"


def mos(name: str, d: str, g: str, s: str, b: str, kind: str, w: float, tb: TB,
        l: float = None) -> str:
    """One transistor instance line. `w` is the TOTAL width and `l` the length,
    both in micrometres (l=None: the default length for that device type)."""
    if l is None:
        l = tb.l_n if kind == "n" else tb.l_p
    l = snap(l, tb.w_grid)
    w = snap(w, tb.w_grid)
    nf = max(1, math.ceil(w / tb.wf_max - 1e-9))   # number of fingers
    wf = w / nf                                    # width of one finger
    # Source/drain diffusion area and perimeter. Before layout these are only
    # estimates; the formulas are the ones the xschem SKY130 symbols emit
    # (0.29 um = diffusion extension, shared diffusions between fingers).
    ad = int((nf + 1) / 2) * wf * 0.29
    as_ = int((nf + 2) / 2) * wf * 0.29
    pd = 2 * int((nf + 1) / 2) * (wf + 0.29)
    ps = 2 * int((nf + 2) / 2) * (wf + 0.29)
    if tb.tech == "sky130":
        model = tb.nmos if kind == "n" else tb.pmos
        # SKY130 devices are subcircuits (hence the X) and take W, L in um.
        return (f"X{name} {d} {g} {s} {b} {model} L={_g(l)} W={_g(w)} nf={nf} "
                f"ad={ad:.4g} as={as_:.4g} pd={pd:.4g} ps={ps:.4g} "
                f"nrd={0.29 / w:.4g} nrs={0.29 / w:.4g} sa=0 sb=0 sd=0 mult=1 m=1")
    if tb.tech == "generic":
        model = "nch" if kind == "n" else "pch"
        return (f"M{name} {d} {g} {s} {b} {model} W={_g(w)}u L={_g(l)}u "
                f"AD={ad:.4g}p AS={as_:.4g}p PD={pd:.4g}u PS={ps:.4g}u")
    raise ValueError(f"unknown tech {tb.tech!r}")


GENERIC_MODELS = """\
* Level-1 placeholder devices. They only exist so that you can debug the FLOW
* (deck -> ngspice -> waveforms -> metrics) before the PDK is installed.
* Never report numbers obtained with them.
.model nch nmos level=1 vto=0.45 kp=250u gamma=0.4 phi=0.8 lambda=0.15 tox=4.1n
+ cgso=0.25n cgdo=0.25n cj=1.0m cjsw=0.2n mj=0.4 mjsw=0.3 pb=0.8
.model pch pmos level=1 vto=-0.45 kp=90u gamma=0.4 phi=0.8 lambda=0.2 tox=4.1n
+ cgso=0.25n cgdo=0.25n cj=1.0m cjsw=0.2n mj=0.4 mjsw=0.3 pb=0.8
"""


def header_lines(tb: TB) -> List[str]:
    out = []
    if tb.tech == "sky130":
        lib = tb.pdk_lib.replace("\\", "/")
        out.append(f'.lib "{lib}" {tb.corner}')
    else:
        out.append(GENERIC_MODELS.rstrip("\n"))
    out.extend(tb.extra_lines)
    out.append(f".option temp={_g(tb.temp_c)}")
    if tb.spice_opts:
        out.append(f".option {tb.spice_opts}")
    return out


def comparator_lines(k: int, w: Dict[str, float], tb: TB) -> List[str]:
    """The eleven transistors of copy k, plus its output loads."""
    s = f"_{k}"
    n = lambda node: node + s          # noqa: E731  (node name of this copy)
    vdd, clk = n("vdd"), n("clk")
    return [
        mos("M0" + s, n("tail"), clk, "0", "0", "n", w["w_tail"], tb, w["l_tail"]),
        mos("M1" + s, n("p"), n("inp"), n("tail"), "0", "n", w["w_in"], tb, w["l_in"]),
        mos("M2" + s, n("q"), n("inn"), n("tail"), "0", "n", w["w_in"], tb, w["l_in"]),
        mos("M3" + s, n("outn"), n("outp"), n("p"), "0", "n", w["w_ln"], tb),
        mos("M4" + s, n("outp"), n("outn"), n("q"), "0", "n", w["w_ln"], tb),
        mos("M5" + s, n("outn"), n("outp"), vdd, vdd, "p", w["w_lp"], tb),
        mos("M6" + s, n("outp"), n("outn"), vdd, vdd, "p", w["w_lp"], tb),
        mos("M7" + s, n("outn"), clk, vdd, vdd, "p", w["w_rso"], tb),
        mos("M8" + s, n("outp"), clk, vdd, vdd, "p", w["w_rso"], tb),
        mos("M9" + s, n("p"), clk, vdd, vdd, "p", w["w_rsi"], tb),
        mos("M10" + s, n("q"), clk, vdd, vdd, "p", w["w_rsi"], tb),
        f"Clp{s} {n('outp')} 0 {_g(tb.c_load)}",
        f"Cln{s} {n('outn')} 0 {_g(tb.c_load)}",
    ]


def stimulus_lines(k: int, src: Source, tb: TB) -> List[str]:
    """Supply, clock and the input source network of copy k."""
    s = f"_{k}"
    T, tr = tb.period, tb.t_edge
    out = [
        f"Vdd{s} vdd{s} 0 DC {_g(tb.vdd)}",
        # PULSE(low high delay rise fall width period): clock is low (reset)
        # for the first half of every period and high (evaluate) for the second.
        f"Vclk{s} clk{s} 0 PULSE(0 {_g(tb.vdd)} {_g(T / 2)} {_g(tr)} {_g(tr)} {_g(T / 2 - tr)} {_g(T)})",
        f"Vsp{s} sp{s} 0 DC {_g(tb.vcm + tb.vid / 2)}",
        f"Vsn{s} sn{s} 0 DC {_g(tb.vcm - tb.vid / 2)}",
    ]
    if src.kind == "ideal":
        # zero-ohm sources: tie the source nodes straight to the inputs
        out += [f"Rsp{s} sp{s} inp{s} 1e-3", f"Rsn{s} sn{s} inn{s} 1e-3"]
    elif src.kind == "res":
        out += [f"Rsp{s} sp{s} inp{s} {_g(src.rs)}",
                f"Rsn{s} sn{s} inn{s} {_g(src.r_neg)}"]
        if src.c > 0:
            out += [f"Cgp{s} inp{s} 0 {_g(src.c)}",
                    f"Cgn{s} inn{s} 0 {_g(src.c)}"]
    elif src.kind in ("cap", "sar"):
        if src.c <= 0:
            raise ValueError(f"source {src.name}: a '{src.kind}' source needs c > 0")
        th = tb.t_hold
        out += [
            # Ideal sampling switch: closed (tracking) until t_hold, open (holding) afterwards.
            # It is ideal on purpose: no charge injection of its own, so that
            # everything seen on the held node comes from the comparator.
            f"Vsamp{s} samp{s} 0 PWL(0 {_g(tb.vdd)} {_g(th)} {_g(tb.vdd)} {_g(th + 20e-12)} 0)",
            # sampling-switch on-resistance: rs for a plain held capacitor; for a
            # SAR array rs is the DAC switch, so the sampling switch gets 100 ohm
            f".model swh{s} sw(vt={_g(tb.vdd / 2)} vh={_g(tb.vdd / 10)} "
            f"ron={_g(src.rs if src.kind == 'cap' else 100.0)} roff=1e13)",
            f"Ssp{s} sp{s} inp{s} samp{s} 0 swh{s} ON",
            f"Ssn{s} sn{s} inn{s} samp{s} 0 swh{s} ON",
        ]
        if src.kind == "cap":
            out += [f"Cgp{s} inp{s} 0 {_g(src.c)}",
                    f"Cgn{s} inn{s} 0 {_g(src.c)}"]
        else:
            # top plate = comparator input; bottom plate to the reference
            # (ground here) through the DAC switch resistance of that side
            out += [f"Cgp{s} inp{s} bp{s} {_g(src.c)}",
                    f"Cgn{s} inn{s} bn{s} {_g(src.c)}",
                    f"Rbp{s} bp{s} 0 {_g(src.rs)}",
                    f"Rbn{s} bn{s} 0 {_g(src.r_neg)}"]
    else:
        raise ValueError(f"source {src.name}: unknown kind {src.kind!r}")
    return out


def wave_file(k: int) -> str:
    return f"wave_{k}.txt"           # keep file names lower-case (old ngspice lower-cases paths)


def control_lines(n_src: int, tb: TB) -> List[str]:
    out = [".control",
           "set noaskquit",
           "set wr_singlescale",     # one time column instead of one per vector
           "set wr_vecnames",        # header line with the vector names
           "option numdgt=10",       # digits written by wrdata
           f"tran {_g(tb.tmax)} {_g(tb.t_stop)} 0 {_g(tb.tmax)}"]
    for k in range(n_src):
        s = f"_{k}"
        out += [
            # The differences are formed inside ngspice, in double precision,
            # so that microvolt-level disturbances survive the text file.
            f"let vidm{s} = v(inp{s}) - v(inn{s})",
            f"let vicm{s} = 0.5*(v(inp{s}) + v(inn{s}))",
            f"wrdata {wave_file(k)} v(clk{s}) vidm{s} vicm{s} v(outp{s}) v(outn{s}) "
            f"vdd{s}#branch vclk{s}#branch v(p{s}) v(q{s}) v(tail{s}) "
            f"vsp{s}#branch vsn{s}#branch",
        ]
    out += ["quit", ".endc"]
    return out


def build_deck(widths: Dict[str, float], sources: Sequence[Source], tb: TB) -> Tuple[str, List[str]]:
    """Return (deck text, list of waveform file names - one per source)."""
    missing = [v for v in VAR_NAMES if v not in widths]
    if missing:
        raise ValueError(f"widths missing {missing}")
    sizes = " ".join(f"{v}={_g(snap(widths[v], tb.w_grid))}" for v in VAR_NAMES)
    lines = [f"* StrongARM kickback testbench (auto-generated by kbopt)  {sizes}"]
    lines += header_lines(tb)
    for k, src in enumerate(sources):
        c = f" c={_g(src.c)}" if src.c else ""
        mis = f" rs_n={_g(src.rs_n)}" if src.rs_n is not None else ""
        lines += ["", f"* ---- copy {k}: source {src.name} ({src.kind}, rs={_g(src.rs)}{mis}{c}) ----"]
        lines += stimulus_lines(k, src, tb)
        lines += comparator_lines(k, widths, tb)
    lines += [""] + control_lines(len(sources), tb) + [".end", ""]
    return "\n".join(lines), [wave_file(k) for k in range(len(sources))]


def device_check_deck(kind: str, w: float, tb: TB, l: float = None) -> str:
    """Tiny deck: one transistor, fully on, print its drain current.
    Used by 01_check_setup.py to find out whether a width is inside the
    PDK's model bins before the optimiser wastes hours on it."""
    lines = [f"* device check {kind} W={_g(w)} L={_g(l if l else 0)}"] + header_lines(tb)
    if kind == "n":
        lines += [f"Vd d 0 DC {_g(tb.vdd)}", f"Vg g 0 DC {_g(tb.vdd)}",
                  mos("M1", "d", "g", "0", "0", "n", w, tb, l)]
    else:
        lines += [f"Vs s 0 DC {_g(tb.vdd)}", "Vd d 0 DC 0", "Vg g 0 DC 0",
                  mos("M1", "d", "g", "s", "s", "p", w, tb, l)]
    lines += [".control", "set noaskquit", "op", "print vd#branch", "quit", ".endc", ".end", ""]
    return "\n".join(lines)
