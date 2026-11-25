"""Simulate the comparator of the taped-out JKU SKY130 SAR ADC with the paper's sources.

The JKU comparator (github.com/iic-jku/SKY130_SAR-ADC1, xschem/adc_comp_circuit.sch)
is NOT a StrongARM. It is a two-stage dynamic comparator:

  stage 1  LVT input pair (8/0.15, nf=4) on a clocked tail (4/0.15, nf=8); its
           drains 'on'/'op' are precharged to VDD by clocked PMOS (2/0.15) and
           loaded by a MOS varactor each (sky130 cap_var_lvt, 18.4 x 3.9 um), the
           "noise decoupling" cells.
  stage 2  'op'/'on' drive series PMOS (4/0.15) into a latch made of
           cross-coupled PMOS (4/0.15) and NMOS (2/0.15); its outputs bp/bn are
           reset to ground by NMOS (2/0.15) driven by nclk, then buffered.

The netlist below is copied from the repository (dummies included). It is wired
into the same testbench, sources and measurements as every other design:
  p, q, tail of the measurement  <-  on, op, in_stage_net1 of the JKU circuit
  outp, outn                     <-  VDD - outn_jku, VDD - outp_jku (ideal B-sources),
so that the outputs reset high and keep the sign convention; the B-sources draw
no current and do not load the circuit. nclk comes from a JKU adc_inverter
driven by clk, so its energy is included in the supply current.

Variants, to see which feature matters:
  jku           as taped out
  jku_nocap     without the varactors on op/on
  jku_svt       standard-VT input pair instead of LVT
  jku_svt_nocap both changes

Usage:
    python scripts/11_jku_comparator.py --out results/jku
    python scripts/11_jku_comparator.py --out results/jku --sources beyond
    python scripts/11_jku_comparator.py --out results/jku_ff --corner ff --temp -40
    python scripts/11_jku_comparator.py --out results/jku --wall      (test the charge-area
        model on the JKU circuit with k = 0.69 fitted on the StrongARM designs)
"""
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import argparse  # noqa: E402
import dataclasses  # noqa: E402

from kbopt import netlist  # noqa: E402
from kbopt.cli import add_common, make_tb, pick_sources  # noqa: E402
from kbopt.config import BASELINE, SOURCES_BEYOND  # noqa: E402
import math  # noqa: E402
import numpy as np  # noqa: E402
from kbopt.config import Source  # noqa: E402
from kbopt.metrics import first_crossing, integrate, measure  # noqa: E402
from kbopt.sim import SimError, run_testbench  # noqa: E402
from kbopt.evaluate import WAVE_COLS  # noqa: E402

GEOM = ("ad='int((nf+1)/2) * W/nf * 0.29' as='int((nf+2)/2) * W/nf * 0.29' "
        "pd='2*int((nf+1)/2) * (W/nf + 0.29)' ps='2*int((nf+2)/2) * (W/nf + 0.29)' "
        "nrd='0.29 / W' nrs='0.29 / W' sa=0 sb=0 sd=0 mult=1 m=1")

SUBCKTS = f"""
.subckt jku_comp_buffer VDD VSS in out
XM5 buf_mid in VSS VSS sky130_fd_pr__nfet_01v8 L=0.15 W=0.5 nf=1 {GEOM}
XM1 buf_mid in VDD VDD sky130_fd_pr__pfet_01v8 L=0.15 W=1 nf=1 {GEOM}
XM2 out buf_mid VDD VDD sky130_fd_pr__pfet_01v8 L=0.15 W=2 nf=2 {GEOM}
XM6 out buf_mid VSS VSS sky130_fd_pr__nfet_01v8 L=0.15 W=1 nf=2 {GEOM}
.ends
.subckt jku_inverter VDD VSS in out
XM2 out in VDD VDD sky130_fd_pr__pfet_01v8 L=0.15 W=0.84 nf=2 {GEOM}
XM1 out in VSS VSS sky130_fd_pr__nfet_01v8 L=0.15 W=0.42 nf=1 {GEOM}
.ends
"""

# (name, d, g, s, b, model, W, L, nf) - from adc_comp_circuit, VPWR->vdd, VGND->0
CORE = [
    ("M3", "on", "inp", "tail", "0", "IN", 8, 0.15, 4),
    ("M4", "op", "inn", "tail", "0", "IN", 8, 0.15, 4),
    ("M5", "tail", "clk", "0", "0", "nfet_01v8", 4, 0.15, 8),
    ("M6", "net2", "bp", "vdd", "vdd", "pfet_01v8", 4, 0.15, 2),
    ("M7", "net3", "bn", "vdd", "vdd", "pfet_01v8", 4, 0.15, 2),
    ("M8", "bn", "op", "net2", "vdd", "pfet_01v8", 4, 0.15, 2),
    ("M9", "bp", "on", "net3", "vdd", "pfet_01v8", 4, 0.15, 2),
    ("M10", "bn", "bp", "0", "0", "nfet_01v8", 2, 0.15, 1),
    ("M11", "bn", "nclk", "0", "0", "nfet_01v8", 2, 0.15, 1),
    ("M12", "bp", "nclk", "0", "0", "nfet_01v8", 2, 0.15, 1),
    ("M13", "bp", "bn", "0", "0", "nfet_01v8", 2, 0.15, 1),
    ("M2", "op", "clk", "vdd", "vdd", "pfet_01v8", 2, 0.15, 4),
    ("M1", "on", "clk", "vdd", "vdd", "pfet_01v8", 2, 0.15, 4),
    # dummies (drain = source), kept because they add capacitance
    ("M4D", "tail", "inn", "tail", "0", "IN", 2, 0.15, 1),
    ("M3D", "tail", "inp", "tail", "0", "IN", 2, 0.15, 1),
    ("M5D2", "tail", "clk", "tail", "0", "nfet_01v8", 0.5, 0.15, 1),
    ("M5D1", "tail", "clk", "tail", "0", "nfet_01v8", 0.5, 0.15, 1),
    ("M2D", "vdd", "clk", "vdd", "vdd", "pfet_01v8", 0.5, 0.15, 1),
    ("M1D", "vdd", "clk", "vdd", "vdd", "pfet_01v8", 0.5, 0.15, 1),
    ("M8D", "net2", "op", "net2", "vdd", "pfet_01v8", 2, 0.15, 1),
    ("M9D", "net3", "on", "net3", "vdd", "pfet_01v8", 2, 0.15, 1),
    ("M6D", "net2", "bp", "net2", "vdd", "pfet_01v8", 2, 0.15, 1),
    ("M7D", "net3", "bn", "net3", "vdd", "pfet_01v8", 2, 0.15, 1),
    ("M12D", "0", "0", "0", "0", "nfet_01v8", 2, 0.15, 1),
    ("M11D", "0", "0", "0", "0", "nfet_01v8", 2, 0.15, 1),
]
# internal node -> testbench node (p/q/tail are what the measurement reads)
RENAME = {"on": "p", "op": "q", "tail": "tail", "inp": "inp", "inn": "inn", "clk": "clk",
          "vdd": "vdd", "nclk": "jnclk", "bp": "jbp", "bn": "jbn", "net2": "jn2", "net3": "jn3",
          "0": "0"}

VARIANTS = {
    "jku":           dict(lvt=True, cap=True),
    "jku_nocap":     dict(lvt=True, cap=False),
    "jku_svt":       dict(lvt=False, cap=True),
    "jku_svt_nocap": dict(lvt=False, cap=False),
}


def jku_lines(k, lvt, cap, vdd):
    s = f"_{k}"
    n = lambda x: x if x == "0" else RENAME[x] + s  # noqa: E731
    out = []
    for name, d, g, src, b, model, w, l, nf in CORE:
        if model == "IN":
            model = "nfet_01v8_lvt" if lvt else "nfet_01v8"
        out.append(f"X{name}{s} {n(d)} {n(g)} {n(src)} {n(b)} sky130_fd_pr__{model} "
                   f"L={l} W={w} nf={nf} {GEOM}")
    if cap:   # the decoupling cells: only the varactor is connected (MIM shorted to ground)
        out += [f"XCV1{s} {n('on')} 0 0 sky130_fd_pr__cap_var_lvt W=18.4 L=3.9 m=1",
                f"XCV2{s} {n('op')} 0 0 sky130_fd_pr__cap_var_lvt W=18.4 L=3.9 m=1"]
    out += [f"XINV{s} vdd{s} 0 clk{s} jnclk{s} jku_inverter",
            f"XB1{s} vdd{s} 0 jbp{s} jop{s} jku_comp_buffer",
            f"XB2{s} vdd{s} 0 jbn{s} jon{s} jku_comp_buffer",
            f"Bop{s} outp{s} 0 V={vdd} - v(jon{s})",
            f"Bon{s} outn{s} 0 V={vdd} - v(jop{s})"]
    return out


def deck_for(opt, sources, tb):
    orig = netlist.comparator_lines
    netlist.comparator_lines = lambda k, w, t: jku_lines(k, opt["lvt"], opt["cap"], t.vdd)
    try:
        deck, files = netlist.build_deck(dict(BASELINE), sources, tb)
    finally:
        netlist.comparator_lines = orig
    return deck.replace(".option temp", SUBCKTS.strip() + "\n.option temp", 1), files


def wall(a):
    """Same measurements as scripts/10_wall_model.py, for the JKU variants."""
    base = with_rshunt(make_tb(a))
    r0 = 1e3
    srcs = [Source("I0", "ideal", 0), Source("R1k", "res", r0)] + \
        [Source(f"Rp{int(r0 + d)}_n1k", "res", r0 + d, rs_n=r0) for d in (500, 1000, 2000, 4000, 6000)]
    rows = []
    for var in a.variants.split(","):
        for vid in (0.002, 0.005, 0.01, 0.02):
            tb = dataclasses.replace(base, vid=vid)
            deck, files = deck_for(VARIANTS[var], srcs, tb)
            W, M, used = run_with_fallback(deck, files, tb)
            if W is None:
                print(f"  {var} vid {vid*1e3:g} mV: simulation failed, skipped ({M})")
                continue
            if used:
                print(f"  {var} vid {vid*1e3:g} mV: converged with fallback solver settings ({used})")
            for s, w, m in zip(srcs, W, M):
                t = w["time"]
                t_clk = first_crossing(t, w["clk"], tb.vdd / 2, tb.t_meas - tb.guard, tb.t_fall)
                vod = w["outp"] - w["outn"]
                t_reg = first_crossing(t, np.abs(vod), 0.05 * tb.vdd, t_clk, tb.t_fall)
                if not math.isfinite(t_reg):
                    t_reg = tb.t_fall
                t0 = t_clk - tb.t_edge
                rows.append(dict(variant=var, vid=vid, source=s.name, rp=s.rs, rn=s.r_neg,
                                 vod_end=m["vod_end"], delay=m["delay"], t_int=t_reg - t_clk,
                                 q=0.5 * (integrate(t, -w["isp"], t0, t_reg) + integrate(t, -w["isn"], t0, t_reg)),
                                 area=integrate(t, w["vid"] - vid, t0, t_reg)))
            print(f"  {var} vid {vid*1e3:g} mV done", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "jku_wall.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\n{'variant':14s} {'Q (fC)':>7s} {'T_int':>8s} {'area/(Q dR)':>12s} {'rule, k=%.2f' % a.k:>13s} {'cases':>6s}")
    allc = []
    for var in a.variants.split(","):
        rv = [r for r in rows if r["variant"] == var]
        Q = {r["vid"]: r["q"] for r in rv if r["source"] == "I0"}
        T = {r["vid"]: r["t_int"] for r in rv if r["source"] == "R1k"}
        imb = [r for r in rv if r["rp"] > r["rn"] and r["vid"] in Q and r["vid"] in T]
        if not imb:
            continue
        ratio = np.median([-r["area"] / (Q[r["vid"]] * (r["rp"] - r["rn"])) for r in imb])
        agree = [(r["vid"] * T[r["vid"]] > a.k * Q[r["vid"]] * (r["rp"] - r["rn"])) == (r["vod_end"] > 0) for r in imb]
        allc += agree
        print(f"{var:14s} {np.median(list(Q.values()))*1e15:7.2f} {np.median(list(T.values()))*1e12:6.0f}ps "
              f"{ratio:12.3f} {np.mean(agree):12.1%} {len(agree):6d}")
    print(f"all variants: rule agrees in {np.mean(allc):.1%} of {len(allc)} cases "
          f"({np.mean([r['vod_end'] > 0 for r in rows if r['rp'] > r['rn']]):.0%} of them decide correctly)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--vids", default="0.010,0.001")
    ap.add_argument("--wall", action="store_true", help="charge-area model test instead of the pass/fail table")
    ap.add_argument("--k", type=float, default=0.69, help="model constant fitted on the StrongARM designs (script 10)")
    a = ap.parse_args()
    if a.wall:
        return wall(a)
    return table(a)


def with_rshunt(tb):
    """The varactor model's internal node can stall the solver ("timestep too small").
    A 1e12-ohm resistor from every node to ground (ngspice rshunt) removes that; it is
    far too large to change the circuit, which was checked against decks that converge
    without it."""
    return dataclasses.replace(tb, spice_opts=(tb.spice_opts + " rshunt=1e12").strip())


FALLBACKS = ("method=gear", "method=gear maxord=2")


def run_with_fallback(deck, files, tb):
    """Run a deck; if the solver stalls, retry with Gear integration (more damped).
    Gear and the default trapezoidal method give the same results on these decks
    to within 0.1 % (checked on every deck that converges with both)."""
    err = ""
    for extra in ("",) + FALLBACKS:
        t = tb if not extra else dataclasses.replace(tb, spice_opts=tb.spice_opts + " " + extra)
        d = deck if not extra else deck.replace(f".option {tb.spice_opts}", f".option {t.spice_opts}", 1)
        try:
            W = run_testbench(d, files, WAVE_COLS, t)
            return W, [measure(w, t) for w in W], extra
        except (SimError, ValueError) as exc:
            err = str(exc)[:80]
    return None, err, None


def table(a):
    tb0 = with_rshunt(make_tb(a))
    sources = list(pick_sources(a)) + ([] if a.sources == "beyond" else list(SOURCES_BEYOND))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for var in a.variants.split(","):
        opt = VARIANTS[var]
        for vid in [float(v) for v in a.vids.split(",")]:
            tb = dataclasses.replace(tb0, vid=vid)
            orig = netlist.comparator_lines
            netlist.comparator_lines = lambda k, w, t, o=opt: jku_lines(k, o["lvt"], o["cap"], t.vdd)
            try:
                deck, files = netlist.build_deck(dict(BASELINE), sources, tb)
            finally:
                netlist.comparator_lines = orig
            deck = deck.replace(".option temp", SUBCKTS.strip() + "\n.option temp", 1)
            try:
                waves = run_testbench(deck, files, WAVE_COLS, tb)
            except SimError as e:
                print(f"{var} vid={vid*1e3:g} mV: simulation failed\n{e}")
                continue
            print(f"\n{var}  ({'LVT' if opt['lvt'] else 'standard-VT'} input pair, "
                  f"{'with' if opt['cap'] else 'no'} varactors)  vid = {vid*1e3:g} mV, "
                  f"{tb.corner}, {tb.temp_c:g} degC")
            for src, wv in zip(sources, waves):
                m = measure(wv, tb)
                ok = m["vod_end"] >= tb.vod_ok_frac * tb.vdd and m["delay"] <= tb.max_delay and \
                    m["vrst_min"] >= tb.vrst_ok_frac * tb.vdd
                status = "ok" if ok else ("WRONG" if m["vod_end"] < tb.vod_ok_frac * tb.vdd else "slow/no reset")
                print(f"  {src.name:10s} {status:13s} delay {m['delay']*1e12:7.0f} ps  energy "
                      f"{m['energy']*1e15:6.1f} fJ  kick peak {m['kb_dm_pk']*1e3:6.1f} mV  "
                      f"at decision {m['kb_dm_dec']*1e3:6.2f} mV")
                rows.append(dict(variant=var, vid=vid, corner=tb.corner, temp_c=tb.temp_c,
                                 source=src.name, status=status, **m))
    path = os.path.join(a.out, "jku_comparator.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nall rows -> {path}")


if __name__ == "__main__":
    main()
