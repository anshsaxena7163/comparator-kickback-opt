"""A circuit-level fix for comparison: clock-coupled kickback cancellation.

Sizing (the rest of this project) fights source-imbalance kickback by lengthening
the integration time T_int. The charge-area model, vid*T_int > k*Q*dR, says the
other way is to shrink the injected charge Q. This script tries the classic
circuit fix for that, in the spirit of Lei et al. (2013): a small capacitor Cc
from the comparator's clock to each input. When the clock rises it pushes charge
INTO the inputs, opposing the charge the falling tail node pulls OUT of them
through the input pair's gate capacitance. With the right Cc the net injected
charge Q is close to zero, so by the model even a fast comparator should survive
imbalance.

Steps
  1. for each design, measure the net injected charge Q against Cc with an ideal
     source (the same measurement as scripts/10_wall_model.py); Q falls by about
     VDD*Cc, so the Cc that nulls it is found by interpolation;
  2. scan Cc in 0.1 fF steps around that value at the typical corner, testing
     the decision with balanced, 2:1, 5:1, SAR 5:1 and the REVERSE 1:5 source.
     Too little Cc fails the usual imbalance; too much reverses the net charge
     and fails the reverse one. The scan runs from 0 to 1.5 times the
     charge-nulling Cc, because the working window need not contain it. The Cc range that passes all of them is the
     design's "window"; its centre is used next;
  3. test the design with the centre Cc at every source, at all five corners and
     three temperatures, at +/-10 mV and +/-1 mV.

Zero net charge alone is not enough: the cancelling charge arrives at the clock
edge and the tail's charge later, so a residual, time-shaped disturbance remains,
and faster comparators tolerate less of it (narrower window).

Cc is an ideal capacitor (a layout would use a MIM or MOS capacitor, which also
varies with process; the corner run shows how sensitive the match is).

Usage
    python scripts/12_cancellation.py --out results/cancel
    python scripts/12_cancellation.py --out results/cancel --corners tt      (quick)
"""
import argparse
import csv
import dataclasses
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from kbopt import netlist  # noqa: E402
from kbopt.cli import add_common, make_tb  # noqa: E402
from kbopt.config import BASELINE, SOURCES, SOURCES_BEYOND, Source  # noqa: E402
from kbopt.evaluate import WAVE_COLS  # noqa: E402
from kbopt.metrics import first_crossing, integrate, measure  # noqa: E402
from kbopt.sim import SimError, run_testbench  # noqa: E402

DESIGNS = {
    "hand": dict(BASELINE),
    "ed_fastest": dict(w_in=13.61, l_in=0.15, w_tail=18.61, l_tail=0.15, w_ln=2.5, w_lp=0.86, w_rso=0.62, w_rsi=0.60),
    "ed_lowE": dict(w_in=5.96, l_in=0.21, w_tail=0.76, l_tail=0.15, w_ln=0.57, w_lp=0.53, w_rso=0.45, w_rsi=0.43),
}


def with_cancel(cc_f):
    """comparator_lines with a capacitor cc_f (farads) from clk to each input."""
    orig = netlist.comparator_lines

    def lines(k, w, tb):
        out = orig(k, w, tb)
        if cc_f > 0:
            out += [f"Ccp_{k} clk_{k} inp_{k} {cc_f:.6g}", f"Ccn_{k} clk_{k} inn_{k} {cc_f:.6g}"]
        return out
    return lines


def simulate(w, cc_f, sources, tb):
    orig = netlist.comparator_lines
    netlist.comparator_lines = with_cancel(cc_f)
    try:
        deck, files = netlist.build_deck(dict(w), sources, tb)
    finally:
        netlist.comparator_lines = orig
    return run_testbench(deck, files, WAVE_COLS, tb)


def net_charge(w, cc_f, tb):
    """Net charge pulled from the inputs (as in script 10), ideal source; also T_int with 1 kOhm."""
    srcs = [Source("I0", "ideal", 0), Source("R1k", "res", 1e3)]
    W = simulate(w, cc_f, srcs, tb)
    out = []
    for wv in W:
        t = wv["time"]
        t_clk = first_crossing(t, wv["clk"], tb.vdd / 2, tb.t_meas - tb.guard, tb.t_fall)
        vod = wv["outp"] - wv["outn"]
        t_reg = first_crossing(t, np.abs(vod), 0.05 * tb.vdd, t_clk, tb.t_fall)
        if not math.isfinite(t_reg):
            t_reg = tb.t_fall
        t0 = t_clk - tb.t_edge
        q = 0.5 * (integrate(t, -wv["isp"], t0, t_reg) + integrate(t, -wv["isn"], t0, t_reg))
        out.append((q, t_reg - t_clk))
    return out[0][0], out[1][1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--designs", default=",".join(DESIGNS))
    ap.add_argument("--corners", default="tt,ss,ff,sf,fs")
    ap.add_argument("--temps", default="-40,27,125")
    ap.add_argument("--vids", default="0.01,-0.01,0.001,-0.001")
    ap.add_argument("--verbose", action="store_true", help="print every step of the Cc scan")
    a = ap.parse_args()
    base = make_tb(a)
    os.makedirs(a.out, exist_ok=True)
    sources = list(SOURCES) + list(SOURCES_BEYOND)

    # 1: net charge against Cc; 2: decision window
    tb10 = dataclasses.replace(base, vid=0.01)
    by = {x.name: x for x in sources}
    win_src = [by[n] for n in ("R1k", "Rp2k_n1k", "Rp5k_n1k", "Rp1k_n5k", "SAR_p5k")]
    matched = {}
    print("1. NET INJECTED CHARGE AND THE WORKING WINDOW OF Cc (tt, 27 degC, +10 mV)")
    for name in a.designs.split(","):
        w = DESIGNS[name]
        q0, t0 = net_charge(w, 0, tb10)
        q4, _ = net_charge(w, 4e-15, tb10)
        slope = (q4 - q0) / 4e-15
        c_null = -q0 / slope
        print(f"  {name:11s} Q = {q0 * 1e15:.2f} fC without Cc, {slope * 1e15 / 1e15:.2f} fC per fF; "
              f"nulled at Cc = {c_null * 1e15:.2f} fF; T_int {t0 * 1e12:.0f} ps", flush=True)
        ok_cc = []
        for cc in np.round(np.arange(0.1, 1.5 * c_null * 1e15 + 0.05, 0.1), 2):
            try:
                M = [measure(x, tb10) for x in simulate(w, cc * 1e-15, win_src, tb10)]
            except (SimError, ValueError):
                continue
            st = "".join("W" if m["vod_end"] < tb10.vod_ok_frac * tb10.vdd else
                         ("s" if m["delay"] > tb10.max_delay else ".") for m in M)
            if st == "." * len(M):
                ok_cc.append(cc)
            if a.verbose:
                print(f"      Cc {cc:4.1f} fF  {st}   (1k, 2:1, 5:1, 1:5 reverse, SAR 5:1)", flush=True)
        if ok_cc:
            matched[name] = round(float(np.median(ok_cc)), 2)
            print(f"    window {min(ok_cc):.1f}-{max(ok_cc):.1f} fF ({len(ok_cc)} steps of 0.1 fF); centre {matched[name]} fF")
        else:
            print("    no Cc passes every source at 0.1 fF resolution: cancellation cannot be matched for this design")

    # 3: test
    rows = []
    corners = a.corners.split(",")
    temps = [float(x) for x in a.temps.split(",")]
    vids = [float(x) for x in a.vids.split(",")]
    print("\n2. TEST WITH THE MATCHED Cc (and without, for reference)")
    for name in [n for n in a.designs.split(",") if n in matched]:
        w = DESIGNS[name]
        for cc in (0, matched[name]):
            for corner in corners:
                for temp in temps:
                    if corner != "tt" and cc == 0:
                        continue       # the uncancelled designs are already known to fail at tt
                    for vid in vids:
                        tb = dataclasses.replace(base, corner=corner, temp_c=temp, vid=vid)
                        try:
                            W = simulate(w, cc * 1e-15, sources, tb)
                            M = [measure(x, tb) for x in W]
                        except (SimError, ValueError) as exc:
                            print(f"  {name} Cc={cc} {corner} {temp:g} {vid*1e3:g} mV: failed ({str(exc)[:60]})")
                            continue
                        for src, m in zip(sources, M):
                            wrong = not (m["vod_end"] >= 0)      # the kick flipped the sign (or no result)
                            slow = (not wrong) and not (m["vod_end"] >= tb.vod_ok_frac * tb.vdd and m["delay"] <= tb.max_delay)
                            rows.append(dict(design=name, cc_fF=cc, corner=corner, temp_c=temp, vid=vid,
                                             source=src.name, wrong=int(wrong), slow=int(slow),
                                             delay=m["delay"], energy=m["energy"], kb_dm_pk=m["kb_dm_pk"]))
            print(f"  {name} Cc={cc} fF done", flush=True)

    path = os.path.join(a.out, "cancellation.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    imbalanced = {"Rp2k_n1k", "Rp5k_n1k", "SAR_p5k", "Rp1k_n5k"}
    beyond = {"Rp10k_n1k", "SAR_p10k"}
    print("\n3. SUMMARY: imbalanced sources at BOTH input polarities (cancellation can fail either way)")
    print(f"  {'design':11s} {'Cc':>5s} {'corners':>8s} {'|vid|':>6s} {'E@1k (fJ)':>9s} {'t_d@1k':>8s}"
          f" {'imbalanced: wrong/slow/n':>25s} {'10:1: wrong/n':>14s}")
    for name in [n for n in a.designs.split(",") if n in matched]:
        for cc in (0, matched[name]):
            for mag in sorted({abs(v) for v in vids}, reverse=True):
                for scope in (("tt",), tuple(corners)):
                    if cc == 0 and scope != ("tt",):
                        continue
                    if scope == ("tt",):
                        rs = [r for r in rows if r["design"] == name and r["cc_fF"] == cc and r["corner"] == "tt"
                              and r["temp_c"] == 27 and abs(r["vid"]) == mag]
                    else:
                        rs = [r for r in rows if r["design"] == name and r["cc_fF"] == cc and abs(r["vid"]) == mag]
                    if not rs:
                        continue
                    h = [r for r in rs if r["source"] in imbalanced]
                    b = [r for r in rs if r["source"] in beyond]
                    ref = [r for r in rs if r["source"] == "R1k" and r["vid"] > 0 and r["corner"] == "tt" and r["temp_c"] == 27]
                    e = ref[0]["energy"] * 1e15 if ref else float("nan")
                    d = ref[0]["delay"] * 1e12 if ref else float("nan")
                    print(f"  {name:11s} {cc:5.2f}f {'tt' if scope == ('tt',) else 'all':>8s} {mag*1e3:5g}m {e:9.1f} {d:7.0f}p"
                          f" {sum(r['wrong'] for r in h):>9d}/{sum(r['slow'] for r in h)}/{len(h):<4d}"
                          f" {sum(r['wrong'] for r in b):>10d}/{len(b)}")
    print(f"\nall rows -> {path}")


if __name__ == "__main__":
    main()
