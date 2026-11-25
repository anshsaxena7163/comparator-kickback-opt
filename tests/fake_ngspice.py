#!/usr/bin/env python3
"""
fake_ngspice.py - a stand-in for ngspice, used ONLY by tests/test_all.py.

It reads a deck written by kbopt/netlist.py and writes waveform files in the
wrdata format, with made-up but exactly known behaviour:

    delay (clock 50 % -> |outp - outn| = VDD/2)   = 100 ps + 20 ps * (w_in / 8)
    supply energy  = VDD * 1 mA * 100 ps, drawn during the reset phase
    clock energy   = VDD * 0.5 mA * (rise time), drawn on the rising edge
                     (the same again on the falling edge must NOT be counted)
    kickback       A = 1e-6 V/Ohm * Rs          (resistive source)
                   A = 1e-16 C / C_hold         (capacitive source)
                   differential bump of height A, 0.1 A left over until the next edge
                   common-mode bump of height 2 A
    input currents   +/- 10 uA times the same bump shape (made up)

So the tests can check that the measurement code recovers these numbers.
It simulates nothing.
"""
import re
import sys

import numpy as np


def main() -> int:
    if "--version" in sys.argv:
        print("ngspice-99 (fake, for kbopt tests)")
        return 0
    deck_path = sys.argv[-1]
    log_path = sys.argv[sys.argv.index("-o") + 1] if "-o" in sys.argv else None
    text = open(deck_path).read()
    lines = text.splitlines()
    log = ["fake ngspice run"]
    if lines[0].startswith("* device check"):
        log.append("vd#branch = -1.000000e-03")
    else:
        w_in = float(re.search(r"w_in=([0-9.eE+-]+)", lines[0]).group(1))
        m = re.search(r"^tran (\S+) (\S+)", text, re.M)
        tstep, tstop = float(m.group(1)), float(m.group(2))
        t = np.arange(0.0, tstop + tstep / 2, tstep)
        copies = re.findall(r"^\* ---- copy (\d+): source (\S+) \((\w+), rs=([0-9.eE+-]+)(?: rs_n=\S+)?(?: c=([0-9.eE+-]+))?\)", text, re.M)
        for k, name, kind, rs, c in copies:
            pm = re.search(rf"^Vclk_{k} \S+ 0 PULSE\(0 (\S+) (\S+) (\S+) (\S+) (\S+) (\S+)\)", text, re.M)
            vdd, td, tr, tf, pw, per = (float(x) for x in pm.groups())
            vp = float(re.search(rf"^Vsp_{k} \S+ 0 DC (\S+)", text, re.M).group(1))
            vn = float(re.search(rf"^Vsn_{k} \S+ 0 DC (\S+)", text, re.M).group(1))
            vid, vcm = vp - vn, 0.5 * (vp + vn)
            amp = {"res": 1e-6 * float(rs), "ideal": 0.0}.get(kind, 1e-16 / float(c or 1))
            delay = 100e-12 + 20e-12 * w_in / 8.0
            # time since the start of the latest rising edge, on the integer sample grid
            # (plain floating-point mod would put some samples on the wrong side of an edge)
            k_t, k_td, k_per = np.round(t / tstep), round(td / tstep), round(per / tstep)
            ph = np.mod(k_t - k_td, k_per) * tstep
            started = k_t >= k_td
            clk = np.where(~started, 0.0, np.interp(ph, [0, tr, tr + pw, tr + pw + tf, per], [0, vdd, vdd, 0, 0]))
            t50 = tr / 2
            lose = np.interp(ph, [0, t50 + delay - 50e-12, t50 + delay + 50e-12, tr + pw, tr + pw + 200e-12, per],
                             [vdd, vdd, 0, 0, vdd, vdd])
            lose = np.where(started, lose, vdd)
            outp, outn = (np.full_like(t, vdd), lose) if vid >= 0 else (lose, np.full_like(t, vdd))
            fall = tr + pw
            ivdd = np.where(started & (ph >= fall + 0.3e-9) & (ph < fall + 0.4e-9), -1e-3, 0.0)
            iclk = np.where(started & (ph < tr), -0.5e-3, 0.0) + np.where(started & (ph >= fall + 4e-12) & (ph < fall + tf), 0.5e-3, 0.0)
            bump = np.interp(ph, [0, t50, t50 + 100e-12, t50 + 300e-12, per - 60e-12, per - 59e-12, per],
                             [0.1, 0.1, 1.0, 0.1, 0.1, 0.1, 0.1])
            bump = np.where(started, bump, 0.0) * amp
            shape = bump / amp if amp > 0 else np.where(started, np.interp(ph, [0, t50, t50 + 100e-12, t50 + 300e-12, per],
                                                                         [0.1, 0.1, 1.0, 0.1, 0.1]), 0.0)
            z = np.zeros_like(t)
            cols = [clk, vid + bump, vcm - 2 * bump, outp, outn, ivdd, iclk, z, z, z,
                    1e-5 * shape, -1e-5 * shape]
            fname = re.search(rf"^wrdata (\S+) v\(clk_{k}\)", text, re.M).group(1)
            with open(fname, "w") as fh:
                fh.write("time " + " ".join(f"v{i}" for i in range(len(cols))) + "\n")
                np.savetxt(fh, np.column_stack([t] + cols), fmt="%.10e")
        log.append(f"wrote {len(copies)} waveform files")
    if log_path:
        open(log_path, "w").write("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


if __name__ == "__main__":
    sys.exit(main())
