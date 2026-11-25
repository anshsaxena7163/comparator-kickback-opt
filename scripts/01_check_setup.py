#!/usr/bin/env python3
"""
01_check_setup.py - is everything installed, and does the testbench behave?

Run this first, and again whenever you change config.py.

    python scripts/01_check_setup.py                 # real thing: ngspice + SKY130
    python scripts/01_check_setup.py --tech generic  # ngspice only, placeholder devices
    python scripts/01_check_setup.py --backend toy   # no simulator at all

It checks, in order:
  1. Python packages
  2. ngspice can be started
  3. the PDK model library exists
  4. single transistors simulate at the widths the optimiser may ask for
     (SKY130 models are "binned": some widths simply have no model)
  5. the comparator testbench runs with the BASELINE sizing and the numbers
     look like a working comparator
"""
import _path  # noqa: F401
import argparse
import math
import os
import re
import shutil
import subprocess
import sys

from kbopt.cli import add_common, eng, make_tb, pick_sources
from kbopt.config import BASELINE, VARS
from kbopt.evaluate import Evaluator
from kbopt.netlist import device_check_deck
from kbopt.sim import SimError, run_deck

OK, BAD, WARN = "[ ok ]", "[FAIL]", "[warn]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    a = ap.parse_args()
    tb, sources = make_tb(a), pick_sources(a)
    fails = 0

    print("1. Python packages")
    for mod in ("numpy", "pandas", "matplotlib", "scipy"):
        try:
            m = __import__(mod)
            print(f"   {OK} {mod} {m.__version__}")
        except ImportError:
            need = "needed" if mod != "scipy" else "optional (model fit in 03_sensitivity.py)"
            print(f"   {BAD if mod != 'scipy' else WARN} {mod} missing - {need}")
            fails += mod != "scipy"

    if a.backend == "toy":
        print("\n2-4. skipped (toy backend: no simulator involved)")
    else:
        print("\n2. ngspice")
        exe = shutil.which(tb.ngspice)
        if not exe:
            print(f"   {BAD} cannot find {tb.ngspice!r}. Install ngspice, or set the NGSPICE "
                  f"environment variable to the executable (on Windows: ngspice_con.exe).")
            return 1
        try:
            ver = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30)
            line = next((ln.strip() for ln in (ver.stdout + ver.stderr).splitlines() if "ngspice" in ln.lower()), "?")
            print(f"   {OK} {exe}\n        {line}")
            num = re.search(r"ngspice-(\d+)", line)
            if num and int(num.group(1)) < 34:
                print(f"   {WARN} the ngspice project asks for version 34 or newer with the SkyWater PDK")
        except Exception as exc:  # noqa: BLE001
            print(f"   {WARN} found {exe} but could not read its version ({exc})")

        print("\n3. model library")
        if tb.tech == "sky130":
            if os.path.exists(tb.pdk_lib):
                print(f"   {OK} {tb.pdk_lib}  (corner {tb.corner})")
            else:
                print(f"   {BAD} not found: {tb.pdk_lib}\n"
                      f"        Set PDK_ROOT, or pass --pdk-lib /path/to/sky130.lib.spice")
                return 1
        else:
            print(f"   {WARN} --tech generic: placeholder level-1 devices. Fine for testing the flow, useless for results.")

        print("\n4. single transistors (drain current with the device fully on)")
        wvars = [v for v in VARS if v.name.startswith("w_")]
        lo = min(v.lo for v in wvars)
        widths = sorted({lo, 0.5, 0.65, 1.0, 1.5, 2.0, 3.0, 4.0, tb.wf_max, 2 * tb.wf_max, max(v.hi for v in wvars)})
        print(f"   {'W [um]':>8} {'NMOS':>14} {'PMOS':>14}")
        for w in widths:
            cells = []
            for kind in ("n", "p"):
                try:
                    wd, log = run_deck(device_check_deck(kind, w, tb), tb)
                    shutil.rmtree(wd, ignore_errors=True)
                    m = re.search(r"vd#branch\s*=\s*([-+0-9.eE]+)", log)
                    cur = abs(float(m.group(1))) if m else float("nan")
                    if math.isfinite(cur) and cur > 1e-6:
                        cells.append(f"{cur / w * 1e6:8.0f} uA/um")
                    else:
                        cells.append("     NO MODEL?")
                        fails += 1
                except SimError as exc:
                    cells.append("        FAILED")
                    fails += 1
                    print(f"        {exc}")
            print(f"   {w:8.2f} {cells[0]:>14} {cells[1]:>14}")
        print("   Expect a few hundred uA/um for NMOS and roughly a third of that for PMOS, about the\n"
              "   same on every row. A row that says NO MODEL means that width (per finger) falls\n"
              "   outside the PDK's model bins: change the bounds in config.VARS or TB.wf_max.")

        print("\n   lengths (NMOS, W = 4 um): current should fall roughly as 1/L")
        lvars = [v for v in VARS if v.name.startswith("l_")]
        lens = sorted({0.15, 0.25, 0.5, 1.0, 2.0} | {v.lo for v in lvars} | {v.hi for v in lvars})
        prev = None
        for L in lens:
            try:
                wd, log = run_deck(device_check_deck("n", 4.0, tb, L), tb)
                shutil.rmtree(wd, ignore_errors=True)
                m = re.search(r"vd#branch\s*=\s*([-+0-9.eE]+)", log)
                cur = abs(float(m.group(1))) if m else float("nan")
            except SimError as exc:
                cur = float("nan")
                print(f"        {exc}")
            ok = math.isfinite(cur) and cur > 1e-7
            fails += not ok
            note = "" if ok else "   NO MODEL? change the l_ bounds in config.VARS"
            print(f"   L = {L:5.2f} um   {cur * 1e6:9.1f} uA{note}")

    print("\n5. comparator testbench, BASELINE sizing")
    print("   " + ", ".join(f"{k}={v:g}" for k, v in BASELINE.items()) + " um")
    ev = Evaluator(tb, sources, backend=a.backend)
    res = ev.evaluate(BASELINE)
    if not res.ok:
        print(f"   {BAD} simulation failed:\n        {res.err}")
        return 1
    flipped = 0
    print(f"   {'source':<8} {'energy':>9} {'delay':>9} {'kick DM pk':>11} {'in LSB':>7} {'kick CM pk':>11} "
          f"{'residue':>9} {'decided':>8} {'reset':>6}")
    for s in sources:
        m = res.per_source[s.name]
        dec = m["vod_end"] >= tb.vod_ok_frac * tb.vdd and math.isfinite(m["delay"]) and m["delay"] <= tb.max_delay
        rst = m["vrst_min"] >= tb.vrst_ok_frac * tb.vdd
        balanced = s.r_neg == s.rs
        if balanced:
            fails += (not dec) + (not rst)   # a balanced source must work: a real setup problem
        else:
            fails += not rst
            flipped += not dec               # imbalance flipping the decision is the effect under study
        print(f"   {s.name:<8} {eng(m['energy'], 'J'):>9} {eng(m['delay'], 's'):>9} {eng(m['kb_dm_pk'], 'V'):>11} "
              f"{m['kb_dm_pk'] / tb.lsb:7.2f} {eng(m['kb_cm_pk'], 'V'):>11} {eng(m['kb_res'], 'V'):>9} "
              f"{'yes' if dec else 'NO':>8} {'yes' if rst else 'NO':>6}")
        if m["kb_pre"] > 0.1 * max(m["kb_dm_pk"], 1e-12):
            print(f"   {WARN} {s.name}: the input had not settled before the measured clock edge "
                  f"({eng(m['kb_pre'], 'V')} left over). This source is too slow for a "
                  f"{eng(1 / tb.period, 'Hz')} clock; say so in the paper or lower the clock rate.")
    if flipped:
        print(f"   NOTE: {flipped} unbalanced source(s) made the comparator decide wrongly. That is not a\n"
              f"   setup fault: it is the clock kickback this study is about (Yuan 2025). It is not counted below.")
    print(f"   (LSB = {eng(tb.lsb, 'V')}: {tb.adc_bits}-bit converter, {tb.adc_vfs:g} V differential range)")
    print("\n   What a healthy result looks like: energy of tens to hundreds of fJ, delay of roughly\n"
          "   0.1-1 ns, 'decided' and 'reset' yes for the balanced sources, and kickback that grows with source\n"
          "   resistance and shrinks with source capacitance. Now LOOK at the waveforms:\n"
          "       python scripts/02_baseline.py")
    print("\nRESULT:", "all checks passed" if not fails else f"{fails} problem(s) - fix these before optimising")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
