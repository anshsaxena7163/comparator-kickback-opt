#!/usr/bin/env python3
"""
06_verify.py - stress the designs you intend to put in the paper.

    python scripts/06_verify.py --from-csv results/table_spec_designs.csv
    python scripts/06_verify.py --widths w_in=6,w_tail=4,w_ln=2,w_lp=1,w_rso=0.6,w_rsi=0.6

Everything up to here was simulated at one process corner, one temperature
and one input (+10 mV). A reviewer will ask what happens elsewhere. For each
design this runs every combination of
    corners        tt ss ff sf fs      (--corners)
    temperatures   -40 27 125 degC     (--temps)
    inputs         +10 -10 +1 -1 mV    (--vids)
and reports whether the comparator still decides correctly and resets, and
how far energy, delay and kickback move.

Not covered here: random mismatch (offset). That needs Monte Carlo with the
PDK's mismatch models and is the next thing to add once this runs on your
machine - until then, state the input-pair area and a Pelgrom-type estimate.

Writes verify_all.csv (every row) and prints a summary per design.
"""
import _path  # noqa: F401
import argparse
import csv
import dataclasses
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from kbopt.cli import add_common, eng, make_tb, parse_widths, pick_sources
from kbopt.config import METRIC_KEYS, SOURCES_BEYOND, VAR_NAMES
from kbopt.evaluate import Evaluator


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--widths", action="append", default=[], help="a sizing; may be given several times")
    ap.add_argument("--from-csv", default=None, help="CSV with one column per width (e.g. table_spec_designs.csv, *.final.csv)")
    ap.add_argument("--n", type=int, default=4, help="how many rows to take from --from-csv")
    ap.add_argument("--corners", default="tt,ss,ff,sf,fs")
    ap.add_argument("--temps", default="-40,27,125")
    ap.add_argument("--vids", default="0.010,-0.010,0.001,-0.001", help="differential inputs in volts")
    ap.add_argument("--beyond", action="store_true",
                    help="also test the 'beyond sizing' sources (config.SOURCES_BEYOND); reported separately")
    a = ap.parse_args()
    base_tb, sources = make_tb(a), pick_sources(a)
    beyond_names = set()
    if a.beyond:
        extra = [s for s in SOURCES_BEYOND if s.name not in {x.name for x in sources}]
        sources = sources + extra
        beyond_names = {s.name for s in extra}

    designs = [parse_widths(w) for w in a.widths]
    if a.from_csv:
        seen = set()
        with open(a.from_csv, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    w = {v: float(r[v]) for v in VAR_NAMES}
                except (KeyError, ValueError):
                    continue
                key = tuple(w.values())
                if all(math.isfinite(x) for x in key) and key not in seen:
                    seen.add(key)
                    designs.append(w)
                if len(seen) >= a.n:
                    break
    if not designs:
        raise SystemExit("give --widths and/or --from-csv")

    corners = a.corners.split(",") if a.backend == "ngspice" and a.tech == "sky130" else [base_tb.corner]
    temps = [float(t) for t in a.temps.split(",")]
    vids = [float(v) for v in a.vids.split(",")]
    jobs = [(di, c, t, v) for di in range(len(designs)) for c in corners for t in temps for v in vids]
    print(f"{len(designs)} design(s) x {len(corners)} corner(s) x {len(temps)} temperature(s) x {len(vids)} input(s) "
          f"= {len(jobs)} simulations")

    def run(job):
        di, c, t, v = job
        tb = dataclasses.replace(base_tb, corner=c, temp_c=t, vid=v)
        return job, tb, Evaluator(tb, sources, backend=a.backend).evaluate(designs[di])

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        results = list(pool.map(run, jobs))

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "verify_all.csv")
    table = []
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["design", "corner", "temp_c", "vid", "source", "decided", "reset"] + METRIC_KEYS + VAR_NAMES + ["err"])
        for (di, c, t, v), tb, res in results:
            for s in sources:
                m = res.per_source.get(s.name, {k: float("nan") for k in METRIC_KEYS})
                dec = bool(res.ok and m["vod_end"] >= tb.vod_ok_frac * tb.vdd and math.isfinite(m["delay"])
                           and m["delay"] <= tb.max_delay)
                rst = bool(res.ok and m["vrst_min"] >= tb.vrst_ok_frac * tb.vdd)
                wr.writerow([di, c, t, v, s.name, int(dec), int(rst)] + [repr(float(m[k])) for k in METRIC_KEYS]
                            + [designs[di][k] for k in VAR_NAMES] + [res.err])
                table.append((di, c, t, v, s.name, dec, rst, m))

    for di, w in enumerate(designs):
        allrows = [r for r in table if r[0] == di]
        rows = [r for r in allrows if r[4] not in beyond_names]
        bad = [r for r in rows if not (r[5] and r[6])]
        print(f"\ndesign {di}: " + ", ".join(f"{k}={w[k]:g}" for k in VAR_NAMES))
        print(f"  decided correctly and reset in {len(rows) - len(bad)} of {len(rows)} cases")
        if beyond_names:
            by = [r for r in allrows if r[4] in beyond_names]
            print(f"  beyond-sizing sources ({', '.join(sorted(beyond_names))}): correct in "
                  f"{sum(r[5] and r[6] for r in by)} of {len(by)} cases (reported, not required)")
        for r in bad[:8]:
            print(f"    FAILED: corner {r[1]}, {r[2]:g} degC, vid {r[3] * 1e3:+g} mV, source {r[4]}")
        big = [r for r in rows if abs(r[3]) >= 0.005 and r[5]]
        if big:
            print(f"  at |vid| >= 5 mV, over corners and temperature:")
            d = np.array([r[7]["delay"] for r in big]); e = np.array([r[7]["energy"] for r in big])
            print(f"    delay  {eng(d.min(), 's')} .. {eng(d.max(), 's')}     energy {eng(e.min(), 'J')} .. {eng(e.max(), 'J')}")
            for s in sources:
                k = np.array([r[7]["kb_dm_pk"] for r in big if r[4] == s.name])
                if k.size:
                    print(f"    kickback {s.name:<7} {eng(k.min(), 'V'):>9} .. {eng(k.max(), 'V'):>9}   (x{k.max() / max(k.min(), 1e-30):.2f})")
    print(f"\nall rows -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
