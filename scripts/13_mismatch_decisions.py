"""Monte Carlo of decision correctness with transistor mismatch, under source imbalance.

Script 09 measures each design's offset. This one asks the question that matters
for imbalance: with mismatch switched on (every transistor gets its own random
variation from the PDK's "tt_mm" section), how often does each design decide
WRONGLY at a fixed input, with a balanced source and with imbalanced ones?

With offset sigma near 7 mV and a 10 mV input, some wrong decisions happen even
with a balanced source; that rate is the reference. The imbalance adds a
systematic error on top (and Cgs mismatch can add a little even when balanced),
so the interesting number is how much the wrong-decision rate rises from the
balanced source to 2:1, 5:1 and SAR 5:1, for robust and conventional designs.

Each deck holds --copies comparator copies on one source, each with independent
mismatch; --decks decks with different seeds give copies x decks samples per
design and source. Decisions use the same rule as everywhere else (wrong = the
output ends with the wrong sign; slow = right sign but not at 90% of VDD within
2.5 ns).

Usage
    python scripts/13_mismatch_decisions.py --out results/mm_dec                       (200 samples)
    python scripts/13_mismatch_decisions.py --out results/mm_dec --decks 5 --copies 20 (100, quicker)
"""
import argparse
import csv
import dataclasses
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from kbopt import netlist  # noqa: E402
from kbopt.cli import add_common, make_tb  # noqa: E402
from kbopt.config import SOURCES  # noqa: E402
from kbopt.evaluate import WAVE_COLS  # noqa: E402
from kbopt.metrics import measure  # noqa: E402
from kbopt.sim import SimError, run_testbench  # noqa: E402

DESIGNS = {
    "robust_A": dict(w_in=2.45, l_in=0.50, w_tail=0.43, l_tail=0.65, w_ln=0.52, w_lp=0.76, w_rso=0.45, w_rsi=0.44),
    "robust_B": dict(w_in=2.96, l_in=0.41, w_tail=0.45, l_tail=0.77, w_ln=0.62, w_lp=0.83, w_rso=0.50, w_rsi=1.04),
    "robust_C": dict(w_in=2.04, l_in=0.59, w_tail=0.43, l_tail=0.91, w_ln=0.77, w_lp=1.02, w_rso=0.54, w_rsi=0.47),
    "fast_bal": dict(w_in=6.17, l_in=0.21, w_tail=2.4, l_tail=0.15, w_ln=1.46, w_lp=0.5, w_rso=0.54, w_rsi=0.48),
}
SRC_NAMES = ["R1k", "Rp2k_n1k", "Rp5k_n1k", "SAR_p5k", "Rp1k_n5k"]


def wilson(k, n, z=1.96):
    """95% confidence interval of a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--designs", default=",".join(DESIGNS))
    ap.add_argument("--copies", type=int, default=20)
    ap.add_argument("--decks", type=int, default=10)
    ap.add_argument("--mm-corner", default="tt_mm")
    a = ap.parse_args()
    base = make_tb(a)
    tb = dataclasses.replace(base, corner=a.mm_corner, tmax=max(base.tmax, 5e-12))
    src_by = {s.name: s for s in SOURCES}
    names = a.designs.split(",")
    jobs = [(d, s, seed) for d in names for s in SRC_NAMES for seed in range(1, a.decks + 1)]
    print(f"{len(names)} designs x {len(SRC_NAMES)} sources x {a.decks} decks x {a.copies} copies "
          f"= {a.decks * a.copies} samples per design and source; vid = {tb.vid * 1e3:g} mV; section {a.mm_corner}")

    def run(job):
        d, s, seed = job
        deck, files = netlist.build_deck(DESIGNS[d], [src_by[s]] * a.copies, tb)
        deck = deck.replace(".option temp", f".option seed={1000 * names.index(d) + 100 * SRC_NAMES.index(s) + seed}\n.option temp", 1)
        try:
            W = run_testbench(deck, files, WAVE_COLS, tb)
            return job, [measure(w, tb) for w in W], ""
        except (SimError, ValueError) as exc:
            return job, [], str(exc)[:120]

    rows, errors = [], []
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        for k, (job, ms, err) in enumerate(pool.map(run, jobs), 1):
            if err:
                errors.append(f"{job}: {err}")
            for c, m in enumerate(ms):
                wrong = not (m["vod_end"] >= 0)      # the kick flipped the sign (or no result)
                slow = (not wrong) and not (m["vod_end"] >= tb.vod_ok_frac * tb.vdd and m["delay"] <= tb.max_delay)
                rows.append(dict(design=job[0], source=job[1], seed=job[2], copy=c, wrong=int(wrong),
                                 slow=int(slow), vod_end=m["vod_end"], delay=m["delay"]))
            print(f"\r  {k}/{len(jobs)} decks", end="", flush=True)
    print()
    for e in errors:
        print("  failed:", e)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "mismatch_decisions.csv")
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    print(f"\nWRONG DECISIONS with mismatch, vid = {tb.vid * 1e3:+g} mV  (rate, 95% CI; slow decisions in brackets)")
    print(f"  {'design':10s}" + "".join(f"{s:>22s}" for s in SRC_NAMES))
    for d in names:
        line = f"  {d:10s}"
        for s in SRC_NAMES:
            r = [x for x in rows if x["design"] == d and x["source"] == s]
            k, n, sl = sum(x["wrong"] for x in r), len(r), sum(x["slow"] for x in r)
            lo, hi = wilson(k, n)
            line += f"   {k / n if n else float('nan'):5.1%} ({lo:4.0%}-{hi:3.0%}) [{sl}]"
        print(line)
    print("  (Rp1k_n5k is the helpful polarity at a positive input.)")
    print(f"\nall rows -> {path}")


if __name__ == "__main__":
    main()
