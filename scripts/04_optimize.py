#!/usr/bin/env python3
"""
04_optimize.py - one optimisation run.

    # three objectives, source fixed at 1 kOhm
    python scripts/04_optimize.py --mode fixed:R1k --seed 1

    # "conventional" baseline: energy and delay only
    python scripts/04_optimize.py --mode ed:R1k --seed 1

    # robust: worst-case (normalised) kickback over all sources
    python scripts/04_optimize.py --mode robust --seed 1

    # random search with the same budget (is the optimiser earning its keep?)
    python scripts/04_optimize.py --mode fixed:R1k --algo random --seed 1

Budget = pop x (gens + 1) simulations. Start small (--pop 24 --gens 10) to
time one run on your machine, then scale up. A run can be stopped with Ctrl-C
and restarted with the same command: finished simulations are read back from
the log instead of being repeated.

Writes, in --out:
    <run>.csv          every simulated design at every source (the raw data)
    <run>.final.csv    the final population with its objectives
    <run>.meta.json    all settings, for reproducibility
"""
import _path  # noqa: F401
import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np

from kbopt.cli import add_common, eng, make_tb, pick_sources
from kbopt.config import DEFAULT_KB, REFERENCE_DESIGNS, VAR_NAMES
from kbopt.evaluate import Evaluator, Problem
from kbopt.nsga2 import nsga2, random_search


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common(ap)
    ap.add_argument("--mode", default="robust", help="fixed:<source> | ed:<source> | robust | robust:<a>,<b>,...")
    ap.add_argument("--algo", choices=["nsga2", "random"], default="nsga2")
    ap.add_argument("--kb", default=DEFAULT_KB, help="kickback metric used as the objective")
    ap.add_argument("--pop", type=int, default=48, help="population size")
    ap.add_argument("--gens", type=int, default=40, help="generations after the initial one")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seed-baseline", action="store_true",
                    help="plant the reference designs (hand baseline, Yuan fix literal and scaled) in the first generation "
                         "(say so in the paper if you do)")
    a = ap.parse_args()
    tb, sources = make_tb(a), pick_sources(a)
    run = f"{a.algo}_{a.mode}_{a.kb}_s{a.seed}".replace(":", "-").replace(",", "+")
    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.out, run + ".csv")
    ev = Evaluator(tb, sources, backend=a.backend, log_path=log, workers=a.workers, run_name=run)
    if ev.cache:
        print(f"resuming: {len(ev.cache)} finished simulations read back from {log}")
    prob = Problem(ev, a.mode, a.kb)
    budget = a.pop * (a.gens + 1)
    print(f"run {run}: {a.algo}, objectives {prob.obj_names}, sources {prob.src}")
    print(f"budget {budget} simulations, {a.workers} in parallel, backend {a.backend}")
    if a.backend == "toy":
        print("NOTE: toy backend - this exercises the software. The numbers are not results.")

    t0 = time.time()

    def progress(gen, X, F, CV, rank):
        feas = CV <= 0
        nd = int(np.sum(feas & (rank == 0))) if rank is not None else int(feas.sum())
        el = time.time() - t0
        done = (gen + 1) * a.pop
        eta = el / max(done, 1) * max(budget - done, 0)
        best = F[feas].min(axis=0) if feas.any() else [float("nan")] * F.shape[1]
        cells = [f"E {eng(best[0], 'J')}", f"t {eng(best[1], 's')}"]
        if F.shape[1] > 2:
            cells.append(f"K {best[2]:.3g}" if prob.kind == "robust" else f"K {eng(best[2], 'V')}")
        print(f"  gen {gen:3d}  sims {ev.n_sim:5d}  feasible {int(feas.sum()):3d}/{len(CV)}  front {nd:3d}  "
              f"best: {'  '.join(cells)}  elapsed {el / 60:5.1f} min  left ~{eta / 60:5.1f} min", flush=True)

    try:
        if a.algo == "nsga2":
            init = np.vstack([prob.encode(d) for d in REFERENCE_DESIGNS.values()]) if a.seed_baseline else None
            out = nsga2(prob, prob.n_var, pop=a.pop, gens=a.gens, seed=a.seed, init=init, callback=progress)
        else:
            out = random_search(prob, prob.n_var, budget, seed=a.seed, batch=a.pop, callback=progress)
    except KeyboardInterrupt:
        print(f"\nstopped. {ev.n_sim} new simulations are saved in {log}; run the same command to continue.")
        return 130

    with open(os.path.join(a.out, run + ".final.csv"), "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(VAR_NAMES + prob.obj_names + ["violation", "rank"])
        for x, f, cv, r in zip(out["X"], out["F"], out["CV"], out["rank"]):
            w = ev.snap_widths(prob.decode(x))
            wr.writerow([w[v] for v in VAR_NAMES] + [repr(float(v)) for v in f] + [repr(float(cv)), int(r)])
    meta = {
        "run": run, "algo": a.algo, "mode": a.mode, "kb": a.kb, "pop": a.pop, "gens": a.gens, "seed": a.seed,
        "seed_baseline": a.seed_baseline, "backend": a.backend, "cfg": ev.cfg, "new_simulations": ev.n_sim,
        "minutes": round((time.time() - t0) / 60, 2), "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": platform.python_version(), "numpy": np.__version__,
        "tb": {k: v for k, v in tb.__dict__.items() if k != "extra_lines"},
        "tb_derived": {"max_delay": tb.max_delay, "lsb": tb.lsb},
        "sources": [s.__dict__ for s in sources], "robust_reference": prob.ref,
    }
    meta["tb"].update(meta.pop("tb_derived"))
    with open(os.path.join(a.out, run + ".meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    feas = out["CV"] <= 0
    print(f"done in {(time.time() - t0) / 60:.1f} min: {ev.n_sim} new simulations, "
          f"{int(np.sum(feas & (out['rank'] == 0)))} feasible non-dominated designs in the final set")
    print(f"log -> {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
