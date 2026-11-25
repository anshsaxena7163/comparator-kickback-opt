#!/usr/bin/env python3
"""
test_all.py - checks that need neither ngspice nor the PDK.

    python tests/test_all.py          (or: pytest tests/)

What is covered
    * hypervolume and Pareto filtering against brute force / Monte Carlo
    * NSGA-II on standard benchmark problems with known answers
    * the deck generator's structure
    * the waveform reader (both wrdata layouts)
    * the MEASUREMENT code, end to end, through a stand-in simulator
      (tests/fake_ngspice.py) whose energy, delay and kickback are known exactly
    * caching, logging and resuming
    * that the analysis scores designs exactly as the optimiser does
    * the scripts, run as a user would run them

What is NOT covered - and cannot be without the real tools
    * whether real ngspice accepts the generated deck
    * whether the SKY130 device lines and model names match your PDK install
    * anything about the physics
  scripts/01_check_setup.py is the test for those, on your machine.
"""
import dataclasses
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
HAVE_FAKE = os.name != "nt"
FAKE = ""
if HAVE_FAKE:
    # a small launcher, so the stand-in works even if unzipping dropped its "executable" flag
    FAKE = os.path.join(tempfile.mkdtemp(prefix="kb_fake_"), "ngspice")
    with open(FAKE, "w") as _fh:
        _fh.write(f'#!/bin/sh\nexec "{sys.executable}" "{os.path.join(ROOT, "tests", "fake_ngspice.py")}" "$@"\n')
    os.chmod(FAKE, 0o755)

from kbopt import analysis as an                                    # noqa: E402
from kbopt.config import (ALL_SOURCES, BASELINE, DEFAULT_KB, IDEAL, MIN_IN_AREA, SOURCES, TB, VAR_NAMES,  # noqa: E402
                          VARS, YUAN_FIX)
from kbopt.evaluate import Evaluator, Problem                       # noqa: E402
from kbopt.netlist import build_deck                                # noqa: E402
from kbopt.nsga2 import nsga2, random_search                        # noqa: E402
from kbopt.pareto import hypervolume, nondominated_mask             # noqa: E402
from kbopt.sim import read_wrdata                                   # noqa: E402


def close(a, b, rel):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


# ---------------------------------------------------------------- pareto
def test_hypervolume_known_values():
    assert close(hypervolume([[0.5, 0.5]], [1, 1]), 0.25, 1e-12)
    assert close(hypervolume([[0.2, 0.8], [0.8, 0.2]], [1, 1]), 0.28, 1e-12)
    assert close(hypervolume([[0.5, 0.5, 0.5]], [1, 1, 1]), 0.125, 1e-12)
    assert hypervolume([[2.0, 0.1]], [1, 1]) == 0.0                 # outside the reference box


def test_hypervolume_against_monte_carlo():
    rng = np.random.default_rng(1)
    for m, n, ref in ((2, 40, 1.1), (3, 60, 1.1), (4, 20, 1.0)):
        P = rng.random((n, m))
        S = rng.random((200000, m)) * ref
        mc = np.mean(np.any(np.all(P[None] <= S[:, None], axis=2), axis=1)) * ref ** m
        assert close(hypervolume(P, [ref] * m), mc, 0.01), (m, hypervolume(P, [ref] * m), mc)


def test_nondominated_against_brute_force():
    rng = np.random.default_rng(2)
    for trial in range(100):
        F = rng.integers(0, 5, (rng.integers(1, 30), 3)).astype(float)      # many ties on purpose
        brute = np.array([not np.any(np.all(F <= x, axis=1) & np.any(F < x, axis=1)) for x in F])
        assert np.array_equal(nondominated_mask(F), brute)


# ---------------------------------------------------------------- optimiser
def _zdt1(X, gen):
    f1 = X[:, 0]
    g = 1 + 9 * X[:, 1:].mean(axis=1)
    return np.c_[f1, g * (1 - np.sqrt(f1 / g))], np.zeros(len(X))


def _dtlz2(X, gen):
    g = np.sum((X[:, 2:] - 0.5) ** 2, axis=1)
    a, b = X[:, 0] * np.pi / 2, X[:, 1] * np.pi / 2
    return np.c_[(1 + g) * np.cos(a) * np.cos(b), (1 + g) * np.cos(a) * np.sin(b), (1 + g) * np.sin(a)], np.zeros(len(X))


def _bnh(X, gen):
    x1, x2 = 5 * X[:, 0], 3 * X[:, 1]
    F = np.c_[4 * x1 ** 2 + 4 * x2 ** 2, (x1 - 5) ** 2 + (x2 - 5) ** 2]
    cv = np.clip((x1 - 5) ** 2 + x2 ** 2 - 25, 0, None) + np.clip(7.7 - ((x1 - 8) ** 2 + (x2 + 3) ** 2), 0, None)
    return F, cv


def test_nsga2_two_objectives():
    hv = hypervolume(nsga2(_zdt1, 10, pop=60, gens=120, seed=0)["F"], [1.1, 1.1])
    hv_rand = hypervolume(random_search(_zdt1, 10, 60 * 121, seed=0)["F"], [1.1, 1.1])
    assert hv > 0.85, hv                    # the exact front gives 0.8767
    assert hv > hv_rand + 0.3


def test_nsga2_three_objectives():
    hv = hypervolume(nsga2(_dtlz2, 7, pop=92, gens=100, seed=0)["F"], [1.1] * 3)
    hv_rand = hypervolume(random_search(_dtlz2, 7, 92 * 101, seed=0)["F"], [1.1] * 3)
    assert hv > 0.66, hv                    # the exact front gives 0.8074
    assert hv > hv_rand


def test_nsga2_constraints():
    out = nsga2(_bnh, 2, pop=60, gens=60, seed=0)
    assert np.all(out["CV"] <= 0)           # every survivor is feasible
    assert out["F"][:, 0].min() < 1 and 3.9 < out["F"][:, 1].min() < 4.5      # known ends of the BNH front


def test_nsga2_reproducible():
    a, b = nsga2(_zdt1, 6, pop=20, gens=10, seed=5), nsga2(_zdt1, 6, pop=20, gens=10, seed=5)
    assert np.array_equal(a["X"], b["X"])


# ---------------------------------------------------------------- deck and reader
def test_deck_structure():
    tb = TB()
    deck, files = build_deck(BASELINE, SOURCES, tb)
    assert len(files) == len(SOURCES)
    assert deck.count("sky130_fd_pr__nfet_01v8") == 5 * len(SOURCES)        # M0..M4
    assert deck.count("sky130_fd_pr__pfet_01v8") == 6 * len(SOURCES)        # M5..M10
    assert deck.count("\nSsp_") == sum(s.kind in ("cap", "sar") for s in SOURCES)   # one hold switch per held source
    assert deck.count("\nRbp_") == sum(s.kind == "sar" for s in SOURCES)    # DAC switch resistance per SAR source
    assert deck.count("#branch") == 4 * len(SOURCES)                        # supply, clock, two input currents
    y = build_deck(YUAN_FIX, SOURCES[:1], tb)[0].splitlines()
    assert " L=2 " in next(ln for ln in y if ln.startswith("XM0_0"))       # long tail
    assert " L=0.15 " in next(ln for ln in y if ln.startswith("XM1_0"))
    assert ".lib " in deck and deck.rstrip().endswith(".end")
    wide = dict(BASELINE, w_in=40.0)
    line = next(ln for ln in build_deck(wide, SOURCES[:1], tb)[0].splitlines() if ln.startswith("XM1_0"))
    assert " W=40 " in line and " nf=8 " in line                            # 40 um -> 8 fingers of 5 um
    gen = build_deck(BASELINE, SOURCES[:1], dataclasses.replace(tb, tech="generic"))[0]
    assert ".model nch nmos" in gen and "sky130" not in gen.split("\n", 1)[1]


def test_reader_both_layouts():
    names = ["a", "b"]
    t = np.linspace(0, 1e-9, 50)
    with tempfile.TemporaryDirectory() as d:
        p1, p2 = os.path.join(d, "one.txt"), os.path.join(d, "two.txt")
        with open(p1, "w") as fh:                                  # single time column, with header
            fh.write("time a b\n")
            np.savetxt(fh, np.c_[t, t * 2, t * 3])
        np.savetxt(p2, np.c_[t, t * 2, t, t * 3])                  # time repeated per vector, no header
        for p in (p1, p2):
            w = read_wrdata(p, names)
            assert np.allclose(w["time"], t) and np.allclose(w["a"], 2 * t) and np.allclose(w["b"], 3 * t)


# ---------------------------------------------------------------- measurement, through the stand-in simulator
def _fake_tb():
    return dataclasses.replace(TB(), ngspice=FAKE, tech="generic")


def test_measurement_recovers_known_values():
    if not HAVE_FAKE:
        print("   (skipped: stand-in simulator needs a POSIX system)")
        return
    tb = _fake_tb()
    for w_in in (8.0, 24.0):
        res = Evaluator(tb, SOURCES, backend="ngspice").evaluate(dict(BASELINE, w_in=w_in))
        assert res.ok, res.err
        for s in SOURCES:
            m = res.per_source[s.name]
            amp = 1e-6 * s.rs if s.kind == "res" else 1e-16 / s.c
            assert close(max(m["kb_clk"], m["kb_out"]), amp, 0.01)                         # split covers the peak
            assert m["kb_against"] < 1e-6 * amp + 1e-12 and m["flip"] == 0.0                # bump helps vid > 0
            assert close(m["delay"], 100e-12 + 20e-12 * w_in / 8, 0.005), (s.name, m["delay"])
            assert close(m["e_vdd"], tb.vdd * 1e-3 * 100e-12, 0.005), m["e_vdd"]
            assert close(m["e_clk"], tb.vdd * 0.5e-3 * tb.t_edge, 0.005), m["e_clk"]      # falling edge not counted
            assert close(m["energy"], m["e_vdd"] + m["e_clk"], 1e-12)
            assert close(m["kb_dm_pk"], amp, 0.01) and close(m["kb_dm_dec"], amp, 0.01)
            assert close(m["kb_cm_pk"], 2 * amp, 0.01)
            assert close(m["kb_res"], 0.1 * amp, 0.005) and close(m["kb_pre"], 0.1 * amp, 0.005)
            assert close(m["vod_end"], tb.vdd, 1e-6) and close(m["vrst_min"], tb.vdd, 1e-6)


def test_negative_input_counts_as_correct_decision():
    if not HAVE_FAKE:
        return
    tb = dataclasses.replace(_fake_tb(), vid=-0.010)
    m = Evaluator(tb, SOURCES[:1], backend="ngspice").evaluate(BASELINE).per_source[SOURCES[0].name]
    assert close(m["vod_end"], tb.vdd, 1e-6)                       # sign-corrected
    assert close(m["kb_dm_pk"], 1e-6 * SOURCES[0].rs, 0.01)
    assert close(m["kb_against"], 1e-6 * SOURCES[0].rs, 0.01)     # now the bump opposes the input
    assert m["flip"] == 0.0                                         # 1 mV bump < 10 mV input


def test_flip_detected():
    if not HAVE_FAKE:
        return
    tb = dataclasses.replace(_fake_tb(), vid=-0.002)                # input smaller than the 10 mV bump at 10 kOhm
    src = next(s for s in ALL_SOURCES if s.name == "Rp10k_n1k")
    m = Evaluator(tb, [src], backend="ngspice").evaluate(BASELINE).per_source[src.name]
    assert m["flip"] == 1.0


def test_missing_simulator_is_reported_not_raised():
    tb = dataclasses.replace(TB(), ngspice="/nonexistent/ngspice", tech="generic")
    ev = Evaluator(tb, SOURCES[:2], backend="ngspice")
    res = ev.evaluate(BASELINE)
    assert not res.ok and "cannot start" in res.err
    prob = Problem(ev, "fixed:R1k")
    F, CV = prob(prob.encode(BASELINE)[None, :])
    assert CV[0] >= 1e3                                            # failed simulation = heavily infeasible


# ---------------------------------------------------------------- evaluator, logging, analysis
def test_cache_log_and_resume():
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "run.csv")
        ev = Evaluator(backend="toy", log_path=log, run_name="t")
        rng = np.random.default_rng(0)
        prob = Problem(ev, "robust")                               # evaluates the baseline (1 simulation)
        X = rng.random((30, prob.n_var))
        prob(X, 0)
        n1 = ev.n_sim
        prob(X, 1)
        assert ev.n_sim == n1                                      # second pass: all from cache
        ev2 = Evaluator(backend="toy", log_path=log, run_name="t")
        assert len(ev2.cache) == n1
        Problem(ev2, "robust")(X, 0)
        assert ev2.n_sim == 0                                      # resumed run: nothing re-simulated
        other = Evaluator(dataclasses.replace(TB(), vcm=0.9), backend="toy", log_path=log)
        assert len(other.cache) == 0                               # different settings: old results not reused


def test_analysis_scores_like_the_optimiser():
    with tempfile.TemporaryDirectory() as d:
        log = os.path.join(d, "run.csv")
        ev = Evaluator(backend="toy", log_path=log, run_name="t")
        rng = np.random.default_rng(3)
        X = rng.random((60, len(VARS)))
        probs = {m: Problem(ev, m) for m in ("fixed:Rp5k_n1k", "ed:SAR_p5k", "robust", "robust:R1k,SAR_eq")}
        direct = {m: p(X, 0) for m, p in probs.items()}
        df, metas = an.load_logs([log])
        wide = an.to_wide(df)
        p = an.tb_params(metas)
        key = {ev.key(probs["robust"].decode(x)): i for i, x in enumerate(X)}
        rows = [tuple(float(wide[(v, "")].iloc[r]) for v in VAR_NAMES) for r in range(len(wide))]
        for mode, (F, CV) in direct.items():
            srcs = probs[mode].src
            ref = an.baseline_ref(wide, srcs, DEFAULT_KB) if mode.startswith("robust") else None
            Fa, feas = an.score(wide, mode, DEFAULT_KB, p, ref)
            for r, k in enumerate(rows):
                if k in key:
                    assert np.allclose(Fa[r], F[key[k]], rtol=1e-9), mode
                    assert feas[r] == (CV[key[k]] <= 0), mode


# ---------------------------------------------------------------- the scripts, as a user runs them
def _run(args, env=None):
    e = dict(os.environ, **(env or {}))
    r = subprocess.run([sys.executable] + args, cwd=ROOT, env=e, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"{' '.join(args)}\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}"
    return r.stdout


def test_scripts_with_hand_model():
    with tempfile.TemporaryDirectory() as d:
        common = ["--backend", "toy", "--out", d, "--workers", "2"]
        _run(["scripts/01_check_setup.py"] + common)
        _run(["scripts/03_sensitivity.py", "--points", "4"] + common)
        for mode in ("fixed:R1k", "fixed:Rp5k_n1k", "robust", "ed:R1k"):
            _run(["scripts/04_optimize.py", "--mode", mode, "--pop", "16", "--gens", "6"] + common)
        _run(["scripts/04_optimize.py", "--mode", "fixed:R1k", "--algo", "random", "--pop", "16", "--gens", "6"] + common)
        _run(["scripts/04_optimize.py", "--mode", "fixed:Rp5k_n1k", "--pop", "16", "--gens", "2", "--seed-baseline"]
             + common)
        out = _run(["scripts/05_analyze.py", "--out", d])
        assert "Yuan fix (literal)" in out and "Yuan fix (scaled)" in out   # planted designs reach the report
        assert "TOY-MODEL DATA" in out                             # toy results are always labelled
        for f in ("fig_cross_excess.png", "fig_fronts.png", "fig_sizing.png", "fig_convergence.png",
                  "analysis_report.txt", "table_cross_excess_median.csv", "table_spec_designs.csv"):
            assert os.path.getsize(os.path.join(d, f)) > 0, f
        _run(["scripts/06_verify.py", "--from-csv", os.path.join(d, "table_spec_designs.csv"), "--n", "1"] + common)


def test_scripts_through_simulator_path():
    if not HAVE_FAKE:
        return
    with tempfile.TemporaryDirectory() as d:
        env = {"NGSPICE": FAKE}
        common = ["--tech", "generic", "--out", d, "--workers", "2", "--sources", "R1k,Rp5k_n1k,SAR_p10k"]
        out = _run(["scripts/01_check_setup.py"] + common, env)
        assert "all checks passed" in out
        _run(["scripts/02_baseline.py"] + common, env)
        assert os.path.getsize(os.path.join(d, "baseline_waveforms.png")) > 0
        _run(["scripts/04_optimize.py", "--mode", "fixed:R1k", "--pop", "8", "--gens", "2"] + common, env)
        again = _run(["scripts/04_optimize.py", "--mode", "fixed:R1k", "--pop", "8", "--gens", "2"] + common, env)
        assert "resuming" in again and " 0 new simulations" in again
        out = _run(["scripts/07_current_signature.py"] + common, env)
        assert "fitted input capacitance" in out
        assert os.path.getsize(os.path.join(d, "current_signature.png")) > 0
        _run(["scripts/03_sensitivity.py", "--points", "3"] + common, env)


# ---------------------------------------------------------------- kickback current -> disturbance
def test_current_models_against_reference():
    from kbopt.current import disturbance_cap, disturbance_res, disturbance_sar
    t = np.linspace(0, 5e-9, 50001)
    i = 1e-4 * np.exp(-((t - 1.5e-9) / 0.1e-9) ** 2)
    q = float(np.sum(0.5 * (i[1:] + i[:-1]) * np.diff(t)))
    # resistive: compare with a brute-force explicit integration on a 10x finer grid
    r, c = 1e3, 20e-15
    tf = np.linspace(0, 5e-9, 500001)
    fi = np.interp(tf, t, i)
    e, dt = 0.0, tf[1] - tf[0]
    peak = 0.0
    for v in fi:
        e += dt * (v - e / r) / c
        peak = max(peak, e)
    tt, ep = disturbance_res(t, i, r, c, dt=0.1e-12)
    assert close(ep.max(), peak, 0.005)
    # held capacitor and SAR array: all charge ends on (C_hold + C_in)
    assert close(disturbance_cap(t, i, 500e-15, c, 0.0)[-1], q / 520e-15, 1e-6)
    assert close(disturbance_sar(t, i, 500e-15, 1e3, c, dt=0.1e-12)[1][-1], q / 520e-15, 1e-3)


def test_area_constraint_and_lengths():
    ev = Evaluator(backend="toy")
    prob = Problem(ev, "fixed:R1k")
    small = dict(BASELINE, w_in=2.0, l_in=0.15)                     # 0.3 um^2 < MIN_IN_AREA
    ok = dict(BASELINE, w_in=2.0, l_in=MIN_IN_AREA / 2.0 + 0.01)
    r_small, r_ok = ev.evaluate(small), ev.evaluate(ok)
    assert prob.violation(r_small) > 0 and prob.violation(r_ok) == 0
    assert set(VAR_NAMES) >= {"l_in", "l_tail"}
    x = prob.encode(YUAN_FIX)
    assert close(prob.decode(x)["l_tail"], 2.0, 1e-9)
    from kbopt.config import REFERENCE_DESIGNS, SOURCES_BEYOND, VARS as V
    for d in REFERENCE_DESIGNS.values():                              # every reference design lies inside the bounds
        assert all(v.lo - 1e-12 <= d[v.name] <= v.hi + 1e-12 for v in V)
        assert close(prob.decode(prob.encode(d))["w_tail"], d["w_tail"], 1e-9)
    names = {s.name for s in SOURCES}
    assert not names & {s.name for s in SOURCES_BEYOND}                # beyond-sizing cases are not optimisation targets
    assert {s.name for s in SOURCES_BEYOND} <= {s.name for s in ALL_SOURCES}


def test_offset_deck_and_parser():
    """Monte Carlo offset: the deck ramps the input as promised, and the parser
    finds the flip point, rejecting copies that never flip or flip back."""
    from kbopt.config import BASELINE, TB
    from kbopt.offset import offset_deck, parse_offsets
    tb = dataclasses.replace(TB(), corner="tt_mm")
    text, vids, ts = offset_deck(BASELINE, tb, n_copies=3, vmax=0.004, step=0.001, seed=7)
    assert list(np.round(vids * 1e3)) == [-4, -3, -2, -1, 0, 1, 2, 3, 4]
    assert "tt_mm" in text and ".option seed=7" in text and text.count("M1_") == 3
    assert len(ts) == len(vids) and all(close(b - a, tb.period, 1e-9) for a, b in zip(ts, ts[1:]))
    # fake measurement log: copy 0 flips between -2 and -1 mV, copy 1 never flips, copy 2 flips back
    lines = []
    for i, v in enumerate(vids):
        lines.append(f"s0x{i} = {+0.5 if v > -0.0015 else -0.5}")
        lines.append(f"s1x{i} = -0.5")
        lines.append(f"s2x{i} = {+0.5 if 0 <= v <= 0.002 else -0.5}")
    off = parse_offsets("\n".join(lines), 3, vids, tb.vdd)
    assert close(off[0], -0.0015, 1e-9) and np.isnan(off[1]) and np.isnan(off[2])


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"[ ok ] {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            print(f"[FAIL] {name}: {exc!r}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed} of {len(tests)} passed")
    sys.exit(1 if failed else 0)
