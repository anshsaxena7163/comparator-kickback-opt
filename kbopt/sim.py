"""
sim.py - runs ngspice on a deck and reads the waveforms back.

Each run gets its own temporary directory, so many runs can go in parallel.
ngspice is started in batch mode:   ngspice -b -o deck.log deck.spice
The deck's .control block writes one text file per source condition (wrdata).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from typing import Dict, List, Optional, Sequence

import numpy as np

from .config import TB, SPICEINIT_GENERIC, SPICEINIT_SKY130


class SimError(RuntimeError):
    """ngspice did not produce usable waveforms. The message carries the log tail."""


def read_wrdata(path: str, names: Sequence[str]) -> Dict[str, np.ndarray]:
    """Read a file written by ngspice `wrdata`.

    Two layouts exist and both are accepted:
      * `set wr_singlescale`:   time v1 v2 v3 ...          (len(names)+1 columns)
      * default:                time v1 time v2 time v3 ...  (2*len(names) columns)
    A header line (from `set wr_vecnames`) is skipped automatically.
    """
    base = os.path.basename(path)
    with open(path) as fh:
        first = fh.readline().split()
    if not first:
        raise SimError(f"{base}: empty file")
    try:
        [float(x) for x in first]
        skip = 0
    except ValueError:
        skip = 1                                  # header line with vector names
    try:
        a = np.loadtxt(path, skiprows=skip, ndmin=2)
    except ValueError as exc:
        raise SimError(f"{base}: cannot parse ({exc})")
    if a.shape[0] < 10:
        raise SimError(f"{base}: only {a.shape[0]} data rows")
    if not np.all(np.isfinite(a)):
        raise SimError(f"{base}: non-finite numbers in waveform")
    n, ncol = len(names), a.shape[1]
    if ncol == n + 1:
        cols = a[:, 1:]
    elif ncol == 2 * n:
        cols = a[:, 1::2]
    else:
        raise SimError(f"{base}: {ncol} columns, expected {n + 1} or {2 * n}")
    out = {"time": a[:, 0]}
    for i, name in enumerate(names):
        out[name] = cols[:, i]
    return out


def _tail(text: str, n: int = 25) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


def run_deck(deck: str, tb: TB, workdir: Optional[str] = None, keep: bool = False) -> tuple:
    """Run one deck. Returns (workdir, log_text). The caller reads result files
    from workdir and then removes it (unless keep=True)."""
    own = workdir is None
    if own:
        workdir = tempfile.mkdtemp(prefix="kb_")
    os.makedirs(workdir, exist_ok=True)
    with open(os.path.join(workdir, "deck.spice"), "w") as fh:
        fh.write(deck)
    # ngspice reads .spiceinit from the directory it is started in.
    with open(os.path.join(workdir, ".spiceinit"), "w") as fh:
        fh.write(SPICEINIT_SKY130 if tb.tech == "sky130" else SPICEINIT_GENERIC)
    log_path = os.path.join(workdir, "deck.log")
    try:
        proc = subprocess.run([tb.ngspice, "-b", "-o", "deck.log", "deck.spice"],
                              cwd=workdir, capture_output=True, text=True, timeout=tb.timeout_s)
    except FileNotFoundError:
        raise SimError(f"cannot start {tb.ngspice!r}: is ngspice installed and on PATH "
                       f"(or set the NGSPICE environment variable)?")
    except subprocess.TimeoutExpired:
        raise SimError(f"ngspice timed out after {tb.timeout_s:.0f} s (deck kept in {workdir})")
    log = ""
    if os.path.exists(log_path):
        with open(log_path, errors="replace") as fh:
            log = fh.read()
    log += "\n" + (proc.stdout or "") + "\n" + (proc.stderr or "")
    return workdir, log


def run_testbench(deck: str, wave_files: Sequence[str], names: Sequence[str], tb: TB,
                  keep: bool = False, workdir: Optional[str] = None) -> List[Dict[str, np.ndarray]]:
    """Run a testbench deck and return one waveform dict per source condition."""
    wd, log = run_deck(deck, tb, workdir=workdir, keep=keep)
    ok = False
    try:
        waves = []
        for f in wave_files:
            path = os.path.join(wd, f)
            if not os.path.exists(path) and os.path.exists(path + ".data"):
                path += ".data"
            if not os.path.exists(path):
                raise SimError(f"ngspice wrote no {f}. Last lines of its log:\n{_tail(log)}\n"
                               f"(deck kept in {wd})")
            waves.append(read_wrdata(path, names))
        ok = True
        return waves
    finally:
        # keep the directory when asked to, or when something went wrong
        if ok and not keep and workdir is None:
            shutil.rmtree(wd, ignore_errors=True)
