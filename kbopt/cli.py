"""cli.py - command-line options shared by all scripts."""
from __future__ import annotations

import argparse
import dataclasses
import os
from typing import Dict, List

from .config import ALL_SOURCES, BASELINE, SOURCES, TB, VAR_NAMES, Source


def add_common(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("simulation settings")
    g.add_argument("--backend", choices=["ngspice", "toy"], default="ngspice",
                   help="ngspice = real simulation; toy = hand model, for testing the flow only")
    g.add_argument("--tech", choices=["sky130", "generic"], default="sky130",
                   help="generic = level-1 placeholder devices (flow debugging without the PDK)")
    g.add_argument("--corner", default=None, help="process corner section of the PDK library (default tt)")
    g.add_argument("--temp", type=float, default=None, help="temperature in deg C (default 27)")
    g.add_argument("--pdk-lib", default=None, help="path to sky130.lib.spice (default: from $PDK_ROOT)")
    g.add_argument("--sources", default=None,
                   help="comma-separated source names from config.py, or a set name: default, beyond, lowv")
    g.add_argument("--vdd", type=float, default=None, help="supply voltage (default 1.8 V)")
    g.add_argument("--vcm", type=float, default=None, help="input common mode (default 1.0 V)")
    g.add_argument("--vid", type=float, default=None, help="differential input in volts (default 0.010)")
    g.add_argument("--t-edge", type=float, default=None, help="clock rise/fall time in seconds (default 50e-12)")
    g.add_argument("--period", type=float, default=None, help="clock period in seconds (default 10e-9)")
    g.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                   help="simulations run in parallel")
    g.add_argument("--out", default="results", help="output directory")


def make_tb(a: argparse.Namespace, **extra) -> TB:
    kw = dict(extra)
    kw["tech"] = a.tech
    if a.corner is not None:
        kw["corner"] = a.corner
    if a.temp is not None:
        kw["temp_c"] = a.temp
    if a.pdk_lib is not None:
        kw["pdk_lib"] = a.pdk_lib
    for opt, field in (("vdd", "vdd"), ("vcm", "vcm"), ("vid", "vid"), ("t_edge", "t_edge"), ("period", "period")):
        if getattr(a, opt, None) is not None:
            kw[field] = getattr(a, opt)
    if "vdd" in kw and "vcm" not in kw:
        kw["vcm"] = 0.55 * kw["vdd"]          # keep the common mode at the same fraction of the supply
    return dataclasses.replace(TB(), **kw)


def pick_sources(a: argparse.Namespace) -> List[Source]:
    if not a.sources:
        return list(SOURCES)
    from kbopt.config import SOURCE_SETS
    if a.sources in SOURCE_SETS:                    # a named set, e.g. --sources lowv
        return list(SOURCE_SETS[a.sources])
    by_name = {s.name: s for s in ALL_SOURCES}
    out = []
    for n in a.sources.split(","):
        n = n.strip()
        if n not in by_name:
            raise SystemExit(f"unknown source {n!r}; known: {', '.join(by_name)}")
        out.append(by_name[n])
    return out


def parse_widths(text: str) -> Dict[str, float]:
    """'w_in=12,w_tail=6' -> full sizing (anything not given comes from BASELINE)."""
    w = dict(BASELINE)
    if text:
        for item in text.split(","):
            k, _, v = item.partition("=")
            k = k.strip()
            if k not in VAR_NAMES:
                raise SystemExit(f"unknown width {k!r}; known: {', '.join(VAR_NAMES)}")
            w[k] = float(v)
    return w


def eng(x: float, unit: str = "", digits: int = 3) -> str:
    """Engineering notation: 1.23e-13 -> '123 f'."""
    import math
    if x is None or not math.isfinite(x):
        return "n/a"
    if abs(x) < 1e-18:
        return f"0 {unit}".strip()
    prefixes = {-18: "a", -15: "f", -12: "p", -9: "n", -6: "u", -3: "m", 0: "", 3: "k", 6: "M", 9: "G"}
    e = int(math.floor(math.log10(abs(x)) / 3) * 3)
    e = min(max(e, -18), 9)
    return f"{x / 10 ** e:.{digits}g} {prefixes[e]}{unit}".strip()
