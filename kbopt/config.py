"""
config.py - every number you may want to change lives here.

Nothing in this file is "tuned". The values are reasonable starting points for
SKY130 1.8 V devices; several of them (flagged CHECK) must be confirmed against
your own PDK installation before you trust any result.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional


# --------------------------------------------------------------------------
# Where is the PDK?
# --------------------------------------------------------------------------
def _default_lib() -> str:
    """open_pdks layout: $PDK_ROOT/sky130A/libs.tech/ngspice/sky130.lib.spice
    (with the `ciel` installer PDK_ROOT defaults to ~/.ciel)."""
    root = os.environ.get("PDK_ROOT", os.path.join(os.path.expanduser("~"), ".ciel"))
    return os.path.join(root, "sky130A", "libs.tech", "ngspice", "sky130.lib.spice")


# ngspice start-up file. These three `set` lines are the ones the ngspice
# project documents for the SkyWater PDK. `ngbehavior=hsa` is NOT optional:
# it makes ngspice read W as the TOTAL width of a multi-finger device, which
# is what the instance lines written by netlist.py assume.
SPICEINIT_SKY130 = """\
* written by kbopt - ngspice start-up settings for the SkyWater PDK
set ngbehavior=hsa
set skywaterpdk
set ng_nomodcheck
set num_threads=1
option noinit
* If the DC operating point fails to converge, uncomment the next line:
* optran 0 0 0 100p 2n 0
* With ngspice-42 or newer you can try the faster KLU solver:
* option klu
"""
SPICEINIT_GENERIC = "* written by kbopt\nset num_threads=1\n"


# --------------------------------------------------------------------------
# Testbench settings
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TB:
    # ---- technology ------------------------------------------------------
    tech: str = "sky130"            # "sky130" (real) or "generic" (level-1 toy devices, flow debugging only)
    pdk_lib: str = _default_lib()
    corner: str = "tt"              # CHECK: section names in your sky130.lib.spice (tt, ss, ff, sf, fs)
    temp_c: float = 27.0
    nmos: str = "sky130_fd_pr__nfet_01v8"
    pmos: str = "sky130_fd_pr__pfet_01v8"
    l_n: float = 0.15               # um, channel length of NMOS devices whose length is not a design variable
    l_p: float = 0.15               # um, channel length of PMOS devices whose length is not a design variable
    wf_max: float = 5.0             # um, widest single finger; wider devices are split into fingers
    w_grid: float = 0.01            # um, widths are snapped to this grid
    extra_lines: tuple = ()         # extra deck lines, e.g. (".param mc_mm_switch=0", ".param mc_pr_switch=0")

    # ---- electrical operating point --------------------------------------
    vdd: float = 1.8
    vcm: float = 1.0                # input common mode (NMOS input pair wants it well above Vth)
    vid: float = 0.010              # differential input used for every measurement
    c_load: float = 10e-15          # load on each output (stands for the next latch/buffer)

    # ---- clock -------------------------------------------------------------
    period: float = 10e-9           # 100 MHz
    t_edge: float = 50e-12          # clock rise and fall time
    n_warmup: int = 1               # clock cycles simulated before the measured one

    # ---- numerics ----------------------------------------------------------
    tmax: float = 2e-12             # largest time step the simulator may take
    spice_opts: str = "reltol=1e-4 vntol=1e-7 abstol=1e-13 chgtol=1e-17"
    guard: float = 100e-12          # "just before the edge" means this long before it
    timeout_s: float = 600.0
    ngspice: str = os.environ.get("NGSPICE", "ngspice")

    # ---- pass / fail thresholds -------------------------------------------
    vod_ok_frac: float = 0.9        # decision must reach 90 % of VDD, with the right sign
    vrst_ok_frac: float = 0.95      # both outputs must be back above 95 % of VDD after reset
    max_delay_frac: float = 0.25    # decision must take less than this fraction of the clock period

    # ---- only used to express kickback in LSB ------------------------------
    adc_bits: int = 10
    adc_vfs: float = 1.8            # differential full-scale range of the imagined ADC, volts

    # ---- derived times (seconds) -------------------------------------------
    @property
    def t_meas(self) -> float:
        """Start of the measured rising clock edge."""
        return (self.n_warmup + 0.5) * self.period

    @property
    def t_fall(self) -> float:
        """Start of the falling clock edge that ends the measured evaluation."""
        return self.t_meas + 0.5 * self.period

    @property
    def t_stop(self) -> float:
        return self.t_meas + self.period

    @property
    def t_hold(self) -> float:
        """When the sampling switch of a capacitive source opens: a quarter
        period before the measured clock edge, in the quiet reset phase. The
        warm-up comparison therefore runs with the switch closed, and the
        measured comparison starts from a clean held input."""
        return self.t_meas - 0.25 * self.period

    @property
    def lsb(self) -> float:
        return self.adc_vfs / 2 ** self.adc_bits

    @property
    def max_delay(self) -> float:
        return self.max_delay_frac * self.period


# --------------------------------------------------------------------------
# What drives the comparator inputs
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Source:
    """One input-source condition. "Positive input" is the one held HIGHER
    (inp = Vcm + Vid/2 when Vid > 0).

    kind="res":   ideal voltage source behind a resistor on each input:
                  `rs` on the positive input, `rs_n` on the negative one
                  (rs_n=None means the same as rs). Optional capacitor `c` from
                  each input to ground (wiring, pad).
    kind="cap":   each input is tracked through a switch of on-resistance `rs`,
                  then the switch opens and the input is HELD on capacitor `c`.
                  A floating node: whatever charge the comparator pushes stays.
    kind="sar":   a SAR converter's capacitor array as seen from its top plate.
                  Each input is held on capacitor `c` (top plate floating after
                  sampling) whose OTHER plate goes to a reference through the
                  DAC switch resistance: `rs` on the positive side, `rs_n` on
                  the negative side. Unequal switch resistances are what makes
                  the clock kickback differential (Yuan, IEEE OJCAS 2025).
    kind="ideal": inputs driven directly by ideal sources, so no kickback
                  voltage at all. Used only to record the kickback CURRENTS
                  (scripts/07_current_signature.py), never as an objective.
    """
    name: str
    kind: str
    rs: float
    c: float = 0.0
    rs_n: Optional[float] = None

    @property
    def r_neg(self) -> float:
        return self.rs if self.rs_n is None else self.rs_n


# Default conditions. The study is about IMBALANCE between the two inputs,
# following Yuan (2025): 1 kOhm on one side, 1-10 kOhm on the other.
#   "harmful" orientation: the larger resistance on the HIGHER input. The clock
#   edge pulls both inputs down; the higher input then dips more, the input
#   difference shrinks and can change sign before the decision.
#   "helpful" orientation (the reverse) is kept as a check.
# SOURCES is what the optimiser must satisfy: imbalance up to 5:1, Yuan's range.
SOURCES: List[Source] = [
    Source("R1k",       "res", 1e3),                     # balanced reference
    Source("Rp2k_n1k",  "res", 2e3,  rs_n=1e3),          # harmful
    Source("Rp5k_n1k",  "res", 5e3,  rs_n=1e3),          # harmful (Yuan's largest case)
    Source("Rp1k_n5k",  "res", 1e3,  rs_n=5e3),          # helpful orientation
    Source("SAR_eq",    "sar", 1e3,  500e-15),           # DAC, equal switch resistances
    Source("SAR_p5k",   "sar", 5e3,  500e-15, rs_n=1e3), # DAC, one side's switch weakly on (Yuan's LSB case)
]

# "Beyond sizing": 10:1 imbalance. First SKY130 runs (Nov 2026) found no tail
# sizing that decides correctly here within the delay limit, so these are NOT
# optimisation targets. Finished designs are re-checked against them
# (06_verify.py --beyond) to report how far sizing alone can go.
SOURCES_BEYOND: List[Source] = [
    Source("Rp10k_n1k", "res", 10e3, rs_n=1e3),
    Source("SAR_p10k",  "sar", 10e3, 500e-15, rs_n=1e3),
]

# Reduced-supply check (1.2 V, 40 ns clock). 08_switch_resistance.py shows that
# real DAC switches are far more unequal at 1.2 V than at 1.8 V, and the hand
# baseline already copes with 5:1 there (it is slow enough for the kick to die
# away), so this set uses the 10:1 and 20:1 ratios real switches give at 1.2 V.
# Run with: --vdd 1.2 --period 40e-9 --sources lowv  (see README).
SOURCES_LOWV: List[Source] = [
    Source("R1k",       "res", 1e3),
    Source("Rp10k_n1k", "res", 10e3, rs_n=1e3),
    Source("Rp20k_n1k", "res", 20e3, rs_n=1e3),
    Source("Rp1k_n10k", "res", 1e3,  rs_n=10e3),        # helpful orientation
    Source("SAR_eq",    "sar", 1e3,  500e-15),
    Source("SAR_p10k",  "sar", 10e3, 500e-15, rs_n=1e3),
    Source("SAR_p20k",  "sar", 20e3, 500e-15, rs_n=1e3),
]

# The earlier symmetric sweep (same resistance on both inputs). Kept for
# reference and for 03_sensitivity.py part A; not the focus any more.
SOURCES_LEVEL: List[Source] = [
    Source("R100",  "res", 100.0),
    Source("R10k",  "res", 10e3),
    Source("R100k", "res", 100e3),
    Source("C50f",  "cap", 100.0, 50e-15),
    Source("C1p",   "cap", 100.0, 1e-12),
]

IDEAL = Source("I0", "ideal", 0.0)
ALL_SOURCES: List[Source] = SOURCES + SOURCES_BEYOND + SOURCES_LEVEL + [IDEAL]
ALL_SOURCES += [s for s in SOURCES_LOWV if s.name not in {x.name for x in ALL_SOURCES}]
SOURCE_SETS: Dict[str, List[Source]] = {"default": SOURCES, "beyond": SOURCES_BEYOND, "lowv": SOURCES_LOWV}


# --------------------------------------------------------------------------
# What the optimiser may change
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Var:
    name: str
    lo: float   # um
    hi: float   # um
    what: str


# Widths AND two lengths. Yuan (2025) suppressed clock kickback by lengthening
# the tail transistor (0.13 -> 2 um, 130 nm process); Rabuske and Fernandes
# (2014) found noise-optimal sizings with long, narrow tails. So tail length is
# the variable to watch. Input-pair length trades gate capacitance (kickback)
# against matching (offset).
#
# The lower bounds on w_in and l_in are doing real work: without them the
# optimiser shrinks the input pair to nothing (lowest energy AND lowest
# kickback) and you get a comparator with terrible offset and noise. Together
# they set a minimum input-pair AREA: see MIN_IN_AREA below.
VARS: List[Var] = [
    Var("w_in",   2.0, 40.0, "input pair M1, M2 (width)"),
    Var("l_in",   0.15, 1.0, "input pair M1, M2 (length)"),
    Var("w_tail", 0.42, 40.0, "clocked tail switch M0 (width)"),   # down to SKY130 minimum: narrow tails cut clock kickback
    Var("l_tail", 0.15, 3.0, "clocked tail switch M0 (length)"),
    Var("w_ln",   0.5, 20.0, "cross-coupled NMOS M3, M4"),
    Var("w_lp",   0.5, 20.0, "cross-coupled PMOS M5, M6"),
    Var("w_rso",  0.42, 10.0, "reset PMOS on the outputs M7, M8"),
    Var("w_rsi",  0.42, 10.0, "reset PMOS on the internal nodes P, Q: M9, M10"),
]
VAR_NAMES = [v.name for v in VARS]

# Minimum input-pair gate area (um^2) per transistor: the offset floor. By
# Pelgrom, sigma(Vos) ~ A_VT / sqrt(W L); SKY130's A_VT must be looked up in
# the PDK documentation or measured by Monte Carlo. 1.2 um^2 = 8 um x 0.15 um.
MIN_IN_AREA: float = 1.2

# The "hand design" of the paper: a plausible sizing at minimum length, close to
# the comparator of the taped-out JKU SKY130 SAR ADC (see JKU_SIZED below). It is
# not an optimum. Razavi's StrongARM design column (IEEE SSC Magazine, 2020) is
# the usual guide for a hand design.
BASELINE: Dict[str, float] = {
    "w_in": 8.0, "l_in": 0.15, "w_tail": 8.0, "l_tail": 0.15,
    "w_ln": 4.0, "w_lp": 4.0, "w_rso": 2.0, "w_rsi": 2.0,
}

# Yuan's manual fix applied to the baseline: only the tail made long. His
# change was 0.13 -> 2 um (about 15x minimum) in a 130 nm process; 2 um is
# about 13x SKY130's 0.15 um minimum. Say in the paper how you mapped it.
YUAN_FIX: Dict[str, float] = dict(BASELINE, l_tail=2.0)

# Yuan's fix "scaled": his tail's absolute geometry rather than only its length.
# His nMOS devices were all 0.32 um wide (L 0.13 -> 2 um); 0.42 um is SKY130's
# minimum width. The literal version above keeps our 8 um width, which gives a
# gate 25x larger than his and couples the clock edge into the tail node.
YUAN_SCALED: Dict[str, float] = dict(BASELINE, w_tail=0.42, l_tail=2.0)

# An independent check on the hand baseline: the first stage of the comparator in
# the open, taped-out JKU SKY130 12-bit SAR ADC (M. Moser, JKU Linz 2023;
# TWEPP 2024; github.com/iic-jku/SKY130_SAR-ADC1, adc_comp_circuit) uses input
# pair 8/0.15, tail 4/0.15, reset PMOS 2/0.15 and latch PMOS 4/0.15 um, latch
# NMOS 2/0.15 um. Our BASELINE matches it except tail 8 and latch NMOS 4. A
# StrongARM with the JKU sizes fails at the same sources as BASELINE
# (checked Nov 2026: wrong at 2:1, 5:1 and SAR 5:1; 205 ps, 218 fJ balanced).
JKU_SIZED: Dict[str, float] = dict(BASELINE, w_tail=4.0, w_ln=2.0)

# Reference designs every comparison table and figure reports.
REFERENCE_DESIGNS: Dict[str, Dict[str, float]] = {
    "hand baseline": BASELINE,
    "Yuan fix (literal)": YUAN_FIX,
    "Yuan fix (scaled)": YUAN_SCALED,
}

# Every metric that metrics.py (and toy_model.py) reports, per source condition.
METRIC_KEYS = [
    "energy", "e_vdd", "e_clk", "delay",
    "kb_dm_pk", "kb_cm_pk", "kb_dm_dec", "kb_clk", "kb_out", "kb_against", "flip",
    "kb_pre", "kb_res",
    "vod_end", "vrst_min",
]

# The default kickback objective: differential disturbance between the clock
# edge and the decision (the part that can corrupt the comparison itself).
DEFAULT_KB = "kb_dm_dec"
