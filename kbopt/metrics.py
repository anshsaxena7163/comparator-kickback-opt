"""
metrics.py - turns the waveforms of one comparator copy into numbers.

Timeline of one simulation (T = clock period, default 10 ns)
------------------------------------------------------------
    0 ........ T/2 : reset        (warm-up cycle)
    T/2 ...... T   : evaluate     (warm-up cycle)
    T ........ 3T/2: reset
    3T/2 ..... 2T  : evaluate   <- the MEASURED comparison starts at t_meas = 3T/2
    2T ....... 5T/2: reset        (still part of the measured cycle: this is when
                                   the supply recharges the nodes, i.e. pays the bill)

"Measured cycle" = [t_meas - guard, t_meas + T - guard]: one evaluation plus the
reset that follows it.

Definitions (all SI units)
--------------------------
delay      clock crossing VDD/2 (rising)  ->  |outp - outn| crossing VDD/2
e_vdd      VDD * (charge delivered by the supply during the measured cycle)
e_clk      VDD * (charge delivered by the clock source from the start of its
           rising edge to the start of its falling edge). A real CMOS clock
           buffer pulls exactly this charge out of VDD, so this is what driving
           the tail and reset gates costs. Without it, big clocked devices
           would look free.
energy     e_vdd + e_clk
kb_dm_pk   peak |(inp - inn) - Vid| during the measured cycle: the classic
           "differential kickback" a driving circuit sees
kb_cm_pk   peak |(inp + inn)/2 - Vcm| during the measured cycle
kb_dm_dec  peak differential disturbance between the clock edge and the
           decision: the part that can corrupt THIS comparison (default objective)
kb_clk     peak differential disturbance from the clock edge until regeneration
           starts (|outp - outn| > 5 % of VDD): CLOCK kickback (Yuan 2025)
kb_out     peak differential disturbance from regeneration start until the
           clock falls: OUTPUT kickback
kb_against largest disturbance pushing AGAINST the correct decision between
           the clock edge and the decision (0 if the kickback only helps)
flip       1.0 if the input difference changed sign at any moment between the
           clock edge and the decision, else 0.0
kb_pre     differential error just before the measured clock edge
kb_res     differential error just before the NEXT clock edge: what is carried
           into the next comparison (settling for a resistive source, net
           charge error for a held capacitive source)
vod_end    (outp - outn) just before the clock falls, signed so that positive
           means "decided correctly"
vrst_min   lowest of outp, outn at the two reset-complete instants
"""
from __future__ import annotations

import math
from typing import Dict

import numpy as np

from .config import TB

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2 / numpy 1
NAN = float("nan")


def at(t: np.ndarray, y: np.ndarray, t0: float) -> float:
    """Value of waveform y at time t0 (linear interpolation)."""
    return float(np.interp(t0, t, y))


def integrate(t: np.ndarray, y: np.ndarray, t0: float, t1: float) -> float:
    """Integral of y dt from t0 to t1 (trapezoids, end points interpolated)."""
    m = (t > t0) & (t < t1)
    tt = np.concatenate(([t0], t[m], [t1]))
    yy = np.concatenate(([at(t, y, t0)], y[m], [at(t, y, t1)]))
    return float(_trapz(yy, tt))


def peak_abs(t: np.ndarray, y: np.ndarray, t0: float, t1: float) -> float:
    """Largest |y| between t0 and t1."""
    m = (t > t0) & (t < t1)
    vals = np.concatenate(([at(t, y, t0)], y[m], [at(t, y, t1)]))
    return float(np.max(np.abs(vals)))


def first_crossing(t: np.ndarray, y: np.ndarray, level: float, t0: float, t1: float) -> float:
    """First time in [t0, t1] at which y rises through `level` (nan if never)."""
    if not (math.isfinite(t0) and math.isfinite(t1)) or t1 <= t0:
        return NAN
    m = (t > t0) & (t < t1)
    tt = np.concatenate(([t0], t[m], [t1]))
    yy = np.concatenate(([at(t, y, t0)], y[m], [at(t, y, t1)]))
    if yy[0] >= level:
        return float(t0)
    idx = np.nonzero((yy[:-1] < level) & (yy[1:] >= level))[0]
    if idx.size == 0:
        return NAN
    i = int(idx[0])
    frac = (level - yy[i]) / (yy[i + 1] - yy[i])
    return float(tt[i] + frac * (tt[i + 1] - tt[i]))


def measure(w: Dict[str, np.ndarray], tb: TB) -> Dict[str, float]:
    """Compute every metric for one comparator copy. `w` has the columns
    listed in netlist.WAVE_COLS plus 'time'."""
    t = w["time"]
    T, g, vdd = tb.period, tb.guard, tb.vdd
    a = tb.t_meas - g              # start of the measured cycle
    b = tb.t_meas + T - g          # end of the measured cycle
    t_fall = tb.t_fall             # clock starts falling here
    if t[-1] < b:
        raise ValueError(f"waveform ends at {t[-1]:.3e} s, before the measured cycle ends ({b:.3e} s)")
    sign = 1.0 if tb.vid >= 0 else -1.0

    # ---- delay ---------------------------------------------------------
    t_clk = first_crossing(t, w["clk"], vdd / 2, a, t_fall)
    vod = w["outp"] - w["outn"]
    t_dec = first_crossing(t, np.abs(vod), vdd / 2, t_clk, t_fall)
    delay = t_dec - t_clk if math.isfinite(t_dec) else NAN

    # ---- did it decide, correctly, and did it reset? ---------------------
    vod_end = sign * at(t, vod, t_fall - g)
    vrst_min = min(at(t, w["outp"], a), at(t, w["outn"], a),
                   at(t, w["outp"], b), at(t, w["outn"], b))

    # ---- energy ----------------------------------------------------------
    # ngspice reports the current of a voltage source as flowing INTO its +
    # terminal, so a source that is delivering current shows a negative value.
    e_vdd = vdd * integrate(t, -w["ivdd"], a, b)
    e_clk = vdd * integrate(t, -w["iclk"], a, t_fall)

    # ---- kickback ----------------------------------------------------------
    d = w["vid"] - tb.vid          # differential disturbance at the comparator input
    c = w["vcm"] - tb.vcm          # common-mode disturbance
    kb_dm_dec = peak_abs(t, d, t_clk, t_dec) if math.isfinite(t_dec) else NAN

    # clock kickback vs output kickback, split where regeneration starts
    t_reg = first_crossing(t, np.abs(vod), 0.05 * vdd, t_clk, t_fall)
    if not math.isfinite(t_reg):
        t_reg = t_fall
    t_edge0 = tb.t_meas                       # the clock starts rising here
    kb_clk = peak_abs(t, d, t_edge0, t_reg)
    kb_out = peak_abs(t, d, t_reg, t_fall) if t_reg < t_fall else 0.0
    t_end = t_dec if math.isfinite(t_dec) else t_fall
    m = (t > t_edge0) & (t < t_end)
    seg = np.concatenate(([at(t, d, t_edge0)], d[m], [at(t, d, t_end)]))
    vseg = np.concatenate(([at(t, w["vid"], t_edge0)], w["vid"][m], [at(t, w["vid"], t_end)]))
    kb_against = float(max(0.0, np.max(-sign * seg)))
    flip = float(np.any(sign * vseg < 0))

    return {
        "energy": e_vdd + e_clk, "e_vdd": e_vdd, "e_clk": e_clk, "delay": delay,
        "kb_dm_pk": peak_abs(t, d, a, b), "kb_cm_pk": peak_abs(t, c, a, b),
        "kb_dm_dec": kb_dm_dec, "kb_clk": kb_clk, "kb_out": kb_out,
        "kb_against": kb_against, "flip": flip,
        "kb_pre": abs(at(t, d, a)), "kb_res": abs(at(t, d, b)),
        "vod_end": vod_end, "vrst_min": vrst_min,
    }
