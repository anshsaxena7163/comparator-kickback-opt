"""
current.py - kickback as a CURRENT, and the disturbance it causes in any source.

Idea (Razavi, "The Design of a Comparator", IEEE SSC Magazine 2020, plots
kickback as input currents): drive the comparator from ideal sources and
record the current each input draws. If the resulting disturbances are small
(millivolts against a volt-level operating point), the comparator barely
notices them, and each input behaves like

    a current source i(t)  (the kickback current recorded with ideal sources)
    in parallel with a capacitance C_in (the input capacitance)

connected to whatever drives it. The disturbance e(t) = v_in(t) - v_source then
follows from ordinary circuit equations, without re-simulating the comparator:

    resistive source R:      C_in de/dt = i(t) - e/R
    held capacitor C_h:      e(t) = (1 / (C_in + C_h)) * integral of i dt
    SAR array (C_d, R_sw):   two equations (top plate and bottom plate)

Sign: i(t) is the current the comparator pushes OUT of its input into the
source (ngspice reports the source current positive into its + terminal, which
is exactly this).

WHETHER THIS HOLDS IS SOMETHING TO TEST, not assume:
scripts/07_current_signature.py compares the prediction with direct
simulation. Where it holds, one simulation with ideal sources characterises
kickback for every possible source network, and imbalance sweeps become free.
Where it fails (large disturbances that change the comparator's own
behaviour), that is worth reporting too.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def _resample(t: np.ndarray, y: np.ndarray, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    tt = np.arange(t[0], t[-1], dt)
    return tt, np.interp(tt, t, y)


def disturbance_res(t: np.ndarray, i: np.ndarray, r: float, c_in: float, dt: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """e(t) on an input driven through resistance r. Exact for piecewise-linear i."""
    tt, ii = _resample(t, i, dt)
    tau = r * c_in
    a = math.exp(-dt / tau)
    b = 1.0 - a
    # exact discretisation of C de/dt = i - e/R with i linear over each step
    k = r * (1.0 - tau / dt * b)       # weight of the step's end value
    k0 = r * b - k                     # weight of the step's start value
    e = np.zeros_like(ii)
    for n in range(1, len(ii)):
        e[n] = a * e[n - 1] + k0 * ii[n - 1] + k * ii[n]
    return tt, e


def disturbance_cap(t: np.ndarray, i: np.ndarray, c_hold: float, c_in: float, t0: float) -> np.ndarray:
    """e(t) on an input held on c_hold from time t0 (no path to discharge)."""
    m = t >= t0
    e = np.zeros_like(i)
    if m.sum() > 1:
        tt, ii = t[m], i[m]
        q = np.concatenate(([0.0], np.cumsum(0.5 * (ii[1:] + ii[:-1]) * np.diff(tt))))
        e[m] = q / (c_hold + c_in)
    return e


def disturbance_sar(t: np.ndarray, i: np.ndarray, c_dac: float, r_sw: float, c_in: float,
                    dt: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """e(t) on a SAR array top plate: c_dac in series with r_sw to the reference,
    c_in from the top plate to ground. States: top-plate disturbance e and
    voltage u across c_dac. Integrated with small fixed steps (semi-implicit)."""
    tt, ii = _resample(t, i, dt)
    # states: e (top-plate disturbance) and w (voltage across c_dac); the
    # bottom plate sits at e - w and drains through r_sw.
    #   c_dac dw/dt = (e - w) / r_sw          c_in de/dt = i - (e - w) / r_sw
    # implicit Euler; the 2x2 matrix is the same at every step
    A_inv = np.linalg.inv(np.array([[c_in / dt + 1.0 / r_sw, -1.0 / r_sw],
                                    [-1.0 / r_sw, c_dac / dt + 1.0 / r_sw]]))
    e = np.zeros_like(ii)
    w = 0.0
    for n in range(1, len(ii)):
        e[n], w = A_inv @ np.array([c_in / dt * e[n - 1] + ii[n], c_dac / dt * w])
    return tt, e


def fit_cin(t: np.ndarray, i: np.ndarray, r: float, t_ref: np.ndarray, e_ref: np.ndarray,
            window: Tuple[float, float], c_lo: float = 1e-15, c_hi: float = 1e-12) -> Tuple[float, float]:
    """Input capacitance that makes the resistive-source prediction match a
    simulated disturbance e_ref inside `window`. Returns (C_in, rms error / peak)."""
    best = (float("nan"), float("inf"))
    for c in np.logspace(math.log10(c_lo), math.log10(c_hi), 61):
        tt, e = disturbance_res(t, i, r, c)
        m = (tt >= window[0]) & (tt <= window[1])
        ref = np.interp(tt[m], t_ref, e_ref)
        err = math.sqrt(np.mean((e[m] - ref) ** 2)) / max(np.max(np.abs(ref)), 1e-12)
        if err < best[1]:
            best = (float(c), float(err))
    return best
