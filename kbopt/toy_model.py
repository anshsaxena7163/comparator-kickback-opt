"""
toy_model.py - a first-order hand model of the StrongARM testbench.

READ THIS FIRST
---------------
This is NOT a substitute for SPICE and its numbers must never appear in the
paper as results. It exists for two reasons:

  1. Self-test. `--backend toy` lets you run the whole pipeline (optimiser,
     logging, analysis, plots) in seconds, before ngspice and the PDK work.
  2. Scaffold for your analytical section. The kickback part below is the
     "crossover" idea you will want to derive properly and then check against
     simulation:

         a charge dQ is pushed onto the input node over a time t_tr.
         The node has capacitance C_node and sees the source resistance Rs,
         so tau = Rs * C_node.

             V_peak = (dQ / C_node) * (tau / t_tr) * (1 - exp(-t_tr / tau))

         tau << t_tr  (low Rs):   V_peak ~ Rs * dQ / t_tr
                                  -> proportional to Rs, to the coupling
                                     capacitance AND to how fast the internal
                                     nodes move. Slower designs kick less.
         tau >> t_tr  (high Rs):  V_peak ~ dQ / C_node
                                  -> a capacitive divider. Speed no longer
                                     matters, and because dQ and C_node both
                                     grow with the input-pair width, neither
                                     does that width (unless extra capacitance
                                     hangs on the node).

     If real simulations show the same change of behaviour, the best sizing
     depends on the source impedance - which is the paper's hypothesis.
     If they do not, you have learned that early (see 03_sensitivity.py).

Every coefficient below is a round number for a generic 130 nm process. They
are not SKY130 values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

from .config import TB, Source


@dataclass(frozen=True)
class ToyParams:
    cg: float = 1.3e-15      # F per um of width: gate-channel capacitance (Cox * L at L = 0.15 um)
    cov: float = 0.3e-15     # F per um: gate-drain / gate-source overlap
    cj: float = 0.6e-15      # F per um: drain junction
    kn: float = 120e-6       # A/V^2: NMOS  mu*Cox, derated for velocity saturation
    kp: float = 45e-6        # A/V^2: PMOS
    vthn: float = 0.5
    vthp: float = 0.5
    beta_dm: float = 0.3     # peak (V_P - V_Q) during a decision, as a fraction of VDD
    k_couple: float = 0.03   # fraction of the coupled charge that actually reaches the input (round number)
    c_wire: float = 1e-15    # F: fixed wiring capacitance on each comparator input


def crossover_peak(dq: float, c_node: float, rs: float, t_tr: float) -> float:
    """Peak voltage when charge dq is injected over t_tr into (rs || c_node)."""
    tau = rs * c_node
    if tau <= 0:
        return 0.0
    x = t_tr / tau
    if x < 1e-9:
        return dq / c_node
    return (dq / c_node) * (1.0 - math.exp(-x)) / x


def _peak(dq: float, c_in: float, src: Source, side: str, t_tr: float) -> float:
    """Peak disturbance on one input for a charge dq pushed over t_tr."""
    r = src.rs if side == "p" else src.r_neg
    if src.kind == "ideal":
        return 0.0
    if src.kind == "res":
        return crossover_peak(dq, c_in + src.c, r, t_tr)
    if src.kind == "cap":
        return dq / (c_in + src.c)
    # sar: the array capacitor in series with the switch resistance. Fast
    # charge sees R (crossover); what is left after that sits on the capacitor.
    fast = crossover_peak(dq, c_in, r, t_tr)
    return max(fast, dq / (c_in + src.c))


def toy_metrics(w: Dict[str, float], src: Source, tb: TB, p: ToyParams = ToyParams()) -> Dict[str, float]:
    win, wt, wn, wp, wro, wri = (w[k] for k in ("w_in", "w_tail", "w_ln", "w_lp", "w_rso", "w_rsi"))
    lin, lt = w.get("l_in", tb.l_n), w.get("l_tail", tb.l_n)
    vdd, ln, lp = tb.vdd, tb.l_n, tb.l_p
    cg_in = p.cg * lin / 0.15                          # gate capacitance per um width scales with L
    cg_t = p.cg * lt / 0.15

    # ---- node capacitances ----------------------------------------------
    c_p = (p.cj + p.cov) * (win + wn + wri)                               # nodes P and Q
    c_o = tb.c_load + (p.cj + p.cov) * (wn + wp + wro) + p.cg * (wn + wp)  # each output
    c_t = p.cj * (wt + 2 * win)                                           # tail node
    c_clk = (cg_t + 2 * p.cov) * wt + (p.cg + 2 * p.cov) * (2 * wro + 2 * wri)
    c_gd = p.cov * win                                                    # input gate to P/Q
    c_gs = (2.0 / 3.0 * cg_in + p.cov) * win                              # input gate to tail
    c_in = c_gs + c_gd + p.c_wire                                         # one comparator input

    # ---- tail current: input pair in saturation, in series with the tail switch
    r_tail = 1.0 / (p.kn * (wt / lt) * (vdd - p.vthn))
    i = 0.0
    for _ in range(40):                                                   # fixed-point iteration
        vov = max(tb.vcm - p.vthn - i * r_tail, 0.0)
        i = 0.5 * i + 0.5 * p.kn * (win / lin) * vov ** 2                 # both halves together
    i = max(i, 1e-9)
    vov = max(tb.vcm - p.vthn - i * r_tail, 1e-3)
    gm_in = p.kn * (win / lin) * vov

    # ---- delay: three phases (Razavi's description of the StrongARM) ------
    t1 = c_p * p.vthn / (i / 2)                       # P, Q fall until M3, M4 turn on
    t2 = c_o * p.vthp / (i / 2)                       # outputs fall until M5, M6 turn on
    gm_latch = math.sqrt(2 * p.kn * (wn / ln) * i / 2) + p.kp * (wp / lp) * 0.3
    tau_reg = c_o / gm_latch
    dv0 = max(abs(tb.vid) * gm_in * (t1 + t2) / (c_p + c_o), 1e-6)
    t3 = tau_reg * max(math.log((vdd / 2) / dv0), 0.0)
    delay = tb.t_edge / 2 + t1 + t2 + t3

    # ---- energy ------------------------------------------------------------
    e_vdd = vdd ** 2 * (2 * c_p + c_o) + vdd * c_t * (tb.vcm - p.vthn)
    e_clk = vdd ** 2 * c_clk

    # ---- kickback ------------------------------------------------------------
    # clock kickback: the tail node falls by about (Vcm - Vth) when M0 turns
    # on, coupling through Cgs. How fast it falls is set by the tail switch:
    # a long or narrow tail falls slowly (Yuan's fix).
    dq_clk = p.k_couple * c_gs * max(tb.vcm - p.vthn, 0.0)
    t_clk = tb.t_edge + 4.0 * c_t * r_tail
    # output kickback: P, Q swing to ground through Cgd, slightly unequally
    dq_out_cm = p.k_couple * c_gd * vdd
    dq_out_dm = p.k_couple * c_gd * p.beta_dm * vdd
    t_out = t1 + t2 + t3

    clk_p, clk_n = _peak(dq_clk, c_in, src, "p", t_clk), _peak(dq_clk, c_in, src, "n", t_clk)
    out_p, out_n = _peak(dq_out_cm, c_in, src, "p", t_out), _peak(dq_out_cm, c_in, src, "n", t_out)
    kb_clk = abs(clk_p - clk_n) + 0.02 * max(clk_p, clk_n)               # small residue from vid
    kb_out = _peak(dq_out_dm, c_in, src, "p", t_out) + abs(out_p - out_n)
    cm = max(clk_p, clk_n, out_p, out_n)
    dm = max(kb_clk, kb_out)
    # both inputs dip at the clock edge; the input with the larger impedance
    # dips more. Against the decision when that is the HIGHER input.
    against = max(0.0, (clk_p - clk_n) * (1 if tb.vid >= 0 else -1)) + 0.02 * max(clk_p, clk_n)
    flip = 1.0 if against > abs(tb.vid) else 0.0
    if src.kind == "res":
        tau = max(src.rs, src.r_neg) * (c_in + src.c)
        res = dm * math.exp(-(tb.period - t_out) / tau) if tau > 0 else 0.0
        pre = res
    elif src.kind == "ideal":
        res = pre = 0.0
    else:
        res, pre = 0.05 * dm, 0.0                    # placeholder: reset undoes most of it

    return {
        "energy": e_vdd + e_clk, "e_vdd": e_vdd, "e_clk": e_clk, "delay": delay,
        "kb_dm_pk": dm, "kb_cm_pk": cm, "kb_dm_dec": max(kb_clk, 0.8 * kb_out),
        "kb_clk": kb_clk, "kb_out": kb_out, "kb_against": against, "flip": flip,
        "kb_pre": pre, "kb_res": res,
        "vod_end": vdd if delay < tb.period / 2 and not flip else 0.0,
        "vrst_min": vdd,
    }
