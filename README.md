# Source-imbalance kickback in StrongARM comparators

Code and simulation data for the paper

> A. Saxena, R. Longkumer and N. Jaglan, "Source-Imbalance Kickback in StrongARM Comparators: Multi-Objective
> Sizing and a Delay-Wall Model," submitted, 2026.

When the two inputs of a dynamic comparator see unequal source resistances, as in
the last bit cycles of a SAR ADC's capacitive DAC, the common-mode clock kickback
becomes a differential error that can flip the decision. This repository sizes a
StrongARM comparator in SKY130 with NSGA-II under balanced and imbalanced
sources, and tests a simple charge-area model of which decisions survive:

    v_id * T_int  >  k * Q * ΔR        (k = 0.69)

where `T_int` is the comparator's integration time, `Q` the kickback charge
measured with an ideal source, and `ΔR` the source-resistance imbalance.

Everything is simulated with open-source tools: ngspice and the SkyWater SKY130 PDK.

## Requirements

| Tool | Version used for the paper |
|---|---|
| ngspice | 47 (version 34 or newer should work) |
| SKY130 PDK, installed with [ciel](https://github.com/fossi-foundation/ciel) | build `e7a6777d157a9d94c7ac757457b9e4309e9e9000` |
| Python | 3.10 or newer, with the packages in `requirements.txt` |

The paper's results were run on macOS (Apple M4). The code also runs on Linux.

```bash
pip install -r requirements.txt ciel
ciel enable --pdk-family sky130 e7a6777d157a9d94c7ac757457b9e4309e9e9000
export PDK_ROOT=~/.ciel
python scripts/01_check_setup.py          # checks ngspice, the PDK and the testbench
```

If the PDK is somewhere else, every script accepts `--pdk-lib /path/to/sky130.lib.spice`.

To check the code without a simulator, run the tests:

```bash
python -m pytest tests                    # 20 tests, uses a stand-in for ngspice
```

## Layout

| Path | Contents |
|---|---|
| `kbopt/` | testbench netlists, measurements, NSGA-II, Pareto and hypervolume code, analysis |
| `kbopt/config.py` | testbench settings, the source conditions, design variables and named designs |
| `scripts/01`–`14` | one script per experiment (below) |
| `make_figs.py` | draws Figs. 2–4 of the paper from the result files into `paper/figs/` |
| `results/` | the result files behind the paper |
| `tests/` | unit and integration tests |

## Testbench and decision rule

1.8 V supply, 1.0 V input common mode, 100 MHz clock, 50 ps edges, typical corner
at 27 °C and a 10 mV differential input unless stated. The sources (`kbopt/config.py`)
are a balanced 1 kΩ source, 2 kΩ/1 kΩ and 5 kΩ/1 kΩ, the reverse 1 kΩ/5 kΩ, and a
500 fF capacitive-DAC model with equal and 5:1 switch resistances. The 10:1 sources
are checked but not optimised for.

A decision is **correct** if the differential output crosses VDD/2 within 2.5 ns,
ends at 90% of VDD or more with the right sign, and both outputs reset above 95%
of VDD. A **wrong** decision ends with the wrong sign. A right-sign output that
is not complete within 2.5 ns is a **timing failure** ("slow").

## Reproducing the paper

| Paper | Script | Output |
|---|---|---|
| Sec. III, tail-length sweep | `03_sensitivity.py` | printed |
| Sec. IV, optimisation runs | `04_optimize.py` | `results/nsga2_*.csv`, `results/random_*.csv` |
| Sec. IV, fronts, hypervolume; Fig. 3 | `05_analyze.py` | `results/analysis_report.txt` |
| Table I | `14_paper_table.py` | `results/table1/paper_table.csv` |
| Fig. 2, DAC switch resistances | `08_switch_resistance.py` | `results/switch/switch_resistance.csv` |
| Sec. V and Fig. 4, charge-area model | `10_wall_model.py` | `results/wall/wall_model.csv` |
| Sec. VI-A, offset Monte Carlo | `09_offset_mc.py` | printed and CSV |
| Sec. VI-B, mismatch and decisions | `13_mismatch_decisions.py` | `results/mm_dec/mismatch_decisions.csv` |
| Sec. VI-C/D, corners and 1 mV inputs | `06_verify.py` | `verify_all.csv` |
| Sec. VI-E, 1.2 V supply | `04_optimize.py --vdd 1.2 --period 40e-9 --sources lowv` | `results/lowv/` |
| Sec. VI-F and Table II, JKU comparator | `11_jku_comparator.py` | `results/jku/` |
| Sec. VI-G, kickback cancellation | `12_cancellation.py` | `results/cancel/cancellation.csv` |

Typical commands:

```bash
# optimisation (Sec. IV): robust NSGA-II, energy-delay-only, random search
for seed in 1 2 3; do python scripts/04_optimize.py --mode robust --seed $seed --seed-baseline; done
python scripts/04_optimize.py --mode ed:R1k --seed 1
for seed in 1 2; do python scripts/04_optimize.py --mode robust --algo random --seed $seed; done
python scripts/05_analyze.py

# individual studies
python scripts/14_paper_table.py --out results              # ends with "TABLE I REPRODUCED"
python scripts/08_switch_resistance.py --out results/switch
python scripts/10_wall_model.py --runs results/nsga2_*.csv results/random_*.csv
python scripts/11_jku_comparator.py --out results/jku
python scripts/11_jku_comparator.py --out results/jku --wall
python scripts/12_cancellation.py --out results/cancel
python scripts/13_mismatch_decisions.py --out results/mm_dec

# figures
python make_figs.py
```

Each script explains its options with `--help` and in its opening comment. The
full optimisation takes several hours on a laptop; the other studies take minutes
to about an hour each.

## Second topology

`11_jku_comparator.py` simulates the comparator of the open, taped-out JKU SKY130
SAR ADC (M. Moser, JKU Linz, 2023; [iic-jku/SKY130_SAR-ADC1](https://github.com/iic-jku/SKY130_SAR-ADC1),
`adc_comp_circuit`), transcribed from its schematic without changes. It is a
two-stage dynamic comparator, not a StrongARM, and tests the charge-area model
with `k` not refitted.

## Limitations

Schematic-level simulation in one PDK; transistor noise is not included in the
transient runs; the DAC is modelled by its switch resistances, not as a full
converter. See the paper for details.

## Licence

MIT, see `LICENSE`. The SKY130 PDK is not included; it is distributed by SkyWater
and Google under the Apache 2.0 licence.
