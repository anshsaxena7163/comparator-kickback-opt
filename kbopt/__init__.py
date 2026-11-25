"""kbopt - kickback-aware multi-objective sizing of a StrongARM dynamic comparator.

Modules (read them in this order):
    config.py      every number you may want to change
    netlist.py     writes the ngspice testbench for one candidate sizing
    sim.py         runs ngspice and reads the waveforms back
    metrics.py     turns waveforms into energy / delay / kickback numbers
    toy_model.py   first-order hand model (pipeline self-test + scaffold for the paper's theory)
    evaluate.py    sizing -> metrics at every source condition, with caching and CSV logging;
                   objectives and constraints for each experiment
    nsga2.py       the optimiser (NSGA-II) and the random-search baseline
    pareto.py      non-dominated filtering and exact hypervolume
    analysis.py    post-processing of the logs (fronts, cross-evaluation, design to a budget)
    plots.py       one figure style for everything
    cli.py         command-line options shared by the scripts
"""
