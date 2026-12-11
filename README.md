# When should a learner burst? A fast-slow model of budget-limited plasticity

Code and results for the manuscript by Nelu D. Radpour (Florida State University).

A learner that cannot change all the time needs a rule for when to change. This repository implements a three-part circuit that decides, online, when to spend a limited budget of plasticity:

1. **Surprise.** The log ratio of a fast (10-step) and a slow (100-step) running average of squared prediction error, floored at zero.
2. **Fast excitable trigger.** A FitzHugh-Nagumo unit driven by surprise times the resource. While it fires, plasticity events arrive at a high rate.
3. **Slow resource.** Spent by each burst and restored with a 300-step time constant. It scales both the drive to the trigger and the event rate.

The learner is a linear regression updated by the delta rule; each plasticity event is one update. The scripts compare the circuit with schedules given the same number of updates and with detectors from the literature, and they test the circuit on the spacing effect.

## Setup

```bash
pip install -r requirements.txt   # numpy, scipy, matplotlib
```

`scripts/07_spacing_multiscale.py` also needs a C compiler (`gcc`).

## Reproducing the paper

Run the scripts in order from the `scripts/` folder. Each one writes a JSON file to `results/`. The files from the paper's runs are already there, so you can redraw the figures without rerunning anything.

| Script | What it does | Output | In the paper |
|---|---|---|---|
| `01_tuning_sweep.py` | Chooses the circuit's parameters on tuning seeds only | `tuning_sweep.json` | Model |
| `02_main_results.py` | Circuit vs. uniform, random and change-locked schedules, a re-tuned threshold, and the circuit without its resource (30 test seeds per stream) | `main_results.json`, `params_locked.json` | Results, Figure 2a |
| `03_detectors_and_transfer.py` | Bayesian change-point filter and metaplastic reset; spending of every policy across six environments with settings fixed on tuning seeds | `new_baselines_main.json`, `budget_transfer.json` | Results, Figure 2 |
| `04_resource_sweep.py` | Effect of resource strength on the budget and its stability | `resource_sweep.json` | Results |
| `05_spacing_single_trace.py` | Spacing with one memory trace | `spacing.json` | Figure 3a |
| `06_spacing_two_trace.py` | A two-trace, two-resource variant (does not make the best gap grow) | `spacing_two_timescales.json` | Results |
| `07_spacing_multiscale.py` | Spacing with a three-trace cascade memory, a fixed-rate control and a budget-matched control | `spacing_multiscale.json` | Figure 3b, c |
| `08_figures.py` | Draws Figures 1-3 | `figures/*.png` | Figures |

The full set takes roughly an hour on a laptop, mostly scripts 02 and 03.

## Seeds

Parameters were chosen on tuning seeds (stream seed 11, 8 runs) before any test seed was run. Main results use stream seed 101 (30 runs per stream); the budget-transfer environments use seed 202 (30 runs); the resource sweep uses seed 303 (12 runs). The spacing simulations use 20 seeds.

## Layout

```
src/model.py             streams, the circuit, comparison policies and schedules
c/multiscale_memory.c    the three-trace spacing simulation
scripts/                 one script per analysis (see table)
results/                 JSON results from the paper's runs
figures/                 Figures 1-3
```

## Notes

- Figure 1 re-runs one test stream to draw its traces.
- The C program is compiled without machine-specific flags, so a rerun of script 07 may differ from the saved results in the last digit.

## License

MIT. See `LICENSE`.
