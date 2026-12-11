"""Spacing with a three-trace cascade memory (Figure 3b, c).

Traces forget with time constants of 300, 3,000 and 30,000 steps; trace i learns only the
error left by traces 1..i (as in the multiscale context model of Mozer et al. 2009). The
simulation itself is in c/multiscale_memory.c, compiled here with gcc.

Policies (mode): 0 none (no resource), 1 fast_only (the circuit with its resource; recovery
100 steps), 2 multi (plus slow resources gating the slower traces), 3 fixed_rate (events at a
fixed Poisson rate during presentations, whatever the memory state).

Also runs a budget-matched control: the same number of updates as the circuit (mode 1),
spread evenly over the presentations.

Writes results/spacing_multiscale.json. Needs gcc.
"""
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from common import ROOT, PC, save

SRC = ROOT / "c" / "multiscale_memory.c"
BIN = ROOT / "c" / "multiscale_memory"
ARGS = [str(PC[k]) for k in ("I0", "g", "a", "b", "phi", "speed", "nsub", "vth", "lam_b", "cap")]
GAPS = [5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]
RIS = [100, 1000, 10000, 30000]
MODES = {0: "none", 1: "fast_only", 2: "multi", 3: "fixed_rate"}
S = 20


def run(job):
    gap, ri, mode, seed, lamfix = job
    out = subprocess.run([str(BIN), str(gap), str(ri), str(mode), str(seed), *ARGS, str(lamfix)],
                         capture_output=True, text=True, check=True).stdout.split()
    return float(out[0]), int(out[1])


def grid(jobs):
    with ThreadPoolExecutor(4) as ex:
        return list(ex.map(run, jobs))


if __name__ == "__main__":
    subprocess.run(["gcc", "-O3", "-o", str(BIN), str(SRC), "-lm"], check=True)
    # fixed rate = mean per-step event rate of the no-resource circuit during presentations
    r0 = grid([(g, ri, 0, sd, 0) for g in GAPS for ri in RIS for sd in range(S)])
    lamfix = np.mean([e for _, e in r0]) / (4 * 10)
    vals = grid([(g, ri, md, sd, lamfix) for g in GAPS for ri in RIS for md in MODES for sd in range(S)])
    ret = np.array([v for v, _ in vals]).reshape(len(GAPS), len(RIS), len(MODES), S)
    ev = np.array([e for _, e in vals]).reshape(len(GAPS), len(RIS), len(MODES), S)
    for j, ri in enumerate(RIS):
        for k, md in MODES.items():
            row = ret[:, j, k].mean(-1)
            print(f"RI{ri:>6} {md:>10}", np.round(row, 3), "best gap", GAPS[int(row.argmax())])
    # budget-matched control against the circuit with its resource (mode 1)
    evc = ev[:, :, 1].mean(-1)
    bmv = grid([(g, ri, 3, sd, evc[i, j] / 40.0) for i, g in enumerate(GAPS) for j, ri in enumerate(RIS)
                for sd in range(S)])
    bm = np.array([v for v, _ in bmv]).reshape(len(GAPS), len(RIS), S)
    bme = np.array([e for _, e in bmv]).reshape(len(GAPS), len(RIS), S)
    out = {"gaps": GAPS, "RIs": RIS, "modes": list(MODES.values()), "fixed_rate": lamfix,
           "mean_retention": ret.mean(-1).tolist(), "sem": (ret.std(-1, ddof=1) / np.sqrt(S)).tolist(),
           "mean_events": ev.mean(-1).tolist(), "per_seed_retention": ret.tolist(),
           "budget_matched_even_vs_fast_only": {"mean_retention": bm.mean(-1).tolist(),
                                                "mean_events": bme.mean(-1).tolist(),
                                                "per_seed_retention": bm.tolist()},
           "params": {"trace_tau": [300, 3000, 30000], "eta": [0.3, 0.1, 0.04],
                      "resource_tau": [100, 300, 3000], "kappa": [0.04, 0.03, 0.03],
                      "npres": 4, "pres_len": 10, "seeds": S,
                      "update_rule": "trace i learns from the error left by traces 1..i"}}
    save(out, "spacing_multiscale.json", indent=None)
