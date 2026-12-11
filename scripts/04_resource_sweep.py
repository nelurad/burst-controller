"""How the resource's strength (kappa, tau_r) shapes the budget and its stability
(seed 303, 12 runs per environment). Writes results/resource_sweep.json."""
import numpy as np
from common import PC, ENVS, make_stream, simulate, uniform_schedule, save

if __name__ == "__main__":
    sweep = []
    for kap in (0.0, 0.005, 0.02):
        for tr in (100., 300., 1000.):
            P2 = dict(PC, kappa=kap, tau_r=tr)
            rates, ratios = [], []
            for name, e in ENVS.items():
                ws, ch = make_stream(e["kind"], seed=303, S=12, seg=e.get("seg", 1000))
                T = ws.shape[1]
                Pe = dict(P2, sigma=e["P"]["sigma"])
                o = simulate(ws, "controller", P=Pe, seed=3)
                cnt = o["ev"].sum(1)
                u = simulate(ws, "scheduled", P=Pe, schedule=uniform_schedule(cnt, T), seed=3)
                rates.append(cnt.mean() / T)
                ratios.append(float(np.median(o["exc"].mean(1) / u["exc"].mean(1))))
            sweep.append(dict(kappa=kap, tau_r=tr, rates=rates, budget_spread=max(rates) / min(rates),
                              mean_rate=float(np.mean(rates)), abrupt_ratio=ratios[0],
                              gradual_ratio=ratios[1], ratios=ratios))
            print(f"kappa {kap:<6} tau_r {tr:<6} mean rate {np.mean(rates):.3f} "
                  f"spread {max(rates) / min(rates):.2f} abrupt {ratios[0]:.2f} gradual {ratios[1]:.2f}")
    save(sweep, "resource_sweep.json")
