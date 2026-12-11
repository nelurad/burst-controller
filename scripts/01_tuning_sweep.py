"""Choose the controller's parameters on tuning seeds (seed 11, 8 runs) only.

Writes results/tuning_sweep.json. The locked parameters (PC in src/model.py) are
I0 = -0.3, lambda_b = 4, tau_f = 10, g = 1, kappa = 0.005.
"""
import itertools
from common import P, make_stream, simulate, uniform_schedule, oracle_schedule, save


def score(P2, seed=11, S=8):
    out = {}
    for kind in ("abrupt", "gradual"):
        ws, ch = make_stream(kind, seed=seed, S=S)
        T = ws.shape[1]
        c = simulate(ws, "controller", P=P2)
        cnt = c["ev"].sum(1)
        u = simulate(ws, "scheduled", P=P2, schedule=uniform_schedule(cnt, T))
        out[kind] = (c["exc"].mean(), u["exc"].mean(), cnt.mean() / T)
        if kind == "abrupt":
            o = simulate(ws, "scheduled", P=P2, schedule=oracle_schedule(cnt, T, ch, floor=P2["lam_floor"]))
            out["orc"] = o["exc"].mean()
    a, g = out["abrupt"], out["gradual"]
    return dict(rate=round(a[2], 3), ab_ratio=round(a[0] / a[1], 3),
                gain_recov=round((a[1] - a[0]) / (a[1] - out["orc"]), 3),
                gr_ratio=round(g[0] / g[1], 3), gr_rate=round(g[2], 3))


if __name__ == "__main__":
    rows = []
    for I0, lb, tf, g in itertools.product((0.0, -0.3), (2.0, 4.0), (5., 10.), (1.0, 2.0)):
        # kappa scaled so that one burst step costs the same resource
        P2 = dict(P, I0=I0, lam_b=lb, tau_f=tf, g=g, kappa=0.02 / lb)
        r = score(P2)
        r.update(I0=I0, lam_b=lb, tau_f=tf, g=g)
        rows.append(r)
        print(r)
    rows.sort(key=lambda r: -r["gain_recov"])
    save(rows, "tuning_sweep.json")
