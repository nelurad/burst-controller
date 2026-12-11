"""Spacing with one memory trace (Figure 3a).

One association is shown four times for 10 steps, separated by a gap, and tested a fixed
delay after the last presentation. During a presentation the trigger's input is retrieval
failure, s = 3(1 - m). Each plasticity event raises m by 15% of what remains; memory forgets
with a 3,000-step time constant; the resource drains faster than in the main model (0.04).

Writes results/spacing.json (retention: 20 seeds; event counts: 5 seeds).
"""
import numpy as np
from common import PC, save


def item_sim(isis, RI, P2, use_resource=True, npres=4, pres_len=10, eta_i=0.15, kap_i=0.04,
             tau_forget=3000., seed=0, k_drive=3.0):
    isis = np.asarray(isis, float)
    S = len(isis)
    rng = np.random.default_rng(seed)
    starts = [np.zeros(S)]
    for k in range(1, npres):
        starts.append(starts[-1] + pres_len + isis)
    starts = np.stack(starts, 1).astype(int)
    t_end = starts[:, -1] + pres_len
    T = int(t_end.max() + RI) + 1
    m = np.zeros(S); v = np.full(S, -1.2); u = np.full(S, -0.62); r = np.ones(S)
    test = np.full(S, np.nan); dt = 1.0 / P2["nsub"]; events = np.zeros(S)
    for t in range(T):
        on = ((t >= starts) & (t < starts + pres_len)).any(1)
        s = np.where(on, k_drive * (1 - m), 0.0)
        rr = r if use_resource else np.ones(S)
        I = P2["I0"] + P2["g"] * rr * s
        sf = np.zeros(S)
        for _ in range(P2["nsub"]):
            dv = v - v**3 / 3 - u + I
            du = P2["phi"] * (v + P2["a"] - P2["b"] * u)
            v = v + P2["speed"] * dt * dv
            u = u + P2["speed"] * dt * du
            sf += (v > P2["vth"]) * dt
        n = np.where(on, np.minimum(rng.poisson(P2["lam_b"] * sf * rr), P2["cap"]), 0)
        for j in range(int(n.max())):
            m = m + eta_i * (1 - m) * (n > j)
        events += n
        if use_resource:
            r = np.clip(r + (1 - r) / P2["tau_r"] - kap_i * P2["lam_b"] * sf * r, 0, 1)
        m = m - m / tau_forget
        hit = (t == t_end + RI)
        test[hit] = m[hit]
    return test, events


if __name__ == "__main__":
    isis = np.array([5, 20, 50, 100, 200, 400, 800, 1600, 3200])
    out = {"isis": isis.tolist()}
    for RI in (300, 3000):
        for res in (True, False):
            vals = np.stack([item_sim(isis, RI, PC, use_resource=res, seed=sd)[0] for sd in range(20)])
            evs = np.stack([item_sim(isis, RI, PC, use_resource=res, seed=sd)[1] for sd in range(5)])
            key = f"RI{RI}_{'resource' if res else 'noresource'}"
            out[key] = dict(mean=vals.mean(0).tolist(), sd=vals.std(0, ddof=1).tolist(), events=evs.mean(0).tolist())
            print(key, np.round(vals.mean(0), 3), "best gap", isis[np.argmax(vals.mean(0))])
    save(out, "spacing.json")
