"""Supplementary spacing variant: a fast and a slow memory trace, with a second slow resource
that gates writes into the slow trace. Reported in the text as a model that did NOT make the
best gap grow with the retention interval. Writes results/spacing_two_timescales.json."""
import numpy as np
from common import PC, save


def item_sim2(isis, RI, P2, mode="two", npres=4, pres_len=10, eta_f=0.15, eta_s=0.06,
              tau_r1=100., tau_r2=2000., kap1=0.04, kap2=0.03, tau_mf=300., tau_ms=20000., seed=0, k_drive=3.0):
    """mode: 'two' (both resources), 'fast_only' (slow resource held at 1), 'none' (both held at 1)."""
    isis = np.asarray(isis, float)
    S = len(isis)
    rng = np.random.default_rng(seed)
    starts = [np.zeros(S)]
    for k in range(1, npres):
        starts.append(starts[-1] + pres_len + isis)
    starts = np.stack(starts, 1).astype(int)
    t_end = starts[:, -1] + pres_len
    T = int(t_end.max() + RI) + 1
    mf = np.zeros(S); ms = np.zeros(S); v = np.full(S, -1.2); u = np.full(S, -0.62)
    r1 = np.ones(S); r2 = np.ones(S); test = np.full(S, np.nan); dt = 1.0 / P2["nsub"]
    for t in range(T):
        on = ((t >= starts) & (t < starts + pres_len)).any(1)
        m = np.minimum(mf + ms, 1.0)
        s = np.where(on, k_drive * (1 - m), 0.0)
        a1 = r1 if mode != "none" else np.ones(S)
        a2 = r2 if mode == "two" else np.ones(S)
        I = P2["I0"] + P2["g"] * a1 * s
        sf = np.zeros(S)
        for _ in range(P2["nsub"]):
            dv = v - v**3 / 3 - u + I
            du = P2["phi"] * (v + P2["a"] - P2["b"] * u)
            v = v + P2["speed"] * dt * dv
            u = u + P2["speed"] * dt * du
            sf += (v > P2["vth"]) * dt
        n = np.where(on, np.minimum(rng.poisson(P2["lam_b"] * sf * a1), P2["cap"]), 0)
        for j in range(int(n.max())):
            hit = n > j
            m = np.minimum(mf + ms, 1.0)
            mf = mf + eta_f * (1 - m) * hit
            ms = ms + eta_s * a2 * (1 - m) * hit
        if mode != "none":
            r1 = np.clip(r1 + (1 - r1) / tau_r1 - kap1 * P2["lam_b"] * sf * r1, 0, 1)
        if mode == "two":
            r2 = np.clip(r2 + (1 - r2) / tau_r2 - kap2 * n * r2, 0, 1)
        mf = mf - mf / tau_mf
        ms = ms - ms / tau_ms
        done = (t == t_end + RI)
        test[done] = np.minimum(mf + ms, 1.0)[done]
    return test


if __name__ == "__main__":
    isis = np.array([5, 20, 50, 100, 200, 400, 800, 1600, 3200, 6400])
    out = {"isis": isis.tolist()}
    for RI in (100, 1000, 10000):
        for mode in ("two", "fast_only", "none"):
            vals = np.stack([item_sim2(isis, RI, PC, mode=mode, seed=sd) for sd in range(20)])
            out[f"RI{RI}_{mode}"] = dict(mean=vals.mean(0).tolist(), sd=vals.std(0, ddof=1).tolist())
            print(f"RI{RI}_{mode}", np.round(vals.mean(0), 3), "best gap", isis[np.argmax(vals.mean(0))], flush=True)
    save(out, "spacing_two_timescales.json")
