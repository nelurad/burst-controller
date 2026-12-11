"""Streams, the fast-slow controller, comparison policies and schedules.

PC holds the parameters locked on the tuning seeds."""

import numpy as np
# ---------------- environment streams ----------------
def make_stream(kind, T=6000, seg=1000, d=10, S=20, seed=0, D=1.5, drift_sd=0.004):
    rng = np.random.default_rng(seed)
    K = T // seg + 1
    W = rng.normal(0, D/np.sqrt(d), size=(S, K, d))
    t = np.arange(T); k = t // seg; frac = (t % seg) / seg
    if kind == "abrupt":
        ws = W[:, k, :]
    elif kind == "gradual":
        ws = W[:, k, :] * (1 - frac)[None, :, None] + W[:, k+1, :] * frac[None, :, None]
    elif kind == "mixed":
        walk = np.cumsum(rng.normal(0, drift_sd, size=(S, T, d)), axis=1)
        ws = 0.6 * W[:, k, :] + walk
    changes = np.arange(seg, T, seg) if kind in ("abrupt", "mixed") else np.array([], int)
    return ws.astype(np.float64), changes

P = dict(d=10, sigma=0.5, eta=0.08, tau_f=5., tau_s=100., g=0.6, I0=0.0,
         a=0.7, b=0.8, phi=0.08, speed=3.0, nsub=10,
         lam_floor=0.05, lam_b=1.0, kappa=0.02, tau_r=300., vth=1.0, cap=3,
         # Bayesian change-point detector (two-state filter on prediction errors)
         bayes_hazard=1/1000., bayes_exit=1/50., bayes_extra_var=4.5,
         # metaplastic reset (Iigaya-style): unexpected vs expected uncertainty
         meta_tau_E=500., meta_tau_c=30.)
PC = dict(P, I0=-0.3, lam_b=4.0, tau_f=10., g=1.0, kappa=0.005)   # locked on tuning seeds (seed 11)

def simulate(ws, policy, P=PC, seed=1, schedule=None, theta=None, record=False):
    """policy: controller | noresource | gate | gate_resource | bayes | metareset | scheduled"""
    S, T, d = ws.shape
    rng = np.random.default_rng(seed)
    w = np.zeros((S, d)); Lf = np.ones(S); Ls = np.ones(S)
    v = np.full(S, -1.2); u = np.full(S, -0.62); r = np.ones(S)
    pc = np.zeros(S); E = np.zeros(S); since = np.full(S, 1e9)
    exc = np.empty((S, T)); ev = np.zeros((S, T), int)
    rec = {k: np.empty((S, T)) for k in ("s", "v", "r", "I")} if record else None
    dt = 1.0 / P["nsub"]
    for t in range(T):
        wt = ws[:, t]
        x = rng.normal(size=(S, d)); y = (x * wt).sum(1) + P["sigma"] * rng.normal(size=S)
        delta2 = (y - (x * w).sum(1))**2
        Ls_prev = Ls.copy()
        Lf += (delta2 - Lf) / P["tau_f"]; Ls += (delta2 - Ls) / P["tau_s"]
        s = np.maximum(0.0, np.log(Lf / Ls)); I = s
        if policy in ("controller", "noresource"):
            rr = r if policy == "controller" else np.ones(S)
            I = P["I0"] + P["g"] * rr * s
            spike_frac = np.zeros(S)
            for _ in range(P["nsub"]):
                dv = v - v**3 / 3 - u + I
                du = P["phi"] * (v + P["a"] - P["b"] * u)
                v = v + P["speed"] * dt * dv; u = u + P["speed"] * dt * du
                spike_frac += (v > P["vth"]) * dt
            lam = P["lam_floor"] + P["lam_b"] * spike_frac * rr
            n = np.minimum(rng.poisson(lam), P["cap"])
            if policy == "controller":
                r = np.clip(r + (1 - r) / P["tau_r"] - P["kappa"] * P["lam_b"] * spike_frac * r, 0, 1)
        elif policy == "gate":
            lam = P["lam_floor"] + P["lam_b"] * (s > theta)
            n = np.minimum(rng.poisson(lam), P["cap"])
        elif policy == "gate_resource":
            on = (s > theta).astype(float)
            lam = P["lam_floor"] + P["lam_b"] * on * r
            n = np.minimum(rng.poisson(lam), P["cap"])
            r = np.clip(r + (1 - r) / P["tau_r"] - P["kappa"] * P["lam_b"] * on * r, 0, 1)
        elif policy == "bayes":
            # posterior that the target changed recently: two-state filter, stable vs post-change,
            # with the correct expected size of a change (an ideal-observer detector)
            pp = pc * (1 - P["bayes_exit"]) + (1 - pc) * P["bayes_hazard"]
            V0 = Ls_prev; V1 = Ls_prev + P["bayes_extra_var"]
            l0 = np.exp(-0.5 * delta2 / V0) / np.sqrt(V0); l1 = np.exp(-0.5 * delta2 / V1) / np.sqrt(V1)
            pc = pp * l1 / (pp * l1 + (1 - pp) * l0)
            lam = P["lam_floor"] + P["lam_b"] * (pc > theta)
            n = np.minimum(rng.poisson(lam), P["cap"]); I = pc
        elif policy == "metareset":
            # unexpected uncertainty U vs its usual size E; when U exceeds E by theta, plasticity
            # resets to its maximum and decays back (consolidation), as in Iigaya (2016)
            U = np.abs(np.log(Lf / Ls))
            fire = (U - E) > theta
            E += (U - E) / P["meta_tau_E"]
            since = np.where(fire, 0.0, since + 1)
            lam = P["lam_floor"] + P["lam_b"] * np.exp(-since / P["meta_tau_c"])
            n = np.minimum(rng.poisson(lam), P["cap"]); I = U
        elif policy == "scheduled":
            n = schedule[:, t]
        for j in range(int(n.max()) if n.size else 0):
            m = n > j
            if not m.any(): break
            xe = rng.normal(size=(S, d)); ye = (xe * wt).sum(1) + P["sigma"] * rng.normal(size=S)
            err = ye - (xe * w).sum(1)
            w = w + (P["eta"] * err * m)[:, None] * xe
        ev[:, t] = n
        exc[:, t] = ((w - wt)**2).sum(1)
        if record:
            rec["s"][:, t] = s; rec["v"][:, t] = v; rec["r"][:, t] = r; rec["I"][:, t] = I
    return dict(exc=exc, ev=ev, rec=rec)

def uniform_schedule(counts, T):
    sch = np.zeros((len(counts), T), int)
    for i, N in enumerate(counts):
        if N > 0:
            pos = np.floor((np.arange(N) + 0.5) * T / N).astype(int)
            np.add.at(sch[i], np.clip(pos, 0, T-1), 1)
    return sch

def oracle_schedule(counts, T, changes, floor=0.05, rate=1, cap=3):
    sch = np.zeros((len(counts), T), int)
    for i, N in enumerate(counts):
        nf = min(int(round(floor * T)), N)
        base = uniform_schedule([nf], T)[0]
        rem = N - nf
        if len(changes) and rem > 0:
            per = np.full(len(changes), rem // len(changes)); per[: rem % len(changes)] += 1
            for c, m in zip(changes, per):
                steps = int(np.ceil(m / rate)); seq = np.full(steps, rate); seq[-1] = m - rate*(steps-1)
                base[c:c+steps] += seq[: max(0, min(steps, T - c))]
        elif rem > 0:
            base = base + uniform_schedule([rem], T)[0]
        sch[i] = np.minimum(base, cap)
    return sch

def matched(ws, policy, target_mean, P2, seed, lo=0.0, hi=3.0, iters=14):
    """Bisection on the policy's threshold so mean events per run match target_mean."""
    for _ in range(iters):
        th = (lo + hi) / 2
        o = simulate(ws, policy, P=P2, theta=th, seed=seed)
        if o["ev"].sum(1).mean() > target_mean: lo = th
        else: hi = th
    return o, th
