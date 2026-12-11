"""Main comparison on test seeds (seed 101, 30 runs per stream): the controller against
uniform, random and change-locked schedules given the same number of events, a surprise
threshold re-tuned to the same budget, and the controller without its resource.

Writes results/main_results.json and results/params_locked.json.
"""
import numpy as np
from scipy.stats import wilcoxon
from common import PC, make_stream, simulate, uniform_schedule, oracle_schedule, matched, save


def best_lock(P2):
    """Shape of the change-locked schedule, chosen on the tuning seeds."""
    ws, ch = make_stream("abrupt", seed=11, S=8)
    T = ws.shape[1]
    cnt = simulate(ws, "controller", P=P2)["ev"].sum(1)
    best = None
    for rate in (1, 2, 3):
        for fl in (0.0, 0.02, 0.04, 0.06):
            o = simulate(ws, "scheduled", P=P2, schedule=oracle_schedule(cnt, T, ch, floor=fl, rate=rate))
            m = o["exc"].mean()
            if best is None or m < best[0]:
                best = (m, rate, fl)
    return best


if __name__ == "__main__":
    save(PC, "params_locked.json")
    bl = best_lock(PC)
    print("change-locked shape chosen on tuning seeds: rate", bl[1], "floor", bl[2])
    results, S = {}, 30
    for kind in ("abrupt", "gradual", "mixed"):
        ws, ch = make_stream(kind, seed=101, S=S)
        T = ws.shape[1]
        c = simulate(ws, "controller", P=PC, seed=5)
        cnt = c["ev"].sum(1)
        res = dict(controller=c,
                   uniform=simulate(ws, "scheduled", P=PC, schedule=uniform_schedule(cnt, T), seed=5),
                   noresource=simulate(ws, "noresource", P=PC, seed=5))
        rng = np.random.default_rng(9)
        rnd = np.zeros((S, T), int)
        for i, N in enumerate(cnt):
            np.add.at(rnd[i], rng.integers(0, T, N), 1)
        res["random"] = simulate(ws, "scheduled", P=PC, schedule=np.minimum(rnd, PC["cap"]), seed=5)
        res["gate"], th = matched(ws, "gate", cnt.mean(), PC, seed=5)
        if len(ch):
            res["change_locked"] = simulate(ws, "scheduled", P=PC,
                                            schedule=oracle_schedule(cnt, T, ch, floor=bl[2], rate=bl[1]), seed=5)
        summ = {}
        for k, o in res.items():
            per = o["exc"].mean(1)
            summ[k] = dict(mean_excess=float(per.mean()), sd=float(per.std(ddof=1)),
                           events_per_step=float(o["ev"].sum(1).mean() / T), per_seed=per.tolist())
        b = np.array(summ["uniform"]["per_seed"])
        for k in res:
            if k == "uniform":
                continue
            a = np.array(summ[k]["per_seed"])
            summ[k]["ratio_to_uniform_median"] = float(np.median(a / b))
            summ[k]["wilcoxon_p_vs_uniform"] = float(wilcoxon(a, b).pvalue)
        summ["gate_theta"] = th
        if len(ch):
            mask = np.zeros(T, bool)
            for cc in ch:
                mask[cc:cc + 100] = True
            summ["controller_share_events_first100_after_change"] = float(c["ev"][:, mask].sum() / c["ev"].sum())
            summ["time_share_first100"] = float(mask.mean())
        results[kind] = summ
        print(kind, {k: (round(v["mean_excess"], 3), round(v.get("ratio_to_uniform_median", 1), 2))
                     for k, v in summ.items() if isinstance(v, dict)})
    save(results, "main_results.json", indent=None)
