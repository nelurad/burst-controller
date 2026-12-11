"""Detectors from the literature, and how every policy's spending holds up in new environments.

(a) Bayesian change-point filter and metaplastic reset (after Iigaya 2016), each re-tuned
    on every test stream to the controller's budget (seed 101, 30 runs).
(b) Thresholds fixed once on the abrupt tuning seeds, then six environments (seed 202, 30 runs)
    for the controller, the surprise threshold ("gate"), the threshold with the resource
    ("gate_resource"), the controller without its resource, and both detectors.

The metaplastic reset's decay time tau_c is chosen on the tuning seeds from
{1, 3, 10, 30, 100, 300}; tau_c = 10 won.

Writes results/new_baselines_main.json and results/budget_transfer.json.
Run 02_main_results.py first.
"""
import numpy as np
from scipy.stats import wilcoxon
from common import PC, ENVS, make_stream, simulate, uniform_schedule, matched, load, save

RANGES = {"gate": (0.0, 3.0), "gate_resource": (0.0, 3.0), "bayes": (0.0, 1.0), "metareset": (0.0, 3.0)}


def transfer_row(ws, pol, P2, theta, T):
    o = simulate(ws, pol, P=P2, theta=theta, seed=7)
    cnt = o["ev"].sum(1)
    u = simulate(ws, "scheduled", P=P2, schedule=uniform_schedule(cnt, T), seed=7)
    return dict(events_per_step=float(cnt.mean() / T), mean_excess=float(o["exc"].mean()),
                ratio_to_budget_matched_uniform=float(np.median(o["exc"].mean(1) / u["exc"].mean(1))))


if __name__ == "__main__":
    R = load("main_results.json")
    ws_t, _ = make_stream("abrupt", seed=11, S=8)
    target = simulate(ws_t, "controller", P=PC, seed=5)["ev"].sum(1).mean()

    # metaplastic reset: choose tau_c on the tuning seeds
    best = None
    for tc in (1., 3., 10., 30., 100., 300.):
        o, th = matched(ws_t, "metareset", target, dict(PC, meta_tau_c=tc), seed=5)
        print("tau_c", tc, "tuning-seed excess", round(o["exc"].mean(), 3))
        if best is None or o["exc"].mean() < best[0]:
            best = (o["exc"].mean(), tc)
    tc = best[1]
    PM = dict(PC, meta_tau_c=tc)
    pars = {"gate": PC, "gate_resource": PC, "bayes": PC, "metareset": PM}

    # (a) re-tuned on each test stream
    newmain = {}
    for kind in ("abrupt", "gradual", "mixed"):
        ws, ch = make_stream(kind, seed=101, S=30)
        T = ws.shape[1]
        cnt = simulate(ws, "controller", P=PC, seed=5)["ev"].sum(1)
        base = np.array(R[kind]["uniform"]["per_seed"])
        ctrl = np.array(R[kind]["controller"]["per_seed"])
        newmain[kind] = {}
        for pol in ("bayes", "metareset"):
            lo, hi = RANGES[pol]
            o, th = matched(ws, pol, cnt.mean(), pars[pol], seed=5, lo=lo, hi=hi)
            per = o["exc"].mean(1)
            newmain[kind][pol] = dict(mean_excess=float(per.mean()), events_per_step=float(o["ev"].sum(1).mean() / T),
                                      theta=th, per_seed=per.tolist(),
                                      ratio_to_uniform_median=float(np.median(per / base)),
                                      wilcoxon_p_vs_uniform=float(wilcoxon(per, base).pvalue),
                                      wilcoxon_p_vs_controller=float(wilcoxon(per, ctrl).pvalue))
            if pol == "metareset":
                newmain[kind][pol]["tau_c"] = tc
        print(kind, {k: round(v["ratio_to_uniform_median"], 2) for k, v in newmain[kind].items()})
    save(newmain, "new_baselines_main.json", indent=None)

    # (b) thresholds fixed on the tuning seeds, then six environments
    fixed = {pol: matched(ws_t, pol, target, pars[pol], seed=5, lo=RANGES[pol][0], hi=RANGES[pol][1])[1]
             for pol in RANGES}
    transfer = {}
    for name, e in ENVS.items():
        ws, ch = make_stream(e["kind"], seed=202, S=30, seg=e.get("seg", 1000))
        T = ws.shape[1]
        row = {pol: transfer_row(ws, pol, e["P"], None, T) for pol in ("controller", "noresource")}
        for pol in RANGES:
            P2 = dict(e["P"], meta_tau_c=tc) if pol == "metareset" else e["P"]
            row[pol] = transfer_row(ws, pol, P2, fixed[pol], T)
        transfer[name] = row
        print(f"{name:28s}", {k: round(v["events_per_step"], 3) for k, v in row.items()})
    save(dict(theta=fixed["gate"], transfer=transfer, theta_gate_resource=fixed["gate_resource"],
              theta_bayes=fixed["bayes"], theta_metareset=fixed["metareset"], metareset_tau_c=tc),
         "budget_transfer.json")
    for pol in ("controller", "gate", "bayes", "metareset"):
        r = [transfer[n][pol]["events_per_step"] for n in ENVS]
        print(f"{pol:10s} spending {min(r):.3f}-{max(r):.3f}  max/min {max(r) / min(r):.2f}")
