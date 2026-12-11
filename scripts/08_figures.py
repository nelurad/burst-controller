"""Draw Figures 1-3 from the saved results (Figure 1 re-runs one test stream).
Writes figures/fig1_anatomy.png, fig2_performance.png, fig3_spacing.png."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import PC, FIGURES, make_stream, simulate, uniform_schedule, load

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
COL = {"controller": "#0072B2", "change_locked": "#7f7f7f", "gate": "#E69F00", "bayes": "#CC79A7",
       "metareset": "#009E73"}
LAB = {"controller": "Fast-slow circuit", "change_locked": "Change-locked (knows change times)",
       "gate": "Surprise threshold (re-tuned)", "bayes": "Bayesian change-point (re-tuned)",
       "metareset": "Metaplastic reset (re-tuned)"}


def letter(ax, s, dx=-0.15):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def runs(mask):
    idx = np.flatnonzero(mask)
    return np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)


def figure1():
    ws, ch = make_stream("abrupt", seed=101, S=30)
    c = simulate(ws, "controller", P=PC, seed=5, record=True)
    cnt = c["ev"].sum(1)
    u = simulate(ws, "scheduled", P=PC, schedule=uniform_schedule(cnt, ws.shape[1]), seed=5)
    i, t0, t1 = 0, 1800, 3300
    tt = np.arange(t0, t1)
    a_, b_, phi = PC["a"], PC["b"], PC["phi"]
    Igrid = np.linspace(-0.5, 1.7, 221)
    veq = np.array([np.roots([-1 / 3, 0, 1 - 1 / b_, I - a_ / b_]) for I in Igrid])
    veq = np.array([r[np.abs(r.imag) < 1e-9].real.max() for r in veq])
    stable = (1 - veq**2 - phi * b_) < 0
    vmin = np.full_like(Igrid, np.nan); vmax = np.full_like(Igrid, np.nan)
    for j, I in enumerate(Igrid):
        v, w, vs = 0.5, 0.0, []
        for k in range(12000):
            v, w = v + 0.05 * (v - v**3 / 3 - w + I), w + 0.05 * phi * (v + a_ - b_ * w)
            if k > 8000:
                vs.append(v)
        if np.ptp(vs) > 0.2:
            vmin[j], vmax[j] = min(vs), max(vs)
    osc = ~np.isnan(vmin)
    fig = plt.figure(figsize=(7.2, 4.6))
    gs = fig.add_gridspec(4, 2, width_ratios=[2.1, 1], hspace=0.25, wspace=0.36)
    axs = [fig.add_subplot(gs[k, 0]) for k in range(4)]
    axs[0].plot(tt, u["exc"][i, t0:t1], color="#64748b", lw=1, label="Even spacing")
    axs[0].plot(tt, c["exc"][i, t0:t1], color="#c2410c", lw=1.2, label="Controller")
    axs[0].set_ylabel("Excess\nloss"); axs[0].legend(loc="upper center", ncol=2)
    axs[0].set_title("Bursts follow each change")
    axs[1].plot(tt, c["rec"]["s"][i, t0:t1], color="k", lw=0.8); axs[1].set_ylabel("Surprise\ns")
    axs[2].plot(tt, c["rec"]["v"][i, t0:t1], color="#c2410c", lw=0.6); axs[2].set_ylabel("Trigger\nv")
    axs[3].plot(tt, c["rec"]["r"][i, t0:t1], color="#1d4ed8", lw=1.2); axs[3].set_ylabel("Resource\nr")
    axs[3].set_ylim(0, 1.15); axs[3].vlines(tt[c["ev"][i, t0:t1] > 0], 1.04, 1.13, color="k", lw=0.4)
    axs[3].set_xlabel("Time (samples)")
    for a in axs:
        for cc in ch:
            if t0 < cc < t1:
                a.axvline(cc, color="#d1d5db", lw=0.8, zorder=0)
    for a in axs[:-1]:
        a.set_xticklabels([])
    for a, L in zip(axs, "abcd"):
        letter(a, L, -0.13)
    ax = fig.add_subplot(gs[:, 1])
    ax.fill_between(Igrid, np.where(osc, vmin, np.nan), np.where(osc, vmax, np.nan), color="#fde7d9", lw=0)
    ax.plot(Igrid[osc], vmax[osc], color="#c2410c", lw=1); ax.plot(Igrid[osc], vmin[osc], color="#c2410c", lw=1)
    for seg in runs(stable):
        ax.plot(Igrid[seg], veq[seg], color="k", lw=1.2)
    for seg in runs(~stable):
        ax.plot(Igrid[seg], veq[seg], color="k", lw=1, ls="--")
    ax.plot(c["rec"]["I"][i, t0:t1], c["rec"]["v"][i, t0:t1], color="#1d4ed8", lw=0.4, alpha=0.6)
    ax.axvline(Igrid[osc].min(), color="#9ca3af", lw=0.8, ls=":")
    ax.set_xlabel("Input I = I0 + g r s"); ax.set_ylabel("Trigger v"); ax.set_title("Fast subsystem")
    ax.set_xlim(-0.5, 1.7); ax.set_ylim(-2.5, 2.6); letter(ax, "e", -0.3)
    fig.savefig(FIGURES / "fig1_anatomy.png"); plt.close(fig)


def figure2():
    R, NB, BT = load("main_results.json"), load("new_baselines_main.json"), load("budget_transfer.json")
    streams = ["abrupt", "gradual", "mixed"]
    pols = ["controller", "change_locked", "gate", "bayes", "metareset"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.5))
    ax = axes[0]; rng = np.random.default_rng(0)
    for si, st in enumerate(streams):
        base = np.array(R[st]["uniform"]["per_seed"])
        for pi, k in enumerate(pols):
            src = R[st] if k in R[st] else NB[st].get(k) and NB[st]
            x = si + (pi - 2) * 0.16
            if not src or k not in src:
                ax.text(x, 0.19, "n/a", ha="center", fontsize=7, color=COL[k]); continue
            y = np.array(src[k]["per_seed"]) / base
            ax.scatter(x + rng.uniform(-0.035, 0.035, len(y)), y, s=3.5, color=COL[k], alpha=0.45, lw=0)
            ax.plot([x - 0.06, x + 0.06], [np.median(y)] * 2, color=COL[k], lw=2)
    ax.axhline(1, color="k", lw=0.6); ax.set_yscale("log")
    ax.set_yticks([0.25, 0.5, 1, 2]); ax.set_yticklabels(["0.25", "0.5", "1", "2"]); ax.minorticks_off()
    ax.set_ylim(0.15, 3.0); ax.set_xticks(range(3)); ax.set_xticklabels(["Abrupt", "Gradual", "Mixed"])
    ax.set_ylabel("Excess loss relative to\neven spacing (same events)")
    ax.set_title("Detectors win when tuned to each stream")
    for k in pols:
        ax.plot([], [], color=COL[k], lw=2, label=LAB[k])
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    ax = axes[1]
    envs = list(BT["transfer"]); yy = np.arange(len(envs))[::-1]
    for j, e in enumerate(envs):
        xs = [BT["transfer"][e][k]["events_per_step"] for k in ("controller", "gate", "bayes", "metareset")]
        ax.plot([min(xs), max(xs)], [yy[j]] * 2, color="#d1d5db", lw=1, zorder=1)
    for k in ("controller", "gate", "bayes", "metareset"):
        ax.scatter([BT["transfer"][e][k]["events_per_step"] for e in envs], yy, color=COL[k], s=14, zorder=3)
    ax.axvline(BT["transfer"][envs[0]]["controller"]["events_per_step"], color="#9ca3af", lw=0.6, ls=":")
    ax.set_yticks(yy); ax.set_yticklabels(["Abrupt", "Gradual", "Mixed", "Noisier", "Quieter", "4x changes"])
    ax.set_xlabel("Plasticity events per step"); ax.set_xlim(0.06, 0.3)
    ax.set_title("Only the circuit holds its budget")
    letter(axes[0], "a"); letter(axes[1], "b", -0.55)
    fig.savefig(FIGURES / "fig2_performance.png"); plt.close(fig)


def figure3():
    SP, MS = load("spacing.json"), load("spacing_multiscale.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw=dict(wspace=0.55))
    ax = axes[0]
    for ri, ls in ((300, "-"), (3000, "--")):
        ax.plot(SP["isis"], SP[f"RI{ri}_resource"]["mean"], ls, color=COL["controller"], marker="o", ms=3, lw=1.5)
        ax.plot(SP["isis"], SP[f"RI{ri}_noresource"]["mean"], ls, color="#9ca3af", marker="o", ms=3, lw=1.2)
    ax.set_xscale("log"); ax.set_xlabel("Gap (steps)"); ax.set_ylabel("Retention at test")
    ax.set_title("One trace: gap fixed")
    ax.plot([], [], color=COL["controller"], lw=1.5, label="With resource")
    ax.plot([], [], color="#9ca3af", lw=1.2, label="No resource")
    ax.plot([], [], "k-", lw=1, label="Test after 300"); ax.plot([], [], "k--", lw=1, label="Test after 3,000")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.22))
    ax = axes[1]; mr = np.array(MS["mean_retention"])[:, :, 1]; gaps = MS["gaps"]
    for j, ri in enumerate(MS["RIs"]):
        col = {1000: "#9ecae1", 10000: "#4292c6", 30000: "#08306b"}.get(ri)
        if col is None:
            continue
        ax.plot(gaps, mr[:, j] / mr[:, j].max(), color=col, marker="o", ms=3, lw=1.5, label=f"Test after {ri:,}")
        ax.plot([gaps[int(mr[:, j].argmax())]], [1.0], marker="v", color=col, ms=6, zorder=4)
    ax.set_xscale("log"); ax.set_xlabel("Gap (steps)"); ax.set_ylabel("Retention / its best value")
    ax.set_ylim(0.3, 1.08); ax.set_title("Cascade: best gap grows")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.22))
    ax = axes[2]; j = MS["RIs"].index(10000); ev = np.array(MS["mean_events"])
    ax.plot(gaps, ev[:, j, 1], color=COL["controller"], marker="o", ms=3, lw=1.5, label="Circuit")
    ax.axhline(ev[:, j, 3].mean(), color="#9ca3af", lw=1.2, label="Fixed rate")
    ax.set_xscale("log"); ax.set_xlabel("Gap (steps)"); ax.set_ylabel("Updates over 4 episodes")
    ax.set_ylim(0, 32); ax.set_title("Massed repeats get few updates")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.22))
    for a, L in zip(axes, "abc"):
        letter(a, L, -0.3)
    fig.savefig(FIGURES / "fig3_spacing.png"); plt.close(fig)


if __name__ == "__main__":
    figure1(); figure2(); figure3()
    print("figures written to", FIGURES)
