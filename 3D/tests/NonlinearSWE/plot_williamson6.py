# Plots for williamson6.py: h and error on a lat/lon projection at the contour hours,
# l1, l2, linf errors of h and v vs the reference (every save_h hours), and the invariants (136)-(140).
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

axisfont = 14
titlefont = 18
legendfont = 12

here = Path(__file__).parent
d = np.load(here / "williamson6.npy", allow_pickle=True).item()
runs, ref, res = d["runs"], d["ref"], d["results"]
save_h, n_sub = d["save_h"], d["n_sub"]
n_saves = d["hours"] // save_h
contour_run = (4, 4)
lab = lambda run: rf"$n_I$={run[0]}, N={run[1]}"
ref_lab = rf"reference $n_I$={d['nI_ref']}, N={d['N_ref']}"
(here / "Figures").mkdir(exist_ok=True)

# --- h and error on a rectangular lat/lon projection (dlambda/dx = dtheta/dy) ---
LON, LAT = np.meshgrid(d["lon"], d["lat"])
hp = res[contour_run]["h_plot"]
err = {k: hp[k] - ref["h_plot"][k] for k in d["contour_hours"]}
lev_h = np.arange(8000, 10701, 200)
emax = max(np.abs(e).max() for e in err.values())
step = MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]).tick_values(0, emax)[1]
n = int(np.ceil(emax / step))
bands = step * (np.arange(-n, n) + 0.5)
ticks = step * np.concatenate([np.arange(-n, 0), np.arange(1, n + 1)])

fig, axes = plt.subplots(2, 3, figsize=(15, 6), sharex=True, sharey=True)
for col, k in enumerate(d["contour_hours"]):
    ax = axes[0, col]
    ax.contour(LON, LAT, hp[k], levels=lev_h, colors="tab:blue", linewidths=1.0)
    ax.contour(LON, LAT, ref["h_plot"][k], levels=lev_h, colors="tab:orange",
               linewidths=0.7, linestyles="dashed")
    ax.set_title(f"$h$, t = {k} h", fontsize=16)
    ax = axes[1, col]
    cf = ax.contourf(LON, LAT, err[k], levels=bands, extend="both", cmap="RdBu_r")
    ax.set_title(f"$h - h_{{ref}}$, t = {k} h", fontsize=16)
for ax in axes.ravel():
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-180, 181, 60)); ax.set_yticks(np.arange(-90, 91, 30))
for ax in axes[1]:
    ax.set_xlabel("longitude [deg]", fontsize=axisfont)
for ax in axes[:, 0]:
    ax.set_ylabel("latitude [deg]", fontsize=axisfont)
fig.colorbar(cf, ax=axes, ticks=ticks, label="error [m] (bottom row)", shrink=0.45, anchor=(0, 0))
fig.suptitle(f"Rossby-Haurwitz wave, {lab(contour_run)} (solid), {ref_lab} (dashed), "
             f"interval {lev_h[1] - lev_h[0]:.0f} m", fontsize=titlefont)
fig.savefig(here / "Figures" / "williamson6_contours.png", dpi=150, bbox_inches="tight")

# --- l1, l2, linf errors of h and v vs the reference, sampled every save_h hours ---
t_save = np.arange(n_saves + 1) * save_h
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
names = [r"$l_1(h)$", r"$l_2(h)$", r"$l_\infty(h)$",
         r"$l_1(\mathbf{v})$", r"$l_2(\mathbf{v})$", r"$l_\infty(\mathbf{v})$"]
for run in runs:
    for i, ax in enumerate(axes.ravel()):
        ax.semilogy(t_save, res[run]["err"][:, i], "o-", ms=3, label=lab(run))
for ax, name in zip(axes.ravel(), names):
    ax.set_title(name, fontsize=titlefont)
    ax.grid(True, which="both", alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel("time [h]", fontsize=axisfont)
for ax in axes[:, 0]:
    ax.set_ylabel("Error", fontsize=axisfont)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=len(runs), fontsize=legendfont)
fig.suptitle(f"Rossby-Haurwitz wave, errors vs {ref_lab}", fontsize=titlefont)
fig.tight_layout(rect=(0, 0.05, 1, 1))  # room for the legend below
fig.savefig(here / "Figures" / "williamson6_errors.png", dpi=150)

# --- invariants (136)-(140): normalised (135) for mass, energy, enstrophy; raw for vorticity, divergence ---
def curves(inv):
    out = (inv[:, :3] - inv[0, :3]) / inv[0, :3]
    return np.column_stack([out, inv[:, 3:]])

t_sub = np.arange(n_saves * n_sub + 1) * save_h / n_sub
titles = ["Mass", "Total energy", "Potential enstrophy"]
fig, axes = plt.subplots(1, 3, figsize=(10, 4), sharex=True)
for run in runs:
    c = curves(res[run]["inv"])
    for i, ax in enumerate(axes):
        ax.plot(t_sub, c[:, i], label=lab(run))
c = curves(ref["inv"])
for i, ax in enumerate(axes):
    ax.plot(t_save, c[:, i], "k.", label=ref_lab)
    ax.set_title(titles[i], fontsize=16)
    ax.set_xlabel("time [h]", fontsize=axisfont)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel(r"$I_i$ (normalised for $i \leq 3$)", fontsize=axisfont)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(runs) + 1, fontsize=10)
fig.suptitle("Rossby-Haurwitz wave, global invariants", fontsize=titlefont)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig(here / "Figures" / "williamson6_invariants.png", dpi=150)
plt.show()
