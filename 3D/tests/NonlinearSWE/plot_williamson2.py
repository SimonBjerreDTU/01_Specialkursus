# Plots for williamson2.py: error measures vs time for each alpha, mass error,
# the h error field at t = T, and p- and h-convergence at t = T.
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

axisfont = 14
titlefont = 18
legendfont = 12

here = Path(__file__).parent
d = np.load(here / "williamson2.npy", allow_pickle=True).item()
t = d["times"] / 86400
T_days = d["T"] / 86400
labels = {0.0: r"$\alpha=0$", 0.05: r"$\alpha=0.05$",
          np.pi / 2 - 0.05: r"$\alpha=\pi/2-0.05$", np.pi / 2: r"$\alpha=\pi/2$"}
label = lambda alpha: labels.get(alpha, f"{alpha:.3f}")
(here / "Figures").mkdir(exist_ok=True)

# --- error norms (82)-(84) vs time (t = 0 skipped: the error is exactly zero) ---
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
for alpha in d["alphas"]:
    h = d["hist"][alpha]
    for ax, key in zip(axes, ["l1", "l2", "linf"]):
        ax.semilogy(t[1:], h[key][1:], label=label(alpha))
for ax, name in zip(axes, [r"$l_1(h)$", r"$l_2(h)$", r"$l_\infty(h)$"]):
    ax.set_title(name, fontsize=titlefont)
    ax.set_xlabel("time [days]", fontsize=axisfont)
    ax.grid(True, which="both", alpha=0.3)
axes[0].set_ylabel("Error", fontsize=axisfont)
axes[0].legend()
fig.suptitle(f"Williamson test 2, $n_I$={d['nI_hist']}, N={d['N_hist']}", fontsize=titlefont)
fig.tight_layout()
fig.savefig(here / "Figures" / "williamson2_errors.png", dpi=150)

# --- normalised mass error (85) vs time ---
fig, ax = plt.subplots(figsize=(5.5, 4))
for alpha in d["alphas"]:
    ax.semilogy(t[1:], np.abs(d["hist"][alpha]["mass"][1:]), label=label(alpha))
ax.set_xlabel("time [days]", fontsize=axisfont)
ax.set_ylabel("|normalised mass error|", fontsize=axisfont)
ax.set_title(f"Mass error, $n_I$={d['nI_hist']}, N={d['N_hist']}", fontsize=titlefont)
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(here / "Figures" / "williamson2_mass.png", dpi=150)

# --- h error field at t = T in longitude/latitude, one panel per alpha ---
x = d["x"]
lon = np.degrees(np.arctan2(x[1], x[0])).ravel()
lat = np.degrees(np.arcsin(np.clip(x[2] / d["a"], -1, 1))).ravel()
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), sharex=True, sharey=True)
for ax, alpha in zip(axes.ravel(), d["alphas"]):
    err = d["hist"][alpha]["h_err"].ravel()
    vmax = np.abs(err).max()
    sc = ax.scatter(lon, lat, c=err, s=4, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(sc, ax=ax, label=r"$h - h_T$ [m]")
    ax.set_title(label(alpha), fontsize=16)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
for ax in axes[1]:
    ax.set_xlabel("longitude [deg]", fontsize=axisfont)
for ax in axes[:, 0]:
    ax.set_ylabel("latitude [deg]", fontsize=axisfont)
fig.suptitle(f"Height error at t = {T_days:.0f} days, $n_I$={d['nI_hist']}, N={d['N_hist']}", fontsize=titlefont)
fig.tight_layout()
fig.savefig(here / "Figures" / "williamson2_error_field.png", dpi=150)

# --- p- and h-convergence at t = T ---
fig, (axp, axh) = plt.subplots(1, 2, figsize=(11, 4))
cp, ch = d["conv_p"], d["conv_h"]

Ns = d["Ns_conv"]
axp.semilogy(Ns, cp["l2"], "o-", label=r"$l_2(h)$")
axp.semilogy(Ns, cp["linf"], "s-", label=r"$l_\infty(h)$")
sigma = -np.polyfit(Ns, np.log(cp["l2"]), 1)[0] 
p = -5
axp.semilogy(Ns, np.exp(-sigma*(Ns-Ns[0])), "k--", lw=1, label=rf"$\mathcal{{O}}(e^{{-{sigma:.2f}N}})$")
axp.set_xlabel("polynomial order $N$", fontsize=axisfont)
axp.set_ylabel(f"error at t = {T_days:.0f} days", fontsize=axisfont)
axp.set_title(rf"p-convergence, $n_I$={d['nI_conv']}, $\alpha=\pi/4$", fontsize=titlefont)

R = 6371
hK = R*np.sqrt(4*np.pi/ch["K"])
axh.loglog(hK, ch["l2"], "o-", label=r"$l_2(h)$")
axh.loglog(hK, ch["linf"], "s-", label=r"$l_\infty(h)$")
h = d["N_conv"] + 1
axh.loglog(hK, ch["l2"][0] * (hK / hK[0])**h, "k--", lw=1, label=rf"$\mathcal{{O}}(h^{{{h}}})$")
axh.set_xlabel(r"Element size $\Delta x = R\sqrt{4\pi/K}$ [km]", fontsize=axisfont)
axh.set_title(rf"h-convergence, N={d['N_conv']}, $\alpha=\pi/4$", fontsize=titlefont)

for ax in (axp, axh):
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig(here / "Figures" / "williamson2_convergence.png", dpi=150)
