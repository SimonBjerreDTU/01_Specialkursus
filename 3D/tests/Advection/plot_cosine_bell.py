# Made by Claude
# Plots for cosine_bell.py: error measures vs time for each alpha, and p-convergence.
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

here = Path(__file__).parent
d = np.load(here / "cosine_bell.npy", allow_pickle=True).item()
t = d["times"] / 86400
labels = {0.0: r"$\alpha=0$", 0.05: r"$\alpha=0.05$",
          np.pi / 2 - 0.05: r"$\alpha=\pi/2-0.05$", np.pi / 2: r"$\alpha=\pi/2$"}
(here / "Figures").mkdir(exist_ok=True)

# --- error norms (82)-(84) vs time ---
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
for alpha in d["alphas"]:
    h = d["hist"][alpha]
    for ax, key in zip(axes, ["l1", "l2", "linf"]):
        ax.plot(t, h[key], label=labels.get(alpha, f"{alpha:.3f}"))
for ax, name in zip(axes, [r"$l_1(h)$", r"$l_2(h)$", r"$l_\infty(h)$"]):
    ax.set_title(name)
    ax.set_xlabel("time [days]")
    ax.grid(alpha=0.3)
axes[0].legend()
fig.suptitle(f"Cosine bell, $n_I$={d['nI_hist']}, N={d['N_hist']}")
fig.tight_layout()
fig.savefig(here / "Figures" / "cosine_bell_errors.png", dpi=150)

# --- normalised mean, variance, max, min (86)-(89) vs time ---
fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
for alpha in d["alphas"]:
    h = d["hist"][alpha]
    for ax, key in zip(axes.ravel(), ["mean", "var", "hmax", "hmin"]):
        ax.plot(t, h[key], label=labels.get(alpha, f"{alpha:.3f}"))
for ax, name in zip(axes.ravel(), ["normalised mean (mass)", "normalised variance",
                                   r"$h_{max}$", r"$h_{min}$"]):
    ax.set_title(name)
    ax.grid(alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel("time [days]")
axes[0, 0].legend()
fig.tight_layout()
fig.savefig(here / "Figures" / "cosine_bell_invariants.png", dpi=150)

# --- p-convergence at t = T ---
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.semilogy(d["Ns_conv"], d["conv"]["l2"], "o-", label=r"$l_2(h)$")
ax.semilogy(d["Ns_conv"], d["conv"]["linf"], "s-", label=r"$l_\infty(h)$")
ax.set_xlabel("polynomial order $N$")
ax.set_ylabel(r"error at $t = 12$ days")
ax.set_title(rf"p-convergence, $n_I$={d['nI_conv']}, $\alpha=\pi/4$")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(here / "Figures" / "cosine_bell_Pconvergence.png", dpi=150)
plt.show()
