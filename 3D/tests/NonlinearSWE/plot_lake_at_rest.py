from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

axisfont = 14
titlefont = 18

here = Path(__file__).parent
d = np.load(here / "lake_at_rest.npy", allow_pickle=True).item()
t = d["times"] / 86400
eps = np.finfo(float).eps
(here / "Figures").mkdir(exist_ok=True)

# Errors that are exactly zero cannot be drawn on a log axis and are left out.
fig, axes = plt.subplots(1, 4, figsize=(17, 3.8), sharex=True)
for nI, N in d["configs"]:
    h = d["hist"][(nI, N)]
    lab = rf"$n_I$={nI}, N={N} (K={h['K']})"
    for ax, key in zip(axes, ["l1", "l2", "linf", "umax"]):
        ax.semilogy(t, np.where(h[key] > 0, h[key], np.nan), ".-", label=lab)
for ax, name in zip(axes, [r"$l_1(h)$", r"$l_2(h)$", r"$l_\infty(h)$", r"$\max|u|$ [m/s]"]):
    ax.set_title(name, fontsize=titlefont)
    ax.set_xlabel("time [days]", fontsize=axisfont)
    ax.grid(True, which="both", alpha=0.3)
axes[2].axhline(eps, color="k", ls="--", lw=1, label=r"$\epsilon_{\mathrm{mach}}$")
axes[0].set_ylabel("Error", fontsize=axisfont)
axes[0].legend(fontsize=10)
fig.suptitle("Lake at rest", fontsize=titlefont)
fig.tight_layout()
fig.savefig(here / "Figures" / "lake_at_rest_errors.png", dpi=150)
plt.show()
