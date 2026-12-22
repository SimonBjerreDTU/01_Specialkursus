# Plot for williamson2_velo.py: velocity error measures (97)-(99) vs time for each alpha.
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

axisfont = 14
titlefont = 18

here = Path(__file__).parent
d = np.load(here / "williamson2_velo.npy", allow_pickle=True).item()
t = d["times"] / 86400
labels = {0.0: r"$\alpha=0$", 0.05: r"$\alpha=0.05$",
          np.pi / 2 - 0.05: r"$\alpha=\pi/2-0.05$", np.pi / 2: r"$\alpha=\pi/2$"}
label = lambda alpha: labels.get(alpha, f"{alpha:.3f}")
(here / "Figures").mkdir(exist_ok=True)

# t = 0 skipped: the error is exactly zero
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
for alpha in d["alphas"]:
    h = d["hist"][alpha]
    for ax, key in zip(axes, ["l1", "l2", "linf"]):
        ax.semilogy(t[1:], h[key][1:], label=label(alpha))
for ax, name in zip(axes, [r"$l_1(\mathbf{v})$", r"$l_2(\mathbf{v})$", r"$l_\infty(\mathbf{v})$"]):
    ax.set_title(name, fontsize=titlefont)
    ax.set_xlabel("time [days]", fontsize=axisfont)
    ax.grid(True, which="both", alpha=0.3)
axes[0].set_ylabel("Error", fontsize=axisfont)
axes[0].legend()
fig.suptitle(f"Williamson test 2, $n_I$={d['nI_hist']}, N={d['N_hist']}", fontsize=titlefont)
fig.tight_layout()
fig.savefig(here / "Figures" / "williamson2_velo_errors.png", dpi=150)
