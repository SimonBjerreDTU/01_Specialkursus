# p- and h-convergence of the Gaussian hump (linear SWE) at t = T in one figure,
# from the saved results of gaussian_hump.py.
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

axisfont = 14
titlefont = 18
legendfont = 12

here = Path(__file__).parent
dp = np.load(here / "Results" / "gaussian_hump.npy", allow_pickle=True).item()
dh = np.load(here / "Results" / "gaussian_hump_Hconvergence.npy", allow_pickle=True).item()
T_h = dp["T"] / 3600

fig, (axp, axh) = plt.subplots(1, 2, figsize=(11, 4))

# --- p-convergence ---
Ns, ep = dp["N"], dp["err_max"]
sigma = -np.polyfit(Ns, np.log(ep), 1)[0]
axp.semilogy(Ns, ep, "o-", label=r"$\max|\zeta - \zeta_{exact}|$")
axp.semilogy(Ns, ep[0] * np.exp(-sigma * (Ns - Ns[0])), "k--", lw=1,
             label=rf"$\mathcal{{O}}(e^{{-{sigma:.2f}N}})$")
axp.set_xlabel("polynomial order $N$", fontsize=axisfont)
axp.set_ylabel(rf"max error in $\zeta$ at t = {T_h:.0f} h [m]", fontsize=axisfont)
axp.set_title(rf"p-convergence, $n_I$={dp['nI']}", fontsize=titlefont)

# --- h-convergence ---
R = dh["R"] / 1e3                                    # [km]
K = 60 * np.asarray(dh["nI"])**2
hK = R * np.sqrt(4 * np.pi / K)
eh, N = dh["err_max"], dh["N"]
axh.loglog(hK, eh, "o-", label=r"$\max|\zeta - \zeta_{exact}|$")
axh.loglog(hK, eh[-1] * (hK / hK[-1])**(N + 1), "k--", lw=1,
           label=rf"$\mathcal{{O}}(h^{{{N + 1}}})$")
axh.set_xlabel(r"Element size $\Delta x = R\sqrt{4\pi/K}$ [km]", fontsize=axisfont)
axh.set_title(rf"h-convergence, N={N}", fontsize=titlefont)

for ax in (axp, axh):
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=legendfont)
fig.tight_layout()
fig.savefig(here / "Figures" / "gaussian_hump_convergence.png", dpi=150)
plt.show()
