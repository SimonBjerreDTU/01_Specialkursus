# Made by Claude
# Contour plots after one rotation (t = 12 days) on an orthographic projection centred
# over the true bell centre. Top row: numerical h (solid, 100 m interval incl. zero)
# with the true solution dashed (no zero contour). Bottom row: error h - h_T.
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from matplotlib.ticker import MaxNLocator

axisfont = 14
titlefont = 18
legendfont = 12

here = Path(__file__).parent
d = np.load(here / "cosine_bell.npy", allow_pickle=True).item()
a, h0, R_bell = d["a"], d["h0"], d["R_bell"]
x = d["x"]                                   # (3, K, Nq, Nq)
K, Nq = x.shape[1], x.shape[2]
labels = {0.0: r"$\alpha=0$", 0.05: r"$\alpha=0.05$",
          np.pi / 2 - 0.05: r"$\alpha=\pi/2-0.05$", np.pi / 2: r"$\alpha=\pi/2$"}

# true solution after one full rotation: bell back at x_c0
c = np.array([0.0, -1.0, 0.0])
r = a * np.arccos(np.clip(np.tensordot(c, x, axes=1) / a, -1, 1))
hT = np.where(r < R_bell, 0.5 * h0 * (1 + np.cos(np.pi * r / R_bell)), 0.0).ravel()

# orthographic projection: view direction c, east e1, north e2
e1 = np.cross([0.0, 0.0, 1.0], c); e1 /= np.linalg.norm(e1)
e2 = np.cross(c, e1)
X = x.reshape(3, -1) / a
px, py, front = e1 @ X, e2 @ X, c @ X

# triangulate each element's Nq x Nq LGL nodes; hide the back hemisphere
i, j = np.meshgrid(np.arange(Nq - 1), np.arange(Nq - 1), indexing="ij")
n0 = (i * Nq + j).ravel()
local = np.concatenate([np.stack([n0, n0 + Nq, n0 + Nq + 1], 1),
                        np.stack([n0, n0 + Nq + 1, n0 + 1], 1)])
tris = (np.arange(K)[:, None, None] * Nq * Nq + local[None]).reshape(-1, 3)
tri = Triangulation(px, py, tris)
tri.set_mask(np.any(front[tris] < 0, axis=1))


def globe(ax):
    s = np.linspace(0, 2 * np.pi, 361)
    ax.plot(np.cos(s), np.sin(s), "k", lw=0.8)
    for lon in np.radians(np.arange(0, 360, 30)):       # meridians
        lat = np.linspace(-np.pi / 2, np.pi / 2, 181)
        _graticule(ax, lat, np.full_like(lat, lon))
    for lat in np.radians(np.arange(-60, 90, 30)):      # parallels
        lon = np.linspace(0, 2 * np.pi, 361)
        _graticule(ax, np.full_like(lon, lat), lon)
    ax.set_aspect("equal"); ax.set_xlim(-1.02, 1.02); ax.set_ylim(-1.02, 1.02); ax.axis("off")


def _graticule(ax, lat, lon):
    P = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    u, v = e1 @ P, e2 @ P
    u[c @ P < 0] = np.nan
    ax.plot(u, v, color="0.8", lw=0.4)


h_end = {alpha: d["hist"][alpha]["h"][-1].astype(float).ravel() for alpha in d["alphas"]}
err = {alpha: h_end[alpha] - hT for alpha in d["alphas"]}

# solution levels: 100 m interval including zero (and any undershoots)
hmin = min(h.min() for h in h_end.values())
lev_h = np.arange(100 * np.floor(hmin / 100), h0 + 1, 100)
lev_T = np.arange(100, h0 + 1, 100)

# error levels: common symmetric interval, zero excluded
emax = max(np.abs(e[front > 0]).max() for e in err.values())
step = MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]).tick_values(0, emax)[1]
n = int(np.ceil(emax / step))
lev_e = step * np.concatenate([np.arange(-n, 0), np.arange(1, n + 1)])
bands = step * (np.arange(-n, n) + 0.5)     # colour bands centred on each contour value

fig, axes = plt.subplots(2, 4, figsize=(11, 6))
for col, alpha in enumerate(d["alphas"]):
    ax = axes[0, col]
    globe(ax)
    ax.tricontour(tri, h_end[alpha], levels=lev_h[lev_h != 0], colors="tab:blue",
                  linewidths=1.2, linestyles="solid")
    ax.tricontour(tri, hT, levels=lev_T, colors="tab:orange", linewidths=0.7,
                  linestyles="dashed")
    ax.set_title(labels.get(alpha, f"{alpha:.3f}"))

    ax = axes[1, col]
    globe(ax)
    cf = ax.tricontourf(tri, err[alpha], levels=bands, extend="both",
                        cmap="RdBu_r", alpha=0.6)
    #ax.tricontour(tri, err[alpha], levels=lev_e, colors="k", linewidths=0.6)
    ax.set_title(labels.get(alpha, f"{alpha:.3f}"))

fig.colorbar(cf, ax=axes[1], orientation="horizontal", shrink=0.5, pad=0.04,
             ticks=lev_e, label=f"error [m]")
fig.suptitle(f"Cosine bell after 12 days, $n_I$={d['nI_hist']}, N={d['N_hist']}; $h$ (solid), $h_T$ (dashed)", fontsize=titlefont)
fig.savefig(here / "Figures" / "cosine_bell_contours.png", dpi=150, bbox_inches="tight")
plt.show()
