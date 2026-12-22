from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

axisfont = 14
titlefont = 18

here = Path(__file__).parent
d = np.load(here / "gaussian_hump_ocean.npy", allow_pickle=True).item()
(here / "Figures").mkdir(exist_ok=True)
K, Nq = d["lon"].shape[:2]

# Triangulate every element through its own nodes, so land (no elements) stays empty.
i, j = np.meshgrid(np.arange(Nq - 1), np.arange(Nq - 1), indexing="ij")
c = (i * Nq + j).ravel()
local = np.concatenate([np.stack([c, c + Nq, c + Nq + 1], 1), np.stack([c, c + Nq + 1, c + 1], 1)])
tris = (np.arange(K)[:, None, None] * Nq**2 + local[None]).reshape(-1, 3)
lon, lat = np.degrees(d["lon"]).ravel(), np.degrees(d["lat"]).ravel()
tris = tris[np.ptp(lon[tris], axis=1) < 180]          # drop triangles cut by the date line
tri = mtri.Triangulation(lon, lat, tris)

frames = np.linspace(0, len(d["times"]) - 1, 6).round().astype(int)
eta = d["h"] - d["h0"]
lim = np.abs(eta[frames[1:]]).max()
fig, axes = plt.subplots(2, 3, figsize=(17, 6.5), sharex=True, sharey=True, layout="constrained")
for ax, k in zip(axes.flat, frames):
    ax.set_facecolor("tan")
    im = ax.tripcolor(tri, eta[k].ravel(), shading="gouraud", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_title(f"t = {d['times'][k] / 3600:.0f} h", fontsize=axisfont)
    ax.set_aspect("equal")
    ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
for ax in axes[1]:
    ax.set_xlabel("longitude [deg]", fontsize=axisfont)
for ax in axes[:, 0]:
    ax.set_ylabel("latitude [deg]", fontsize=axisfont)
fig.colorbar(im, ax=axes, label=r"$h - h_0$ [m]", shrink=0.9)
fig.suptitle(f"Gaussian hump with reflective coastlines (gen {d['gen']}, N={d['N']}, K={d['K']})",
             fontsize=titlefont)
fig.savefig(here / "Figures" / "gaussian_hump_ocean_h.png", dpi=150)

t = d["times"] / 3600
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, key, name in zip(axes, ["mass", "energy"], ["mass", "energy"]):
    ax.plot(t, (d[key] - d[key][0]) / d[key][0], ".-")
    ax.set_title(f"Relative change in {name}", fontsize=titlefont)
    ax.set_xlabel("time [h]", fontsize=axisfont)
    ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(here / "Figures" / "gaussian_hump_ocean_invariants.png", dpi=150)
plt.show()
