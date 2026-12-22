# Williamson et al. (1992) test case 1: cosine bell advected once around the sphere
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from swe_sphere.geo import SphereGrid, cross_prod
from swe_sphere.dg import DG, Advection

a = 6.37122e6
day = 86400.0
T = 12 * day
u0 = 2 * np.pi * a / T
h0 = 1000.0
R_bell = a / 3
x_c0 = np.array([0.0, -a, 0.0])

alphas = [0.0, 0.05, np.pi / 2 - 0.05, np.pi / 2]
nI_hist, N_hist = 4, 4
n_frames = 96
alpha_conv = np.pi / 4
nI_conv, Ns_conv = 4, range(2, 9)
nIs, N_conv = range(2,7), 4

def centre(alpha, t):
    # rotate x_c0 about e by the angle u0 t / a (Rodrigues)
    e, phi = np.array([-np.sin(alpha), 0.0, np.cos(alpha)]), u0 * t / a
    return (x_c0 * np.cos(phi) + np.cross(e, x_c0) * np.sin(phi)
            + e * np.dot(e, x_c0) * (1 - np.cos(phi)))

def bell(x, c):
    r = a * np.arccos(np.clip(np.tensordot(c, x, axes=1) / a**2, -1, 1))
    return np.where(r < R_bell, 0.5 * h0 * (1 + np.cos(np.pi * r / R_bell)), 0.0)


def setup(nI, N, alpha):
    grid = SphereGrid(nI, N, a)
    omega = u0 / a * np.array([-np.sin(alpha), 0.0, np.cos(alpha)])
    v = cross_prod(omega[:, None], grid.unique_x.T)[:, grid.node_id]
    q = np.zeros((4, grid.K, grid.Nq, grid.Nq))
    q[0] = bell(grid.x, x_c0)
    q[1:] = v
    return grid, DG(grid, Advection()), q


def measures(grid, h, hT, hT0):
    # normalised error measures (82)-(89); I = area-normalised LGL integral (81)
    I = lambda f: grid.integrate(f) / (4 * np.pi * a**2)
    hbar, hTbar, h0bar = I(h), I(hT), I(hT0)
    dh = hT0.max() - hT0.min()
    return {
        "l1": I(np.abs(h - hT)) / I(np.abs(hT)),
        "l2": np.sqrt(I((h - hT)**2) / I(hT**2)),
        "linf": np.abs(h - hT).max() / np.abs(hT).max(),
        "mean": (hbar - hTbar) / h0bar,
        "var": (I((h - hbar)**2) - I((hT - hTbar)**2)) / I((hT0 - h0bar)**2),
        "hmax": (h.max() - hT.max()) / dh,
        "hmin": (h.min() - hT.min()) / dh,
    }

times = np.linspace(0, T, n_frames + 1)
hist = {}
for alpha in alphas:
    print(f"Starting with {alpha}")
    start = time.time()
    grid, solver, q = setup(nI_hist, N_hist, alpha)
    hT0 = q[0].copy()
    m = [measures(grid, q[0], hT0, hT0)]
    h_frames = [q[0].astype(np.float32)]
    for k in range(1, len(times)):
        q = solver.run(q, times[k] - times[k - 1])
        hT = bell(grid.x, centre(alpha, times[k]))
        m.append(measures(grid, q[0], hT, hT0))
        h_frames.append(q[0].astype(np.float32))
    hist[alpha] = {key: np.array([mk[key] for mk in m]) for key in m[0]}
    hist[alpha]["h"] = np.array(h_frames)
    print(f"alpha={alpha:.4f}  l2(T)={hist[alpha]['l2'][-1]:.2e}  "
          f"mass err={hist[alpha]['mean'][-1]:.1e}  time {time.time() - start:.1f}s")


conv = {"l2": [], "linf": []}
for N in Ns_conv:
    print(f"Starting with {N}")
    start = time.time()
    grid, solver, q = setup(nI_conv, N, alpha_conv)
    hT0 = q[0].copy()
    q = solver.run(q, T)
    mN = measures(grid, q[0], bell(grid.x, centre(alpha_conv, T)), hT0)
    conv["l2"].append(mN["l2"])
    conv["linf"].append(mN["linf"])
    print(f"N={N}  l2={mN['l2']:.2e}  linf={mN['linf']:.2e}  time {time.time() - start:.1f}s")
conv = {k: np.array(v) for k, v in conv.items()}

hconv = {"l2": [], "linf": []}
for nI in nIs:
    print(f"Starting with nI={nI}")
    start = time.time()
    grid, solver, q = setup(nI, N_conv, alpha_conv)
    hT0 = q[0].copy()
    q = solver.run(q, T)
    mN = measures(grid, q[0], bell(grid.x, centre(alpha_conv, T)), hT0)
    hconv["l2"].append(mN["l2"])
    hconv["linf"].append(mN["linf"])
    print(f"nI={nI}  l2={mN['l2']:.2e}  linf={mN['linf']:.2e}  time {time.time() - start:.1f}s")
hconv = {k: np.array(v) for k, v in hconv.items()}


grid_hist = SphereGrid(nI_hist, N_hist, a)
np.save(Path(__file__).with_name("cosine_bell.npy"), {
    "a": a, "u0": u0, "h0": h0, "R_bell": R_bell, "T": T,
    "alphas": np.array(alphas), "times": times, "hist": hist,
    "nI_hist": nI_hist, "N_hist": N_hist, "x": grid_hist.x,
    "EToV": grid_hist.mesh.EToV, "VX": grid_hist.mesh.VX,
    "alpha_conv": alpha_conv, "nI_conv": nI_conv, "Ns_conv": np.array(Ns_conv), "conv": conv, "nIs": np.array(nIs), "N_conv": N_conv, "hconv": hconv
})
