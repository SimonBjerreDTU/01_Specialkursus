import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from swe_sphere.geo import SphereGrid
from swe_sphere.dg import DG, NonlinearSWE

a, g, Omega = 6.37122e6, 9.80616, 7.292e-5
h0 = 2.94e4 / g
day = 86400.0
T = 5 * day
n_frames = 40
configs = [(2, 4), (4, 4), (3, 6)]   # (nI, N)


def measures(grid, q):
    h = q[0]
    hT = np.full_like(h, h0)
    I = lambda f: grid.integrate(f) / (4 * np.pi * a**2)
    return {
        "l1": I(np.abs(h - hT)) / I(np.abs(hT)),
        "l2": np.sqrt(I((h - hT)**2) / I(hT**2)),
        "linf": np.abs(h - hT).max() / h0,
        "umax": (np.linalg.norm(q[1:], axis=0) / h).max(),   # [m/s]
    }


times = np.linspace(0, T, n_frames + 1)
hist = {}
for nI, N in configs:
    start = time.time()
    grid = SphereGrid(nI, N, a)
    solver = DG(grid, NonlinearSWE(g, grid, Omega))
    q = np.zeros((4, grid.K, grid.Nq, grid.Nq))
    q[0] = h0
    m = [measures(grid, q)]
    for k in range(1, len(times)):
        q = solver.run(q, times[k] - times[k - 1])
        m.append(measures(grid, q))
    hist[(nI, N)] = {key: np.array([mk[key] for mk in m]) for key in m[0]}
    hist[(nI, N)]["K"] = grid.K
    print(f"nI={nI} N={N} K={grid.K}  linf(T)={m[-1]['linf']:.1e}  "
          f"max|u|(T)={m[-1]['umax']:.1e} m/s  time {time.time() - start:.1f}s")

# Load with: np.load("lake_at_rest.npy", allow_pickle=True).item()
np.save(Path(__file__).with_name("lake_at_rest.npy"), {
    "a": a, "g": g, "Omega": Omega, "h0": h0, "T": T,
    "configs": configs, "times": times, "hist": hist,
})
