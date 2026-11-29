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
T = 2 * day
n_frames = 20
configs = [(2, 4), (4, 4), (3, 6)]   # (nI, N)

times = np.linspace(0, T, n_frames + 1)
for nI, N in configs:
    start = time.time()
    grid = SphereGrid(nI, N, a)
    solver = DG(grid, NonlinearSWE(g, grid, Omega))
    q = np.zeros((4, grid.K, grid.Nq, grid.Nq))
    q[0] = h0
    dh, dm = [0.0], [0.0]
    for k in range(1, len(times)):
        q = solver.run(q, times[k] - times[k - 1])
        dh.append(np.abs(q[0] - h0).max() / h0)
        dm.append(np.abs(q[1:]).max())
    print(f"nI={nI} N={N} K={grid.K}  max |h-h0|/h0 = {max(dh):.1e}  "
          f"max |m| = {max(dm):.1e} m^2/s  time {time.time() - start:.1f}s")

np.save(Path(__file__).with_name("NonLin_lake_at_rest.npy"), {
    "a": a, "T": T, "h0": h0, "configs": configs, "times": times, "nI": nI, "N": N, "K": grid.K, 
    "maxh_h0": max(dh), "max_m": max(dm), 
})
