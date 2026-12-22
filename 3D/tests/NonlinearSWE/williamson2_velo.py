import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from swe_sphere.geo import SphereGrid, cross_prod
from swe_sphere.dg import DG, NonlinearSWE

a, g, Omega = 6.37122e6, 9.80616, 7.292e-5
day = 86400.0
T = 5 * day
u0 = 2 * np.pi * a / (12 * day)
gh0 = 2.94e4

alphas = [0.0, 0.05, np.pi / 2 - 0.05, np.pi / 2]
nI_hist, N_hist = 4, 4
n_frames = 40


def setup(nI, N, alpha):
    grid = SphereGrid(nI, N, a)
    e = np.array([-np.sin(alpha), 0.0, np.cos(alpha)])   # rotation axis
    phys = NonlinearSWE(g, grid, Omega)
    phys.f = 2 * Omega * np.tensordot(e, grid.x, axes=1) / a
    mu = grid.cont_field(lambda x: e @ x / a)             # e . x / a
    u = cross_prod((u0 / a * e)[:, None], grid.unique_x.T)[:, grid.node_id]
    q = np.zeros((4, grid.K, grid.Nq, grid.Nq))
    q[0] = (gh0 - (a * Omega * u0 + 0.5 * u0**2) * mu**2) / g
    q[1:] = q[0] * u
    return grid, DG(grid, phys), q


def measures_v(grid, q, qT):
    # normalised velocity error measures (97)-(99). The momentum stays tangent
    # to the sphere, so the 3D norm |v - vT| equals sqrt((u-uT)^2 + (v-vT)^2).
    I = lambda f: grid.integrate(f) / (4 * np.pi * a**2)
    v, vT = q[1:] / q[0], qT[1:] / qT[0]
    err = np.sqrt(np.sum((v - vT)**2, axis=0))
    mag = np.sqrt(np.sum(vT**2, axis=0))
    return {
        "l1": I(err) / I(mag),
        "l2": np.sqrt(I(err**2) / I(mag**2)),
        "linf": err.max() / mag.max(),
    }


times = np.linspace(0, T, n_frames + 1)
hist = {}
for alpha in alphas:
    print(f"Starting alpha={alpha:.4f}")
    start = time.time()
    grid, solver, q = setup(nI_hist, N_hist, alpha)
    qT = q.copy()
    m = [measures_v(grid, q, qT)]
    for k in range(1, len(times)):
        q = solver.run(q, times[k] - times[k - 1])
        m.append(measures_v(grid, q, qT))
    hist[alpha] = {key: np.array([mk[key] for mk in m]) for key in m[0]}
    print(f"alpha={alpha:.4f}  l2(v)(T)={hist[alpha]['l2'][-1]:.2e}  "
          f"time {time.time() - start:.1f}s")

# Load with: np.load("williamson2_velo.npy", allow_pickle=True).item()
np.save(Path(__file__).with_name("williamson2_velo.npy"), {
    "T": T, "alphas": np.array(alphas), "times": times, "hist": hist,
    "nI_hist": nI_hist, "N_hist": N_hist,
})
