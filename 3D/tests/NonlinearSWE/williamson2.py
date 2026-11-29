# Williamson et al. (1992) test case 2: global steady-state nonlinear geostrophic flow.
# Solid-body rotation about an axis tilted by alpha, in exact balance with the height
# field, so the exact solution at all times is the initial condition.
#  Part 1: L1, L2 and L_inf and mass error is computed here
#  Part 2: p-convergence at t = T (fixed nI).
#  Part 3: h-convergence at t = T (fixed N).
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
alpha_conv = np.pi / 4
nI_conv, Ns_conv = 3, range(2, 9)
N_conv, nIs_conv = 4, range(2, 7)


def setup(nI, N, alpha):
    grid = SphereGrid(nI, N, a)
    e = np.array([-np.sin(alpha), 0.0, np.cos(alpha)])   # rotation axis
    phys = NonlinearSWE(g, grid, Omega)
    # Williamson tilts the Coriolis axis with the flow: f = 2 Omega (e . x)/a
    phys.f = 2 * Omega * np.tensordot(e, grid.x, axes=1) / a
    mu = grid.cont_field(lambda x: e @ x / a)             # e . x / a
    u = cross_prod((u0 / a * e)[:, None], grid.unique_x.T)[:, grid.node_id]
    q = np.zeros((4, grid.K, grid.Nq, grid.Nq))
    q[0] = (gh0 - (a * Omega * u0 + 0.5 * u0**2) * mu**2) / g
    q[1:] = q[0] * u
    return grid, DG(grid, phys), q


def measures(grid, h, hT):
    # normalised error measures (82)-(84) and the mass error (85)
    I = lambda f: grid.integrate(f) / (4 * np.pi * a**2)
    return {
        "l1": I(np.abs(h - hT)) / I(np.abs(hT)),
        "l2": np.sqrt(I((h - hT)**2) / I(hT**2)),
        "linf": np.abs(h - hT).max() / np.abs(hT).max(),
        "mass": (I(h) - I(hT)) / I(hT),
    }


# --- Part 1: error histories ---
times = np.linspace(0, T, n_frames + 1)
hist = {}
for alpha in alphas:
    print(f"Starting alpha={alpha:.4f}")
    start = time.time()
    grid, solver, q = setup(nI_hist, N_hist, alpha)
    qT = q.copy()
    m = [measures(grid, q[0], qT[0])]
    for k in range(1, len(times)):
        q = solver.run(q, times[k] - times[k - 1])
        m.append(measures(grid, q[0], qT[0]))
    hist[alpha] = {key: np.array([mk[key] for mk in m]) for key in m[0]}
    hist[alpha]["h_err"] = (q[0] - qT[0]).astype(np.float32)   # (K, Nq, Nq) at T
    print(f"alpha={alpha:.4f}  l2(T)={hist[alpha]['l2'][-1]:.2e}  "
          f"mass err={hist[alpha]['mass'][-1]:.1e}  time {time.time() - start:.1f}s")


# --- Part 2 & 3: convergence at t = T ---
def convergence(pairs):
    conv = {"l2": [], "linf": [], "K": []}
    for nI, N in pairs:
        start = time.time()
        grid, solver, q = setup(nI, N, alpha_conv)
        qT = q.copy()
        q = solver.run(q, T)
        mN = measures(grid, q[0], qT[0])
        conv["l2"].append(mN["l2"])
        conv["linf"].append(mN["linf"])
        conv["K"].append(grid.K)
        print(f"nI={nI} N={N}  l2={mN['l2']:.2e}  linf={mN['linf']:.2e}  "
              f"time {time.time() - start:.1f}s")
    return {k: np.array(v) for k, v in conv.items()}

print("p-convergence")
conv_p = convergence([(nI_conv, N) for N in Ns_conv])
print("h-convergence")
conv_h = convergence([(nI, N_conv) for nI in nIs_conv])

# Load with: np.load("williamson2.npy", allow_pickle=True).item()
grid_hist = SphereGrid(nI_hist, N_hist, a)
np.save(Path(__file__).with_name("williamson2.npy"), {
    "a": a, "g": g, "Omega": Omega, "u0": u0, "gh0": gh0, "T": T,
    "alphas": np.array(alphas), "times": times, "hist": hist,
    "nI_hist": nI_hist, "N_hist": N_hist, "x": grid_hist.x,
    "EToV": grid_hist.mesh.EToV, "VX": grid_hist.mesh.VX,
    "alpha_conv": alpha_conv,
    "nI_conv": nI_conv, "Ns_conv": np.array(Ns_conv), "conv_p": conv_p,
    "N_conv": N_conv, "nIs_conv": np.array(nIs_conv), "conv_h": conv_h,
})
