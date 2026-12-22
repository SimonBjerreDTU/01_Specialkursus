import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from swe_sphere.geo import SphereGrid, cross_prod
from swe_sphere.dg import DG, NonlinearSWE

a, g, Omega = 6.37122e6, 9.80616, 7.292e-5
hour = 3600.0
omega = K = 7.848e-6
R = 4
h0 = 8000.0
hours = 48                                  # end time
save_h = 4                                  # reference stored / errors sampled every save_h hours
n_saves = hours // save_h

nI_ref, N_ref = 6, 6
runs = [(4, 3), (4, 4), (4, 5), (4, 6)]
n_sub = 4                                   # invariant samples per save interval (hourly)
contour_hours = [16, 32, 48]
lon_plot, lat_plot = np.arange(-180, 181, 1.0), np.arange(-90, 91, 1.0)


def rossby_haurwitz(x):
    # h and velocity (3, M) at the points x (3, M), eqs. (143), (144), (146)-(149)
    lam = np.arctan2(x[1], x[0])
    th = np.arcsin(np.clip(x[2] / a, -1, 1))
    c, s = np.cos(th), np.sin(th)
    u = a * omega * c + a * K * c**(R - 1) * (R * s**2 - c**2) * np.cos(R * lam)
    v = -a * K * R * c**(R - 1) * s * np.sin(R * lam)
    A = (0.5 * omega * (2 * Omega + omega) * c**2
         + 0.25 * K**2 * c**(2 * R - 2) * ((R + 1) * c**4 + (2 * R**2 - R - 2) * c**2 - 2 * R**2))
    B = 2 * (Omega + omega) * K / ((R + 1) * (R + 2)) * c**R * ((R**2 + 2 * R + 2) - (R + 1)**2 * c**2)
    C = 0.25 * K**2 * c**(2 * R) * ((R + 1) * c**2 - (R + 2))
    h = h0 + a**2 / g * (A + B * np.cos(R * lam) + C * np.cos(2 * R * lam))
    e_lam = np.stack([-np.sin(lam), np.cos(lam), np.zeros_like(lam)])
    e_th = np.stack([-s * np.cos(lam), -s * np.sin(lam), c])
    return h, u * e_lam + v * e_th


def setup(nI, N):
    grid = SphereGrid(nI, N, a)
    phys = NonlinearSWE(g, grid, Omega)
    h, vel = rossby_haurwitz(grid.unique_x.T)
    q = np.zeros((4, grid.K, grid.Nq, grid.Nq))
    q[0] = h[grid.node_id]
    q[1:] = q[0] * vel[:, grid.node_id]
    return grid, DG(grid, phys), q


def invariants(grid, f, q):
    # global means of (136)-(140): mass, energy, potential enstrophy, vorticity, divergence
    h, v = q[0], q[1:] / q[0]
    zeta = sum(cross_prod(grid.n, grid.grad(v[k]))[k] for k in range(3))   # n . curl v
    delta = grid.div(v[:, None])[0]
    I = lambda F: grid.integrate(F) / (4 * np.pi * a**2)
    return np.array([I(h), I(0.5 * h * np.sum(v**2, axis=0) + 0.5 * g * h**2),
                     I(0.5 * (zeta + f)**2 / h), I(zeta), I(delta)])


def errors(grid, A, q, q_ref):
    # (82)-(84) for h and (97)-(99) for v, with the reference evaluated at the grid nodes by A
    at = lambda F: (A @ F.reshape(-1, A.shape[1]).T).T.reshape((-1,) + q.shape[1:])
    hT = at(q_ref[0])[0]
    vT = grid.project(at(q_ref[1:] / q_ref[0]))
    h, v = q[0], q[1:] / q[0]
    I = lambda F: grid.integrate(F) / (4 * np.pi * a**2)
    ev, mag = np.sqrt(np.sum((v - vT)**2, axis=0)), np.sqrt(np.sum(vT**2, axis=0))
    eh = np.abs(h - hT)
    return np.array([I(eh) / I(np.abs(hT)), np.sqrt(I(eh**2) / I(hT**2)), eh.max() / np.abs(hT).max(),
                     I(ev) / I(mag), np.sqrt(I(ev**2) / I(mag**2)), ev.max() / mag.max()])


# --- reference solution, stored every save_h hours ---
ref_file = Path(__file__).with_name("williamson6_reference.npy")
if not ref_file.exists():
    grid, solver, q = setup(nI_ref, N_ref)
    Q = [q]
    start = time.time()
    for s in range(1, n_saves + 1):
        q = solver.run(q, save_h * hour)
        Q.append(q)
        print(f"reference nI={nI_ref} N={N_ref}: {s * save_h} h  time {time.time() - start:.0f}s")
    np.save(ref_file, np.array(Q))
Q_ref = np.load(ref_file)
grid_ref = SphereGrid(nI_ref, N_ref, a)
f_ref = NonlinearSWE(g, grid_ref, Omega).f

LON, LAT = np.meshgrid(np.radians(lon_plot), np.radians(lat_plot))
P_plot = np.stack([np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)], -1).reshape(-1, 3)
A_plot = grid_ref.interp_matrix(P_plot)
ref = {"inv": np.array([invariants(grid_ref, f_ref, Qd) for Qd in Q_ref]),
       "h_plot": {t: (A_plot @ Q_ref[t // save_h, 0].ravel()).reshape(LON.shape) for t in contour_hours}}

# --- coarse runs ---
results = {}
for nI, N in runs:
    print(f"Starting with params: nI={nI}, N={N}")
    start = time.time()
    grid, solver, q = setup(nI, N)
    A = grid_ref.interp_matrix(grid.x.reshape(3, -1).T)
    A_plot = grid.interp_matrix(P_plot)
    inv, err, h_plot = [invariants(grid, solver.phys.f, q)], [errors(grid, A, q, Q_ref[0])], {}
    for k in range(1, n_saves * n_sub + 1):
        q = solver.run(q, save_h * hour / n_sub)
        inv.append(invariants(grid, solver.phys.f, q))
        if k % n_sub == 0:
            s = k // n_sub
            err.append(errors(grid, A, q, Q_ref[s]))
            if s * save_h in contour_hours:
                h_plot[s * save_h] = (A_plot @ q[0].ravel()).reshape(LON.shape)
    err = np.array(err)
    results[(nI, N)] = {"inv": np.array(inv), "err": err, "h_plot": h_plot, "K": grid.K}
    print(f"nI={nI} N={N}  l2(h) at {hours} h: {err[-1, 1]:.2e}  l2(v): {err[-1, 4]:.2e}  "
          f"time {time.time() - start:.1f}s")

# Load with: np.load("williamson6.npy", allow_pickle=True).item()
# err columns: l1(h), l2(h), linf(h), l1(v), l2(v), linf(v)
# inv columns: mass, energy, potential enstrophy, vorticity, divergence (global means)
np.save(Path(__file__).with_name("williamson6.npy"), {
    "hours": hours, "save_h": save_h, "n_sub": n_sub, "runs": runs, "nI_ref": nI_ref, "N_ref": N_ref,
    "contour_hours": contour_hours, "lon": lon_plot, "lat": lat_plot,
    "ref": ref, "results": results,
})
