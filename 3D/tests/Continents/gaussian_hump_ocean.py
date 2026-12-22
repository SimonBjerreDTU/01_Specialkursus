import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from swe_sphere.geo import SphereGrid
from swe_sphere.mesh import ocean_mesh
from swe_sphere.dg import DG, NonlinearSWE

# Nonlinear SWE on the ocean-only mesh, flat bottom, reflective coastlines (complete rebound).
# A Gaussian hump in the Atlantic radiates waves that reflect off the Americas and Africa.
a, g, Omega = 6.37122e6, 9.80616, 7.292e-5
day = 86400.0
gen, N = 3, 3                       # mesh: 3D/meshes/earth_ocean_mesh_gen{3,4,5}.mat
h0, dh, width = 3000.0, 50.0, 0.15  # depth [m], hump height [m], hump width [rad]
lon0, lat0 = np.radians(-30), np.radians(0)
T, n_frames = 1 * day, 8

grid = SphereGrid(ocean_mesh(Path(__file__).resolve().parents[2] / "meshes" / f"earth_ocean_mesh_gen{gen}.mat"), N, a)
solver = DG(grid, NonlinearSWE(g, grid, Omega))

c0 = np.array([np.cos(lat0) * np.cos(lon0), np.cos(lat0) * np.sin(lon0), np.sin(lat0)])
hump = lambda x: h0 + dh * np.exp(-(np.arccos(np.clip(c0 @ x / a, -1, 1)) / width)**2)
q = np.zeros((4, grid.K, grid.Nq, grid.Nq))
q[0] = grid.cont_field(hump)

mass = lambda q: grid.integrate(q[0])
energy = lambda q: grid.integrate(0.5 * np.sum(q[1:]**2, axis=0) / q[0] + 0.5 * g * q[0]**2)

times = np.linspace(0, T, n_frames + 1)
h, M, E = [q[0]], [mass(q)], [energy(q)]
start = time.time()
for k in range(1, len(times)):
    q = solver.run(q, times[k] - times[k - 1])
    h.append(q[0]); M.append(mass(q)); E.append(energy(q))
    print(f"t={times[k] / 3600:5.1f}h  mass {(M[-1] - M[0]) / M[0]:+.1e}  energy {(E[-1] - E[0]) / E[0]:+.1e}  "
          f"time {time.time() - start:.0f}s")

# Load with: np.load("gaussian_hump_ocean.npy", allow_pickle=True).item()
np.save(Path(__file__).with_name("gaussian_hump_ocean.npy"), {
    "gen": gen, "N": N, "K": grid.K, "h0": h0, "times": times,
    "lon": grid.lon, "lat": grid.lat, "h": np.array(h), "mass": np.array(M), "energy": np.array(E),
})
