"""Correct the crossings in trajectories that another solver produced."""

import numpy as np

import first_passage as fp

# Any solver will do. Here: plain Euler-Maruyama for a particle in a double-well potential.
rng = np.random.default_rng(1)
dt, sigma = 0.02, 0.7
t = np.arange(0.0, 60.0 + dt / 2, dt)
x = np.empty((t.size, 5_000))
x[0] = -1.0
for k in range(1, t.size):
    y = x[k - 1]
    x[k] = y + (y - y**3) * dt + sigma * np.sqrt(dt) * rng.standard_normal(y.size)

plain = fp.from_paths(t, x, sigma=sigma, upper=0.0, bridge=False)
corrected = fp.from_paths(t, x, sigma=sigma, upper=0.0, seed=2)
exact = fp.exact_mean(lambda t, x: x - x**3, sigma, -1.0, upper=0.0)

# What remains after the correction is the statistical error, and the error that the solver
# made in the trajectories themselves.

print("mean time to reach the top of the barrier")
print(f"  at grid times only   {plain.restricted_mean():.2f} +/- {plain.restricted_sem():.2f}")
print(
    f"  corrected            {corrected.restricted_mean():.2f} +/- {corrected.restricted_sem():.2f}"
)
print(f"  exact                {exact:.2f}")
