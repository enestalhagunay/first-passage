"""Firing rate of a leaky integrate-and-fire neuron, simulated and exact."""

import first_passage as fp

NOISE, RESET, THRESHOLD = 0.4, 0.0, 1.0

print("input   simulated rate      exact rate")
for current in (0.6, 0.8, 1.0, 1.2, 1.5):

    def drift(t, v, current=current):
        return current - v

    interval = fp.simulate(
        drift, NOISE, RESET, upper=THRESHOLD, dt=0.05, t_max=1000.0, n_paths=50_000, seed=1
    )
    rate = 1 / interval.mean()
    error = rate * interval.sem() / interval.mean()
    exact = 1 / fp.exact_mean(drift, NOISE, RESET, upper=THRESHOLD)
    print(f"{current:5.1f}   {rate:.4f} +/- {error:.4f}   {exact:.4f}")
