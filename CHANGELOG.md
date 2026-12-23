# Changelog

## 0.1.0 (unreleased)

First version.

- `simulate`: first-passage times of Itô equations with fixed or moving barriers, in one or more
  dimensions, with crossings between grid times accounted for.
- `from_paths`: the same correction for trajectories from any solver.
- `barrier_shift`: a correction for simulators that cannot be changed.
- `exact_mean` and `exact_prob_upper`: exact results in one dimension, by quadrature.
- `check_step`: tells you whether the time step is small enough.
