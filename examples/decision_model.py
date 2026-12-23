"""Decision times with bounds that collapse, and drift that varies between trials."""

import numpy as np

import first_passage as fp

n = 100_000
drift = np.random.default_rng(1).normal(1.0, 0.5, n)  # one value for each trial


def bound(t):
    return 0.2 + 0.8 * np.exp(-t / 1.5)


result = fp.simulate(
    drift=lambda t, x, v: v,
    diffusion=1.0,
    x0=0.0,
    upper=bound,
    lower=lambda t: -bound(t),
    dt=0.005,
    t_max=20.0,
    n_paths=n,
    path_args=(drift,),
    seed=2,
)

correct = result.sides == 1
print(result)
print(f"accuracy                {correct.mean():.3f}")
print(f"mean time, correct      {result.times[correct].mean():.3f}")
print(f"mean time, errors       {result.times[result.sides == -1].mean():.3f}")
print(f"undecided after 1 unit  {result.survival(1.0):.3f}")
