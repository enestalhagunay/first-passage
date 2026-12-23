# first-passage

When does a noisy process first reach a threshold? This package simulates it for stochastic
differential equations, without the step-size error that plain simulations have.

![Error of the simulated mean time against the time step, for three problems. The plain simulation is up to 43% too slow, first-passage stays at zero.](https://raw.githubusercontent.com/enestalhagunay/first-passage/main/docs/error_vs_step.png)

*Error of the mean first-passage time, compared with the exact value. 200,000 paths per point.
[Script](https://github.com/enestalhagunay/first-passage/blob/main/benchmarks/error_vs_step.py) and [data](https://github.com/enestalhagunay/first-passage/blob/main/benchmarks/error_vs_step.csv).*

**The problem.** A simulation knows the path only at grid times, so it misses every crossing that
happens between two of them. The simulated times come out too long, by an amount that shrinks only
like √dt: to halve the error you need four times as many steps. With a time step of 0.01, the three
problems above are off by 12%, 5% and 8%.

**What this does about it.** Between two grid times, the path is close to a Brownian bridge. The
probability that a bridge touched the barrier, and the time at which it did, are known exactly.
The package uses them to add the missing crossings back.

## Install

```
pip install git+https://github.com/enestalhagunay/first-passage
```

Needs Python 3.10 or later and NumPy, nothing else.

## Simulate

```python
import numpy as np
import first_passage as fp

# A decision: evidence drifts at 0.8 until it reaches one of two bounds.
result = fp.simulate(
    drift=0.8,
    diffusion=1.0,
    x0=0.0,
    upper=1.0,
    lower=-1.0,
    dt=0.01,
    t_max=50.0,
    n_paths=100_000,
    seed=1,
)

result.mean()  # 0.83, the mean decision time
result.prob_upper  # 0.83, the fraction that reached the upper bound
result.times  # one time per path, nan if it had not crossed by t_max
result.sides  # 1 for upper, -1 for lower, 0 for neither
```

Drift and diffusion can depend on time and state, and the barriers can move. The functions receive
all running paths at once, as an array:

```python
# A leaky neuron with noisy input, whose threshold is raised after each spike.
spikes = fp.simulate(
    drift=lambda t, v: 1.2 - v,
    diffusion=0.5,
    x0=0.0,
    upper=lambda t: 1.0 + 0.5 * np.exp(-t / 0.3),
    dt=0.05,
    t_max=100.0,
    n_paths=100_000,
    seed=1,
)
```

States with several components, noise shared between components, and parameters that differ from path
to path also work. See `help(fp.simulate)`.

## Use it with your own simulator

**You have the trajectories.** Pass them with the noise amplitude, whichever solver they came from:

```python
t = np.linspace(0, 20, 2001)
x = np.cumsum(np.random.default_rng(1).normal(0.005, 0.1, (2001, 1000)), axis=0)

result = fp.from_paths(t, x, sigma=1.0, upper=1.0, lower=-1.0)
```

**You can only change the settings.** Move each barrier towards the start by
`fp.barrier_shift(sigma, dt)`. It is less accurate, but it fixes most of the error: for bounds at
±0.5, noise 1 and a step of 0.01, the error of the mean falls from 25% to 1%.

## Check it

**Is the step small enough?** `check_step` takes the arguments of `simulate`, and compares the result
with that for half the step:

```python
def drift(t, v):
    return 1.2 - v


check = fp.check_step(drift, 0.5, 0.0, upper=1.0, dt=0.5, t_max=100.0, n_paths=100_000, seed=1)
print(check)
```

```
StepCheck(
  dt=0.5: mean 1.37062 +/- 0.0024
  dt=0.25: mean 1.33138 +/- 0.0023
  The step matters: halving it changed the mean by -2.9%. Use a smaller dt and check again.
)
```

**What is the exact answer?** For one-dimensional problems that do not change over time, you can have
the mean time and the exit probability in milliseconds, without simulating:

```python
fp.exact_mean(drift, 0.5, 0.0, upper=1.0)  # 1.3164
fp.exact_prob_upper(0.8, 1.0, 0.0, upper=1.0, lower=-1.0)  # 0.8320
```

## Accuracy

Random one-dimensional problems with curved forces, noise that varies with time or state, and barriers
that move, compared with the Fokker–Planck equation ([script](https://github.com/enestalhagunay/first-passage/blob/main/benchmarks/random_problems.py),
[data](https://github.com/enestalhagunay/first-passage/blob/main/benchmarks/random_problems.csv)):

| Error of the mean time: median (worst) | step 0.1 | step 0.05 | step 0.02 |
|---|---|---|---|
| Plain simulation | 26% (98%) | 20% (72%) | 13% (47%) |
| Barriers moved by `barrier_shift` | 3.1% (33%) | 1.8% (18%) | 0.8% (7.8%) |
| Textbook bridge formula | 2.4% (26%) | 1.4% (15%) | 0.5% (6.2%) |
| **first-passage** | **0.2% (3.8%)** | **0.1% (0.6%)** | **0.1% (0.8%)** |

These are 57 problems with 200,000 paths each, so differences below 0.3% are chance. In three more, the
package stopped with an error, for the reason in the fourth of the limits below.

Eight models with two components, such as neurons, populations and stochastic volatility, agree with
brute force to within 0.9% at a step of 0.05, most of them to within 0.4%. A plain simulation is off by
up to 19% there ([script](https://github.com/enestalhagunay/first-passage/blob/main/benchmarks/two_components.py), [data](https://github.com/enestalhagunay/first-passage/blob/main/benchmarks/two_components.csv)).

**Speed.** On one core, a path takes about 50 ns per step with constant noise, and 100 to 350 ns with
noise that is a function. That is 2 to 12 times as long as in a plain NumPy loop. But for an error
below 1% in the three problems at the top, the plain loop needs over a hundred times more steps.

## Limits

- With constant drift and noise, and one barrier that is fixed or moves in a straight line, the
  result is exact for any time step. Otherwise the error shrinks like dt² if the noise is constant,
  and like dt or faster if it varies smoothly. A good first step is 1/20 of the shortest time scale
  of the model. Then use `check_step`.
- Noise that vanishes at the barrier is harder. The fixation time of an allele (noise √(x(1−x)),
  barriers at 0 and 1) comes out 1.5% too long with a step of 0.05, and 0.5% or less with 0.01.
- If the noise jumps from one value to another at some state, expect errors of 1–2% that a smaller
  step reduces only slowly.
- With a single barrier, the noise should not grow faster than linearly on the other side, unless a
  force holds the paths back. If it does, paths can leap over the barrier from far away. You then
  get a warning, or an error if the numbers overflow.
- Two barriers are handled one at a time. That is accurate as long as the noise per step is below a
  quarter of the gap between them, and you get a warning if it is not so at the start. A gap that
  narrows later does little harm, because few paths are still inside by then.
- The equation is read in the Itô sense and driven by white noise. There are no jumps. For coloured
  noise, make the noise a component of the state.
- You get the time and the barrier, not the values of the other components at the crossing.

## When to use something else

For one-dimensional decision models whose noise does not depend on the position, use
[PyDDM](https://pyddm.readthedocs.io). It solves for the whole distribution instead of simulating,
which takes milliseconds and has no sampling noise. To fit decision models to data, use PyDDM or
[HSSM](https://lnccbrown.github.io/HSSM/).

This package is for models with several components, for problems that such tools do not cover, and for
simulators that you already have.

## How it works

Take a step that starts at a distance *a* from the barrier and ends at a distance *b* on the same side,
with noise amplitude σ. It touched the barrier in between with probability exp(−2*ab*/(σ²dt)).

If it did, or if it ended beyond the barrier, let τ be the crossing time as a fraction of the step.
Then τ/(1−τ) has an inverse Gaussian distribution with mean *a*/*b* and shape *a*²/(σ²dt).

The steps are Euler–Maruyama steps with the drift averaged over the step. If the noise depends on the
state, two things are added:

- Distances to the barrier are measured in the coordinate ∫dx/σ(x), in which the noise is constant.
- Steps near a barrier follow the noise: they solve dx/dw = σ(x) over the Brownian increment, so that
  the path ends up in the right place in that coordinate. Other steps get the correction terms of
  Platen's explicit weak scheme of order 2.

The tests compare all of this with closed-form results: the inverse Gaussian distribution at steps up
to twice the mean crossing time, exit from an interval, Siegert's formula for a noisy neuron, Kramers'
escape rate, geometric Brownian motion and Wright–Fisher fixation times.

## References

- Broadie, Glasserman & Kou (1997). A continuity correction for discrete barrier options.
  *Mathematical Finance* 7, 325–349. [doi:10.1111/1467-9965.00035](https://doi.org/10.1111/1467-9965.00035)
- Giraudo & Sacerdote (1999). An improved technique for the simulation of first passage times for
  diffusion processes. *Communications in Statistics – Simulation and Computation* 28, 1135–1163.
  [doi:10.1080/03610919908813596](https://doi.org/10.1080/03610919908813596)
- Gobet (2000). Weak approximation of killed diffusion using Euler schemes. *Stochastic Processes and
  their Applications* 87, 167–197. [doi:10.1016/S0304-4149(99)00109-X](https://doi.org/10.1016/S0304-4149(99)00109-X)
- Kloeden & Platen (1992). *Numerical Solution of Stochastic Differential Equations*, chapter 15.
  Springer. [doi:10.1007/978-3-662-12616-5](https://doi.org/10.1007/978-3-662-12616-5)
- Michael, Schucany & Haas (1976). Generating random variates using transformations with multiple
  roots. *The American Statistician* 30, 88–90.
  [doi:10.1080/00031305.1976.10479147](https://doi.org/10.1080/00031305.1976.10479147)

## Contributing

Bug reports and problems where the answer looks wrong are welcome, especially with a known exact result.
See [CONTRIBUTING.md](https://github.com/enestalhagunay/first-passage/blob/main/CONTRIBUTING.md). MIT licence.
