"""First-passage times by simulation, or from trajectories that already exist."""

from __future__ import annotations

import math
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._model import Model
from ._result import PassageResult, StepCheck
from ._types import Array, BarrierLike, CoefficientLike, SeedLike, check_order
from ._watch import Watch

__all__ = ["check_step", "from_paths", "simulate"]

_STREAM = 0x66707431  # arbitrary, but changing it changes every seeded result


def simulate(
    drift: CoefficientLike,
    diffusion: CoefficientLike,
    x0: ArrayLike,
    *,
    upper: BarrierLike = None,
    lower: BarrierLike = None,
    dt: float,
    t_max: float,
    t0: float = 0.0,
    n_paths: int | None = None,
    component: int = 0,
    path_args: tuple[ArrayLike, ...] = (),
    bridge: bool = True,
    seed: SeedLike = None,
) -> PassageResult:
    r"""Simulate when a diffusion first reaches a barrier.

    The process is the Ito equation

    .. math:: dX = \text{drift}(t, X)\,dt + \text{diffusion}(t, X)\,dW

    The crossings that happen between two grid times, which a plain simulation
    misses, are added back, and each crossing time is drawn from its distribution
    within the step. Paths stop as soon as they cross.

    Parameters
    ----------
    drift, diffusion : callable or constant
        Called as ``f(t, x)``, with a float ``t`` and the states ``x`` of the paths
        that are still running: shape ``(n,)`` for a one-dimensional process and
        ``(n, d)`` otherwise. They must work on all paths at once. They are never
        called with a state beyond a barrier.

        ``drift`` returns the same shape as ``x``. ``diffusion`` may return

        - a number, or an array with the shape of ``x``: independent noise in each
          component;
        - an array of shape ``(n, d, m)``: ``m`` noise sources shared between the
          components. A constant ``(d, m)`` array may be passed directly.
    x0 : float or array
        With ``n_paths``, one starting state that every path shares. Without it, the
        first axis of ``x0`` runs over paths.
    upper, lower : float, callable or array, optional
        Barriers; give at least one. A callable gets the time ``t`` and returns a
        number, for barriers that move. It may return infinity while there is no barrier.
        An array gives each path its own barrier.
    dt : float
        Time step.
    t_max : float
        Time at which to give up on paths that have not crossed.
    t0 : float
        Starting time.
    n_paths : int, optional
        Number of paths. See ``x0``.
    component : int
        Which component of a multi-dimensional state the barriers apply to.
    path_args : tuple of arrays
        Parameters that differ from path to path. The first axis of each array runs
        over paths. They are passed to ``drift`` and ``diffusion`` after ``x``, with
        the entries of finished paths removed, so they always line up with ``x``.
    bridge : bool
        If false, look at the barriers only at grid times, as most simulators do.
        Useful for seeing how large the error would have been.
    seed : int, numpy.random.Generator or None
        An integer makes the result reproducible. The numbers drawn from it are
        independent of those that ``numpy.random.default_rng`` draws from the same integer,
        so one seed can safely serve for ``x0`` or ``path_args`` too.

    Returns
    -------
    PassageResult

    Notes
    -----
    With constant coefficients and one barrier that is fixed or moves linearly, the
    result is exact for any ``dt``. Otherwise there is an error that shrinks like
    ``dt**2`` if the noise is constant, and like ``dt`` or faster if it varies smoothly.
    :func:`check_step` measures it for your problem.

    You get a warning if one step can span much of the gap between two barriers, or if
    paths leap over a barrier from a region where the noise is much larger.

    Examples
    --------
    Decision times of a drift-diffusion model with two bounds:

    >>> result = simulate(
    ...     drift=0.8, diffusion=1.0, x0=0.0, upper=1.0, lower=-1.0,
    ...     dt=0.01, t_max=50.0, n_paths=100_000, seed=1,
    ... )
    >>> round(result.mean(), 2), round(result.prob_upper, 2)
    (0.83, 0.83)
    """
    dt, t0, t_max = float(dt), float(t0), float(t_max)
    if not (dt > 0 and math.isfinite(dt)):
        raise ValueError("dt must be a positive number")
    if not (t_max > t0 and math.isfinite(t_max)):
        raise ValueError("t_max must be finite and larger than t0")

    x = _starting_states(x0, n_paths)
    n = x.shape[0]
    d = None if x.ndim == 1 else x.shape[1]
    if d is None and component != 0:
        raise ValueError("component applies only to multi-dimensional states")
    if d is not None and not -d <= component < d:
        raise ValueError(f"component={component} is out of range for a state of size {d}")
    args = tuple(np.asarray(a) for a in path_args)
    if any(a.ndim == 0 or a.shape[0] != n for a in args):
        raise ValueError(f"each array in path_args needs {n} entries on its first axis")

    rng = _generator(seed)
    model = Model(drift, diffusion, d, component)
    watch = Watch(upper, lower, t0, x[model.watched], bridge, rng)
    x, args = x[watch.running], tuple(a[watch.running] for a in args)

    # The small tolerance stops rounding from adding a step of almost zero length.
    n_steps = max(1, math.ceil((t_max - t0) / dt * (1.0 - 1e-12)))
    t = t0
    for k in range(1, n_steps + 1):
        if not x.size:
            break
        t_next = t_max if k == n_steps else t0 + k * dt
        x_next, amplitude, amplitude_at = model.step(t, t_next, x, watch, args, rng)
        done = watch.step(t_next, x_next[model.watched], amplitude, amplitude_at)
        t, x = t_next, x_next
        if done is not None:
            x, args = x[~done], tuple(a[~done] for a in args)
    return watch.result(t0, t_max)


def from_paths(
    t: ArrayLike,
    x: ArrayLike,
    *,
    sigma: CoefficientLike,
    upper: BarrierLike = None,
    lower: BarrierLike = None,
    axis: int = 0,
    bridge: bool = True,
    seed: SeedLike = None,
) -> PassageResult:
    """First-passage times of trajectories that you already have.

    Works with the output of any solver, as long as the noise amplitude is known.

    Parameters
    ----------
    t : array, shape (n_times,)
        Increasing grid times. They need not be evenly spaced.
    x : array
        The quantity that the barriers apply to: shape ``(n_times,)`` for one path or
        ``(n_times, n_paths)`` for many. Set ``axis=1`` if yours is
        ``(n_paths, n_times)``.
    sigma : float, array or callable
        Noise amplitude of that quantity, that is, the factor in front of ``dW``. Use 0
        for a quantity with no noise of its own, such as a position that is driven by a
        noisy velocity. If the amplitude varies, pass a callable of ``(t, x)``, where
        ``x`` holds the states at one grid time, or an array with the shape of ``x``.
        The callable is more accurate, because it can be evaluated between a path and the
        barrier.
    upper, lower : float, callable or array, optional
        As in :func:`simulate`.
    axis : int
        The axis of ``x`` that runs over time.
    bridge, seed
        As in :func:`simulate`.

    Returns
    -------
    PassageResult

    Notes
    -----
    Pass every step that the solver took. If only every tenth step was saved, the
    path between two saved points is no longer close to a Brownian bridge with
    constant ``sigma``, unless the coefficients barely change over that time.

    This adds back the crossings between grid times. It cannot undo errors that the
    solver made in the trajectories themselves.

    Examples
    --------
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> t = np.linspace(0.0, 20.0, 2001)
    >>> steps = 0.01 + 0.1 * rng.standard_normal((2000, 5000))
    >>> x = np.vstack([np.zeros(5000), np.cumsum(steps, axis=0)])
    >>> result = from_paths(t, x, sigma=1.0, upper=1.0, lower=-1.0, seed=0)
    >>> result.n_censored
    0
    """
    times, paths = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
    if times.ndim != 1 or times.size < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("t must be a one-dimensional array of increasing times")
    if paths.ndim not in (1, 2):
        raise ValueError("x must have shape (n_times,) or (n_times, n_paths)")
    if axis not in range(-paths.ndim, paths.ndim):
        raise ValueError(f"{axis=} is out of range for x of shape {paths.shape}")
    if paths.shape[axis] != times.size:
        raise ValueError(
            f"x has {paths.shape[axis]} entries along axis {axis}, but there are {times.size} "
            f"times. Use axis= to say which axis of x runs over time."
        )
    if not np.isfinite(paths).all():
        raise ValueError("x contains infinite or nan values")
    if callable(sigma):
        check_order(sigma, "sigma")
    else:
        amplitude = np.abs(np.asarray(sigma, dtype=float))
        if amplitude.ndim and amplitude.shape != paths.shape:
            raise ValueError("an array for sigma must have the shape of x")
        if not np.isfinite(amplitude).all():
            raise ValueError("sigma contains infinite or nan values")
        amplitude = np.broadcast_to(amplitude, paths.shape)
        amplitude = np.moveaxis(amplitude, axis, 0).reshape(times.size, -1)
    paths = np.moveaxis(paths, axis, 0).reshape(times.size, -1)

    watch = Watch(upper, lower, float(times[0]), paths[0], bridge, _generator(seed))
    for k in range(1, times.size):
        running = watch.running
        if not running.size:
            break
        before, now, y = paths[k - 1, running], float(times[k]), paths[k, running]
        if callable(sigma):
            middle, everyone = 0.5 * (float(times[k - 1]) + now), np.arange(running.size)
            amplitude_at = partial(_evaluate, sigma, middle, watch.limits(middle))
            rough = np.maximum(amplitude_at(before, everyone), amplitude_at(y, everyone))
            watch.step(now, y, rough, amplitude_at)
        else:
            watch.step(now, y, np.sqrt(amplitude[k - 1, running] * amplitude[k, running]))
    return watch.result(float(times[0]), float(times[-1]))


def _evaluate(
    sigma: Any, t: float, limits: tuple[Array, Array], level: Array, which: NDArray[np.intp]
) -> Array:
    """Noise amplitude that the paths with indices ``which`` would have at ``level``."""
    level = np.clip(level, *(a[which] if a.ndim else a for a in limits))
    out = np.asarray(sigma(t, level), dtype=float)
    if not np.isfinite(out).all():
        raise ValueError(f"sigma is infinite or nan at t={t:g}")
    return np.abs(np.broadcast_to(out, level.shape))


def check_step(
    drift: CoefficientLike,
    diffusion: CoefficientLike,
    x0: ArrayLike,
    *,
    dt: float,
    seed: SeedLike = None,
    **kwargs: Any,
) -> StepCheck:
    """Is the time step small enough?

    Runs :func:`simulate` with ``dt`` and with ``dt / 2`` and compares the mean
    times. If they agree, the step is small enough for the precision that this many
    paths can give.

    Takes the arguments of :func:`simulate` and returns a :class:`StepCheck`. Print it
    for a verdict in words, which includes how large an effect the check would have
    noticed.
    """
    rng = _generator(seed)
    coarse = simulate(drift, diffusion, x0, dt=dt, seed=rng, **kwargs)
    fine = simulate(drift, diffusion, x0, dt=dt / 2, seed=rng, **kwargs)
    return StepCheck(
        dt=float(dt),
        coarse=coarse.restricted_mean(),
        coarse_sem=coarse.restricted_sem(),
        fine=fine.restricted_mean(),
        fine_sem=fine.restricted_sem(),
    )


def _generator(seed: SeedLike) -> np.random.Generator:
    # People use one integer for everything. If x0 came from default_rng(1) and the noise
    # from default_rng(1) as well, the two would be the same numbers, and the result badly
    # wrong. So give integers a stream of their own.
    if seed is None or isinstance(seed, (int, np.integer)):
        seed = np.random.SeedSequence(seed, spawn_key=(_STREAM,))
    return np.random.default_rng(seed)


def _starting_states(x0: ArrayLike, n_paths: int | None) -> Array:
    x = np.array(x0, dtype=float)
    if n_paths is None:
        if x.ndim not in (1, 2) or not x.size:
            raise ValueError("give n_paths, or an x0 whose first axis runs over paths")
    else:
        if int(n_paths) != n_paths or n_paths < 1:
            raise ValueError("n_paths must be a positive integer")
        if x.ndim > 1:
            raise ValueError(
                "with n_paths, x0 is one starting state: a number or a one-dimensional array. "
                "Leave n_paths out to give each path its own starting state."
            )
        x = np.broadcast_to(x, (int(n_paths), *x.shape)).copy()
    if not np.isfinite(x).all():
        raise ValueError("x0 contains infinite or nan values")
    return x
