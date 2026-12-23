"""Exact mean exit times and exit probabilities in one dimension."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from ._types import Array, CoefficientLike, check_order

__all__ = ["exact_mean", "exact_prob_upper"]

# Numbers of cells to try, between the barriers or in each block of a half-line.
_GRIDS = [4_000, 16_000, 64_000, 256_000, 1_024_000]
_MAX_BLOCKS = 48

_Function = Callable[[Array], Array]


def exact_mean(
    drift: CoefficientLike,
    diffusion: CoefficientLike,
    x0: ArrayLike,
    *,
    upper: float | None = None,
    lower: float | None = None,
) -> float | Array:
    """Mean first-passage time by quadrature, without simulating anything.

    For a one-dimensional process whose coefficients and barriers do not depend on
    time. Use it as a reference for :func:`simulate`, or instead of it when the mean is
    all you need.

    Parameters
    ----------
    drift, diffusion : callable or constant
        As in :func:`simulate`. Callables are evaluated at ``t = 0``.
    x0 : float or array
        Starting points.
    upper, lower : float, optional
        Barriers; give at least one.

    Returns
    -------
    float or array
        ``inf`` if there is a single barrier that the process may never reach, or that
        it reaches after an infinite time on average.

    Notes
    -----
    The grid is refined until the result changes by less than 1e-5 of its value, which
    leaves an error of about 1e-6. If it does not settle, there is a warning.

    The noise may vanish at a barrier, but nowhere else, because a process cannot be
    followed past such a point. If it does, put a barrier next to that point:
    ``lower=1e-6``, say, for geometric Brownian motion, which never reaches zero.

    With a single barrier, the state space is searched in steps that double in size until
    nothing more turns up, so a potential well that is hidden behind a very high barrier
    can be missed.

    Examples
    --------
    Brownian motion leaving ``(-1, 1)`` takes ``1 - x0**2`` on average:

    >>> round(exact_mean(0.0, 1.0, 0.5, upper=1.0, lower=-1.0), 6)
    0.75
    """
    f, g, x = _function(drift, "drift"), _function(diffusion, "diffusion"), _starts(x0)
    low = -math.inf if lower is None else float(lower)
    up = math.inf if upper is None else float(upper)
    if math.isinf(low) and math.isinf(up):
        raise ValueError("give at least one barrier: upper, lower or both")
    if math.isinf(low):
        out = _settled(lambda cells: _mean_one_barrier(f, g, x, up, cells))
    elif math.isinf(up):
        # Mirror the axis so that the barrier is above.
        f_, g_ = (lambda y: -f(-y)), (lambda y: g(-y))
        out = _settled(lambda cells: _mean_one_barrier(f_, g_, -x, -low, cells))
    else:
        out = _settled(lambda cells: _mean_two_barriers(f, g, x, low, up, cells))
    return float(out) if x.ndim == 0 else out


def exact_prob_upper(
    drift: CoefficientLike,
    diffusion: CoefficientLike,
    x0: ArrayLike,
    *,
    upper: float,
    lower: float,
) -> float | Array:
    """Probability of reaching ``upper`` before ``lower``, by quadrature.

    Arguments as in :func:`exact_mean`, with both barriers required.

    Examples
    --------
    >>> round(exact_prob_upper(0.0, 1.0, 0.5, upper=1.0, lower=-1.0), 6)
    0.75
    """
    x = _starts(x0)
    _check_inside(x, lower, upper)
    f = _function(drift, "drift")
    g = _positive(_function(diffusion, "diffusion"), 0.5 * (lower + upper))

    def solve(cells: int) -> Array:
        edges = _grid(lower, upper, cells, x)
        scale = _running_sum(_integrate(f, g, edges)[0])
        return np.asarray(np.exp(scale - scale[-1])[np.searchsorted(edges, x)])

    out = _settled(solve)
    return float(out) if x.ndim == 0 else out


# With phi(x) = int 2 drift / diffusion**2, the scale and speed densities are
#     s = exp(-phi)   and   m = exp(phi) * 2 / diffusion**2,
# and mean exit times are double integrals of s and m. Both can span hundreds of orders
# of magnitude in a deep potential well, so everything is accumulated as logarithms.


def _settled(solve: Callable[[int], Array]) -> Array:
    """Refine the grid until the result stops changing."""
    old = solve(_GRIDS[0])
    for cells in _GRIDS[1:]:
        new = solve(cells)
        if np.allclose(new, old, rtol=1e-5, atol=0.0):
            return new
        with np.errstate(divide="ignore", invalid="ignore"):
            old, change = new, float(np.max(np.abs(new - old) / np.abs(new)))
    warnings.warn(
        f"The result still changed by a fraction of {change:.1g} when the grid was last refined.",
        stacklevel=3,
    )
    return old


def _mean_two_barriers(
    f: _Function, g: _Function, x: Array, lower: float, upper: float, cells: int
) -> Array:
    _check_inside(x, lower, upper)
    edges = _grid(lower, upper, cells, x)
    scale, speed, later, earlier, _ = _integrate(f, _positive(g, 0.5 * (lower + upper)), edges)
    left = _running_sum(scale)  # log of the integral of s from the lower barrier
    right = _running_sum(scale, backwards=True)  # and to the upper barrier
    below = _running_sum(np.logaddexp(left[:-1] + speed, earlier))
    above = _running_sum(np.logaddexp(right[1:] + speed, later), backwards=True)
    with np.errstate(over="ignore"):
        mean = np.exp(right + below - left[-1]) + np.exp(left + above - left[-1])
    return np.asarray(mean[np.searchsorted(edges, x)])


def _mean_one_barrier(f: _Function, g: _Function, x: Array, upper: float, cells: int) -> Array:
    if not np.all(x <= upper):
        raise ValueError("x0 must be on the inner side of the barrier")
    width = float(np.max(upper - x))
    if width == 0.0:
        return np.zeros(x.shape)
    width = max(width, 1e-7 * abs(upper))  # so that rounding does not spoil the narrow cells
    edges = _grid(upper - width, upper, cells, x)
    g = _positive(g, upper - 0.5 * width)
    scale, speed, later, _, _ = _integrate(f, g, edges)
    to_upper = _running_sum(scale, backwards=True)
    near = _running_sum(np.logaddexp(_running_sum(speed)[:-1] + scale, later), backwards=True)

    # The state space has no lower end. All that matters of the part below edges[0] is the
    # integral of m over it. Add it up in blocks that double in width, until two in a row
    # contribute nothing. If that never happens the integral, and so the mean, is infinite.
    far, quiet, end, phi_end = -math.inf, 0, edges[0], 0.0
    for _ in range(_MAX_BLOCKS):
        block = np.linspace(end, end - width, cells + 1)  # going away from the barrier
        _, speed, _, _, phi_end = _integrate(f, g, block, phi_end)
        added = float(np.logaddexp.reduce(speed))
        quiet = quiet + 1 if added < far - 32.0 else 0
        far = float(np.logaddexp(far, added))
        if quiet == 2:
            break
        end, width = block[-1], 2.0 * width
    else:
        return np.where(x == upper, 0.0, math.inf)
    with np.errstate(over="ignore"):
        mean = np.exp(near) + np.exp(to_upper + far)
    return np.asarray(mean[np.searchsorted(edges, x)])


def _starts(x0: ArrayLike) -> Array:
    x = np.asarray(x0, dtype=float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError("x0 must be a finite number or an array of them")
    return x


def _function(value: CoefficientLike, name: str) -> _Function:
    if callable(value):
        check_order(value, name)
        call = value
        return lambda y: np.broadcast_to(np.asarray(call(0.0, y), dtype=float), y.shape)
    constant = float(value)  # type: ignore[arg-type]
    return lambda y: np.full(y.shape, constant)


def _positive(g: _Function, inside: float) -> _Function:
    """g or -g, whichever is positive at a given point. The sign has no meaning."""
    return (lambda y: -g(y)) if g(np.array([inside]))[0] < 0 else g


def _grid(low: float, high: float, cells: int, x: Array) -> Array:
    """Evenly spaced edges of cells, with the points ``x`` added."""
    return np.union1d(np.linspace(low, high, cells + 1), x)


def _integrate(
    f: _Function, g: _Function, edges: Array, start: float = 0.0
) -> tuple[Array, Array, Array, Array, float]:
    """Logarithms of the integrals that each cell contributes, and phi at the last edge.

    The integrals are those of s, of m, and of s(y) m(z) over the pairs in which y comes later
    than z and over those in which it comes earlier, in the direction of ``edges``. Drift and
    noise count as constant within a cell. No matter how steeply phi rises there, which it does
    if the noise is weak, the integrals are then exact. ``start`` is phi at the first edge.
    """
    # Using the middle of each cell keeps the barriers out of it, where the noise may vanish.
    middle = 0.5 * (edges[1:] + edges[:-1])
    drift, noise = f(middle), g(middle)
    if not (np.isfinite(drift).all() and np.isfinite(noise).all()):
        raise ValueError("drift and diffusion must be finite everywhere inside the barriers")
    if np.any(noise <= 0.0):
        raise ValueError(
            "diffusion vanishes somewhere inside the barriers, and the process cannot be "
            "followed past that point. Put a barrier next to it, for example lower=1e-6 for a "
            "process that stays positive."
        )
    width, density = np.diff(edges), np.log(2.0 / noise**2)
    rise = 2.0 * drift / noise**2 * width
    phi_at_edges = start + np.cumsum(rise)
    phi = phi_at_edges - 0.5 * rise
    size = np.log(np.abs(width))
    single, double = size + _log_sinhc(0.5 * rise), 2.0 * size + density
    return (
        single - phi,
        single + phi + density,
        double + _log_triangle(rise),
        double + _log_triangle(-rise),
        float(phi_at_edges[-1]),
    )


def _log_sinhc(z: Array) -> Array:
    """log(sinh(z) / z), the integral of exp(2 z (u - 1/2)) over 0 < u < 1."""
    z = np.abs(z)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = z + np.log(-np.expm1(-2.0 * z) / (2.0 * z))
    return np.where(z < 1e-3, z**2 / 6.0, out)


def _log_triangle(r: Array) -> Array:
    """log((r - 1 + exp(-r)) / r**2), the integral of exp(-r (u - v)) over 0 < v < u < 1."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out = np.where(r > -30.0, np.log(r + np.expm1(-r)), -r) - 2.0 * np.log(np.abs(r))
        series = np.log(0.5 - r / 6.0 + r**2 / 24.0 - r**3 / 120.0)
    return np.where(np.abs(r) < 1e-2, series, out)


def _running_sum(logs: Array, backwards: bool = False) -> Array:
    """Log of the running sum over the cells, at their edges."""
    if backwards:
        return _running_sum(logs[::-1])[::-1]
    return np.append(-math.inf, np.logaddexp.accumulate(logs))


def _check_inside(x: Array, lower: float, upper: float) -> None:
    if not lower < upper:
        raise ValueError("upper must be above lower")
    if np.any((x < lower) | (x > upper)):
        raise ValueError("x0 must lie between the barriers")
