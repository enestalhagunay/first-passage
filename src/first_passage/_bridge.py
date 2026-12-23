"""Crossings of a barrier inside one time step.

A simulated path is known only at grid times. Between two grid times an
Euler-Maruyama step with noise amplitude ``sigma`` is a Brownian bridge, so the
chance that it touched a barrier in between, and the time at which it did, have
closed forms. Everything in this package rests on the two facts coded here.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._types import Array

__all__ = ["barrier_shift", "first_hit", "mean_amplitude"]

# -zeta(1/2) / sqrt(2 pi): Broadie, Glasserman & Kou (1997).
_SHIFT = 0.5825971579390107

# Crossings less likely than exp(-23), about 1e-10 per step, are not looked for.
_NEGLIGIBLE = 23.0

# Gauss-Legendre nodes and weights on (0, 1).
_NODES = [
    (0.5 - 0.5 * math.sqrt(0.6), 5.0 / 18.0),
    (0.5, 8.0 / 18.0),
    (0.5 + 0.5 * math.sqrt(0.6), 5.0 / 18.0),
]


def barrier_shift(sigma: ArrayLike, dt: ArrayLike) -> float | Array:
    """Distance to move a barrier when you cannot change the simulator.

    A simulator that looks at the barrier only at grid times behaves, to leading
    order, as if the barrier were ``0.5826 * sigma * sqrt(dt)`` further away than
    it is. Moving each barrier *towards the start* by that distance removes most
    of the error (Broadie, Glasserman & Kou 1997).

    Use it with software whose stepping loop you do not control. If you do control
    the loop, :func:`simulate` and :func:`from_paths` are more accurate.

    Parameters
    ----------
    sigma : float or array
        Noise amplitude at the barrier, in units of the state per square root of time.
    dt : float or array
        Time step of the simulator.

    Examples
    --------
    >>> round(barrier_shift(sigma=1.0, dt=0.01), 6)
    0.05826
    """
    if np.any(np.asarray(dt) <= 0):
        raise ValueError("dt must be positive")
    out = _SHIFT * np.abs(sigma) * np.sqrt(dt)
    return float(out) if np.ndim(out) == 0 else out


def first_hit(
    start: Array,
    end: Array,
    var: ArrayLike,
    rng: np.random.Generator,
    bridge: bool = True,
    refine: Callable[[NDArray[np.intp]], Array] | None = None,
) -> Array:
    """When does a step first reach a barrier, as a fraction of the step?

    Parameters
    ----------
    start : array, shape (n,)
        Distance to the barrier at the beginning of the step. Must be positive.
    end : array, shape (n,)
        Distance at the end of the step. Zero or negative means the step ended on
        or beyond the barrier.
    var : float or array broadcastable to (n,)
        Variance of the noise over the step, ``sigma**2 * dt``.
    rng : numpy.random.Generator
    bridge : bool
        If false, look only at the end of the step, as a plain simulator does, and
        report the crossing at the end of the step.
    refine : callable, optional
        Gives the exact variance for the paths with the given indices. In that case
        ``var`` only has to be an upper bound. It decides which paths are worth asking for.

    Returns
    -------
    array, shape (n,)
        Fraction of the step in ``(0, 1]``, or ``inf`` where there was no hit.
    """
    out = np.full(start.shape, np.inf)
    if not bridge:
        out[end <= 0] = 1.0
        return out
    product = 2.0 * start * end
    near = np.flatnonzero(product <= _NEGLIGIBLE * np.asarray(var))
    if not near.size:
        return out
    if refine is None:
        v = np.broadcast_to(var, start.shape)[near]
    else:
        v = refine(near)
        still_near = product[near] <= _NEGLIGIBLE * v
        near, v = near[still_near], v[still_near]
    a, b = start[near], end[near]
    # A path that ended short of the barrier touched it in between with this probability.
    with np.errstate(divide="ignore", invalid="ignore"):
        touched = np.exp(np.minimum(-product[near] / v, 0.0))
    hit = (b <= 0) | (rng.random(near.size) < touched)
    out[near[hit]] = _hit_time(a[hit], np.abs(b[hit]), v[hit], rng)
    return out


def mean_amplitude(amplitude: Callable[[Array], Array], y: Array, level: Array) -> Array:
    """Mean noise amplitude s between a path at ``y`` and a barrier at ``level``.

    In the coordinate int dx / s(x) the noise is constant, and the distance to the barrier
    in that coordinate is what decides how likely a crossing is. Dividing the plain distance
    by it gives the harmonic mean of s, computed here with a Gauss-Legendre rule. The change
    of variable to v = sqrt(distance from the barrier) keeps the rule accurate when s
    vanishes at the barrier like a square root. The rule never evaluates s at the barrier.
    """
    gap = level - y
    with np.errstate(divide="ignore"):
        inverse = sum(2.0 * v * w / amplitude(level - gap * v**2) for v, w in _NODES)
        return np.asarray(1.0 / inverse)


def _hit_time(a: Array, b: Array, var: Array, rng: np.random.Generator) -> Array:
    """Sample when a bridge that does reach the barrier reaches it first.

    ``a`` and ``b`` are the distances to the barrier at the two ends of the step.
    If tau is the hitting time as a fraction of the step, tau / (1 - tau) has an
    inverse Gaussian distribution with mean a / b and shape a**2 / var. It is drawn
    here with the method of Michael, Schucany & Haas (1976), rearranged so that
    nothing cancels or divides by zero when b or var is zero.
    """
    h = var * rng.standard_normal(a.shape) ** 2 / (2.0 * a)
    d = b + h + np.sqrt(h * (h + 2.0 * b))
    small = a / (a + d)
    # The larger root, chosen with probability b / (b + d). d >= b always.
    with np.errstate(invalid="ignore"):
        large = a * d / (a * d + b * b)
        pick_large = rng.random(a.shape) * (b + d) < b
    tau = np.where(pick_large, large, small)
    # Keep the time strictly inside the step even after rounding.
    return np.clip(tau, math.ulp(0.0), 1.0)
