"""Barriers, and the bookkeeping of which path has reached which one."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from ._bridge import first_hit, mean_amplitude
from ._result import PassageResult
from ._types import Array, BarrierLike

# Noise amplitude that the paths with the given indices would have at a given level.
AmplitudeAt: TypeAlias = Callable[[Array, NDArray[np.intp]], Array]


class Watch:
    """Follows a set of paths and records when each one first reaches a barrier.

    ``running`` holds the indices of the paths that have not reached one yet. All
    arrays passed in have one entry for each of those.
    """

    def __init__(
        self,
        upper: BarrierLike,
        lower: BarrierLike,
        t: float,
        y: Array,
        bridge: bool,
        rng: np.random.Generator,
    ) -> None:
        if upper is None and lower is None:
            raise ValueError("give at least one barrier: upper, lower or both")
        n = y.size
        self._upper, self._lower = Barrier(upper, n, "upper"), Barrier(lower, n, "lower")
        self._bridge, self._rng = bridge, rng
        self.times, self.sides = np.full(n, np.nan), np.zeros(n, dtype=np.int8)
        self.running = np.arange(n)
        self._first_step = True
        self._leaps = 0

        # Paths that start on or beyond a barrier finish at once.
        up, low = self._upper.at(t, self.running), self._lower.at(t, self.running)
        if np.any(up <= low):
            raise ValueError("upper must be above lower")
        self.sides[y >= up], self.sides[y <= low] = 1, -1
        self.times[self.sides != 0] = t
        self._set(t, y, up, low)
        self._drop(self.sides != 0)

    def limits(self, t: float) -> tuple[Array, Array]:
        """The barriers at time ``t``, infinite where there is none."""
        return self._lower.at(t, self.running), self._upper.at(t, self.running)

    def closer_than(self, distance: Array) -> NDArray[np.intp]:
        """Indices of the running paths that are closer than this to a barrier."""
        return np.flatnonzero((self._up - self._y < distance) | (self._y - self._low < distance))

    def step(
        self,
        t: float,
        y: Array,
        amplitude: Array,
        amplitude_at: AmplitudeAt | None = None,
    ) -> NDArray[np.bool_] | None:
        """Advance to time ``t``, at which the paths are at ``y``.

        ``amplitude`` is the noise amplitude during the step. If it varies, that is only a
        rough value, and ``amplitude_at(level, which)`` gives the amplitude that the paths
        with indices ``which`` would have at a given level.

        Returns which of the running paths finished, or None if none did.
        """
        low, up = self.limits(t)
        when_up = when_low = np.array(math.inf)
        if self._upper.exists:
            when_up = self._hit(t, y, self._up, up, 1.0, amplitude, amplitude_at)
        if self._lower.exists:
            when_low = self._hit(t, y, self._low, low, -1.0, amplitude, amplitude_at)
        self._first_step = False

        when = np.minimum(when_up, when_low)
        done = np.isfinite(when)
        started_at, h = self._t, t - self._t
        self._set(t, y, up, low)
        if not done.any():
            return None
        finished = self.running[done]
        self.times[finished] = started_at + when[done] * h
        self.sides[finished] = np.where(when_up <= when_low, 1, -1)[done]
        self._drop(done)
        return done

    def _hit(
        self,
        t: float,
        y: Array,
        before: Array,
        after: Array,
        side: float,
        amplitude: Array,
        amplitude_at: AmplitudeAt | None,
    ) -> Array:
        """When each path first reaches a barrier that moves from ``before`` to ``after``."""
        if not before.ndim:  # An infinite value means that there is no barrier at that time.
            if np.isinf(before):
                # If it appears at time t, it catches the paths that are beyond it by then.
                return np.where(side * (after - y) <= 0, 1.0, math.inf)
            if np.isinf(after):
                after = before  # It was there until now.
        h = t - self._t
        var = amplitude**2 * h
        self._check_step(var)
        start, end = side * (before - self._y), side * (after - y)
        if amplitude_at is None:
            return first_hit(start, end, var, self._rng, self._bridge)

        leap = np.zeros(y.size, dtype=bool)  # crossing now would be a leap: see result()

        def refine(near: NDArray[np.intp]) -> Array:
            start_mean = mean_amplitude(
                lambda level: amplitude_at(level, near), self._y[near], _subset(before, near)
            )
            leap[near] = amplitude_at(self._y[near], near) > 3.0 * start_mean
            # For a path that ended beyond the barrier there is nothing to evaluate, and only
            # the time within the step depends on this.
            end_mean = start_mean.copy()
            short = end[near] > 0
            left = near[short]
            if left.size:
                end_mean[short] = mean_amplitude(
                    lambda level: amplitude_at(level, left), y[left], _subset(after, left)
                )
            return start_mean * end_mean * h

        # The factor allows for amplitudes that are twice as large closer to the barrier.
        when = first_hit(start, end, 4.0 * var, self._rng, self._bridge, refine)
        self._leaps += int(np.count_nonzero(leap & np.isfinite(when)))
        return when

    def result(self, t0: float, t_max: float) -> PassageResult:
        # Where a path starts its step, the noise can be several times what it is on the way to
        # the barrier. The path should then slow down as it gets closer. If it crosses in that
        # step all the same, the step was too coarse.
        share = self._leaps / self.times.size
        if share > 0.001:
            warnings.warn(
                f"{share:.1%} of the paths reached the barrier in a single step from a place where "
                f"the noise is much larger, so they arrived too early. The mean can be off by "
                f"several times that. A smaller dt helps, but slowly.",
                stacklevel=3,
            )
        return PassageResult(self.times, self.sides, t0, t_max)

    def _set(self, t: float, y: Array, up: Array, low: Array) -> None:
        self._t, self._y, self._up, self._low = t, y, up, low

    def _drop(self, done: NDArray[np.bool_]) -> None:
        keep = ~done
        self.running, self._y = self.running[keep], self._y[keep]
        self._up, self._low = _subset(self._up, keep), _subset(self._low, keep)

    def _check_step(self, var: Array) -> None:
        # The two barriers are treated one at a time, which is accurate only while one
        # step cannot plausibly span the gap between them: with constant coefficients,
        # an error appears once the noise per step exceeds about a third of the gap.
        # Checked on the first step only, because a gap that closes ends every path.
        if self._first_step and self._bridge and np.any((self._up - self._low) ** 2 < 16.0 * var):
            self._first_step = False
            warnings.warn(
                "One step can span much of the gap between the barriers. "
                "Reduce dt until the noise per step is below a quarter of the gap.",
                stacklevel=5,
            )


class Barrier:
    def __init__(self, value: BarrierLike, n: int, name: str) -> None:
        self.name, self.exists = name, value is not None
        self._function = value if callable(value) else None
        self._value = np.array(math.inf if name == "upper" else -math.inf)
        if self.exists and self._function is None:
            self._value = np.array(value, dtype=float)
            if np.isnan(self._value).any():
                raise ValueError(f"{name} is nan")
            if self._value.ndim and self._value.shape != (n,):
                raise ValueError(f"an array for {name} needs one entry per path ({n})")

    def at(self, t: float, running: NDArray[np.intp]) -> Array:
        if self._function is None:
            return self._value[running] if self._value.ndim else self._value
        value = np.asarray(self._function(t), dtype=float)
        # Plus infinity for the upper barrier means that there is none now. Minus infinity
        # makes no sense, and the other way round for the lower barrier.
        if value.ndim or np.isnan(value) or value == -self._value:
            raise ValueError(f"{self.name}(t) must return one number, but gave {value} at t={t:g}")
        return value


def _subset(value: Array, keep: NDArray[Any]) -> Array:
    return value[keep] if value.ndim else value
