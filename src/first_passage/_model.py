"""The equation being simulated, and how to advance it by one step."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._types import Array, CoefficientLike, check_order
from ._watch import AmplitudeAt, Watch


class Model:
    r"""``dX = drift dt + diffusion dW`` for many paths at once.

    ``d`` is None for a one-dimensional process, whose states have shape ``(n,)``, and
    the number of components otherwise, with states of shape ``(n, d)``.
    """

    def __init__(
        self, drift: CoefficientLike, diffusion: CoefficientLike, d: int | None, component: int
    ) -> None:
        self.drift = Coefficient(drift, d, "drift", matrix=False)
        self.diffusion = Coefficient(diffusion, d, "diffusion", matrix=True)
        self.watched: Any = ... if d is None else (..., component)
        self._d, self._component = d, component

    def step(
        self,
        t: float,
        t_next: float,
        x: Array,
        watch: Watch,
        args: tuple[Any, ...],
        rng: np.random.Generator,
    ) -> tuple[Array, Array, AmplitudeAt | None]:
        """States after one step, and the noise amplitude in the form ``watch.step`` needs.

        This is Euler-Maruyama with the drift averaged over the step. If the noise acts on
        each component separately and is not constant, the terms of Platen's explicit weak
        scheme of order 2 are added (Kloeden & Platen 1992, chapter 15). Paths that are close
        to a barrier get a more careful step in the component that the barrier applies to.
        """
        h, limits = t_next - t, watch.limits(t_next)
        slope, noise = self.drift(t, x, args), self.diffusion(t, x, args)
        dw, kick = self._kick(noise, x.shape, h, rng)
        ahead = x + slope * h
        slope_next = slope
        if not self.drift.constant:
            slope_next = self.drift(t_next, self._inside(ahead + kick, limits), args)
        x_next = x + 0.5 * h * (slope + slope_next) + kick
        size = self._amplitude(noise)
        if self.diffusion.constant:
            return x_next, size, None

        root = math.sqrt(h)
        if noise.ndim < 3:
            above = self.diffusion(t_next, self._inside(ahead + noise * root, limits), args)
            below = self.diffusion(t_next, self._inside(ahead - noise * root, limits), args)
            x_next += 0.25 * (above + below - 2.0 * noise) * dw
            x_next += 0.25 * (above - below) * (dw**2 - h) / root
            size = np.maximum(size, np.maximum(self._amplitude(above), self._amplitude(below)))

        middle = 0.5 * (t + t_next)
        amplitude_at = self._amplitude_at(middle, x, watch.limits(middle), args)
        near = watch.closer_than(5.0 * size * root)
        if near.size:
            pushed = self._driving_noise(noise, dw, kick)[near]
            slope = slope if slope.ndim < x.ndim else slope[near]
            x_next[self.watched][near] = self._follow_noise(
                t_next, h, x[near], x_next[near], slope, pushed, near, amplitude_at, limits, args
            )
        return x_next, size, amplitude_at

    def _follow_noise(
        self,
        t_next: float,
        h: float,
        x: Array,
        x_next: Array,
        slope: Array,
        dw: Array,
        which: NDArray[np.intp],
        amplitude_at: AmplitudeAt,
        limits: tuple[Array, Array],
        args: tuple[Any, ...],
    ) -> Array:
        """A better step of the watched component, for some of the paths.

        It does half of its drift, then follows the noise alone, which means solving
        dy/dw = s(y) over the Brownian increment, and then does the other half of its drift.
        That way it lands where it should in the coordinate int dy / s(y), in which the noise
        is constant and the crossings are computed. Following the noise like this belongs to
        the Stratonovich form of the equation, so s s' / 2 is taken off the drift.
        """

        def s(level: Array) -> Array:
            return amplitude_at(level, which)

        nudge = 0.25 * math.sqrt(h)
        y = x[self.watched]
        pull = self._part(slope) - _half_gradient(s, y, nudge)
        y = _follow(s, y + 0.5 * h * pull, dw)
        there = self._inside(
            self._replace(x_next, y + 0.5 * h * pull), tuple(_subset(a, which) for a in limits)
        )
        if not self.drift.constant:
            slope = self.drift(t_next, there, tuple(a[which] for a in args))
        # Nudging the other way here cancels the leading error of the one above.
        pull = self._part(slope) - _half_gradient(s, there[self.watched], -nudge)
        return y + 0.5 * h * pull

    def _kick(
        self, noise: Array, shape: tuple[int, ...], h: float, rng: np.random.Generator
    ) -> tuple[Array, Array]:
        """Brownian increments, and what they add to each component."""
        if noise.ndim < 3:
            dw = rng.standard_normal(shape) * math.sqrt(h)
            return dw, noise * dw
        dw = rng.standard_normal((shape[0], noise.shape[2])) * math.sqrt(h)
        return dw, np.einsum("nij,nj->ni", np.broadcast_to(noise, (*shape, dw.shape[1])), dw)

    def _driving_noise(self, noise: Array, dw: Array, kick: Array) -> Array:
        """The one Brownian increment that, times the amplitude, moves the watched component."""
        if noise.ndim < 3:
            return np.where(self._part(noise) < 0.0, -1.0, 1.0) * dw[self.watched]
        size = self._amplitude(noise)
        return np.divide(kick[self.watched], size, out=np.zeros(size.shape), where=size > 0)

    def _amplitude(self, noise: Array) -> Array:
        """Noise amplitude of the watched component."""
        if noise.ndim == 3:
            return np.sqrt(np.sum(noise[:, self._component, :] ** 2, axis=-1))
        return np.abs(self._part(noise))

    def _amplitude_at(
        self, t: float, x: Array, limits: tuple[Array, Array], args: tuple[Any, ...]
    ) -> AmplitudeAt:
        """Function that gives the amplitude at ``t`` if the watched component were elsewhere."""

        def amplitude_at(level: Array, which: NDArray[np.intp]) -> Array:
            low, up = (_subset(a, which) for a in limits)
            states = self._replace(x[which], np.clip(level, low, up))
            return self._amplitude(self.diffusion(t, states, tuple(a[which] for a in args)))

        return amplitude_at

    def _inside(self, x: Array, limits: tuple[Array, ...]) -> Array:
        """Move states that are beyond a barrier back onto it.

        The process stops there, so drift and diffusion need not be defined any further.
        """
        return self._replace(x.copy(), np.clip(x[self.watched], *limits))

    def _part(self, value: Array) -> Array:
        """The watched component of a drift or a diffusion."""
        return value[self.watched] if value.ndim else value

    def _replace(self, x: Array, watched: Array) -> Array:
        """Set the watched component of ``x``, in place where there are others."""
        if self._d is None:
            return watched
        x[self.watched] = watched
        return x


def _half_gradient(s: Callable[[Array], Array], y: Array, nudge: float) -> Array:
    """s ds/dy / 2, from the change of s over a fraction of a typical noise step."""
    here = s(y)
    return 0.5 * (s(y + nudge * here) - here) / nudge


def _follow(s: Callable[[Array], Array], y: Array, dw: Array) -> Array:
    """Solve dy/dw = s(y) with one Runge-Kutta step."""
    k1 = s(y)
    k2 = s(y + 0.5 * dw * k1)
    k3 = s(y + 0.5 * dw * k2)
    k4 = s(y + dw * k3)
    return y + dw * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def _subset(value: Array, which: NDArray[np.intp]) -> Array:
    return value[which] if value.ndim else value


class Coefficient:
    """Drift or diffusion, with its output checked against the states it was given."""

    def __init__(self, value: CoefficientLike, d: int | None, name: str, matrix: bool) -> None:
        self._d, self._name, self._matrix = d, name, matrix and d is not None
        self._function = value if callable(value) else None
        self.constant = self._function is None
        if self._function is not None:
            check_order(self._function, name)
        else:
            fixed = np.asarray(value, dtype=float)
            if self._matrix and fixed.ndim == 2:
                fixed = fixed[None]  # one (d, m) matrix shared by all paths
            elif d is None and fixed.ndim:
                raise ValueError(
                    f"a constant {name} for a one-dimensional process must be a number, not an "
                    f"array of shape {fixed.shape}. If it differs between paths, use path_args. "
                    f"If x0 is one state with several components, give n_paths."
                )
            elif fixed.ndim > 1:
                raise ValueError(f"a constant {name} has too many dimensions: {fixed.shape}")
            if fixed.ndim and fixed.shape[1 if fixed.ndim == 3 else 0] != d:
                raise ValueError(f"a constant {name} must have {d} entries, one per component")
            if not np.isfinite(fixed).all():
                raise ValueError(f"{name} is infinite or nan")
            self._fixed = fixed

    def __call__(self, t: float, x: Array, args: tuple[Any, ...]) -> Array:
        if self._function is None:
            return self._fixed
        # Read-only, so that a function that changes its input fails instead of silently
        # changing the paths.
        out = np.asarray(self._function(t, *map(_read_only, (x, *args))), dtype=float)
        if not np.isfinite(out).all():
            raise FloatingPointError(
                f"{self._name} is infinite or nan near t={t:g}. Either it is not defined "
                f"everywhere inside the barriers and on them, or the state blew up. In that case "
                f"dt is too large, or some paths wander off to where drift or diffusion are "
                f"extreme. A second barrier far out there stops those, and shows how many there "
                f"were."
            )
        if out.ndim == 3 and self._matrix:
            if out.shape[0] in (1, x.shape[0]) and out.shape[1] == self._d:
                return np.broadcast_to(out, (x.shape[0], *out.shape[1:]))
        elif out.shape == x.shape or out.ndim == 0 or out.shape == (self._d,):
            return np.broadcast_to(out, x.shape)
        raise ValueError(f"{self._name} returned shape {out.shape} for states of shape {x.shape}")


def _read_only(a: Any) -> Any:
    view = a.view()
    view.flags.writeable = False
    return view
