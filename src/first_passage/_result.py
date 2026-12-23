"""Containers for simulated first-passage times."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._types import Array

__all__ = ["PassageResult", "StepCheck"]


@dataclass(frozen=True, repr=False)
class PassageResult:
    """First-passage times of a set of paths.

    Attributes
    ----------
    times : array, shape (n_paths,)
        Time at which each path first reached a barrier. ``nan`` if it had not done
        so by ``t_max``.
    sides : array of int8, shape (n_paths,)
        ``1`` for the upper barrier, ``-1`` for the lower one, ``0`` for neither.
    t0, t_max : float
        Start and end of the simulated period.
    """

    times: Array
    sides: NDArray[np.int8]
    t0: float
    t_max: float

    @property
    def n_paths(self) -> int:
        return self.times.size

    @property
    def crossed(self) -> NDArray[np.bool_]:
        """True for each path that reached a barrier by ``t_max``."""
        return self.sides != 0

    @property
    def n_censored(self) -> int:
        """Number of paths that had not reached a barrier by ``t_max``."""
        return int(np.count_nonzero(self.sides == 0))

    @property
    def prob_upper(self) -> float:
        """Fraction of all paths that reached the upper barrier first."""
        return float(np.mean(self.sides == 1))

    @property
    def prob_lower(self) -> float:
        """Fraction of all paths that reached the lower barrier first."""
        return float(np.mean(self.sides == -1))

    def _duration(self) -> Array:
        return self.times - self.t0

    def mean(self) -> float:
        """Mean time to reach a barrier, measured from ``t0``.

        Raises ``ValueError`` if some paths never crossed, because averaging only
        the paths that did would give an answer that is too small.
        """
        self._require_complete("mean")
        return float(np.mean(self._duration()))

    def sem(self) -> float:
        """Standard error of :meth:`mean`."""
        self._require_complete("sem")
        return float(np.std(self._duration(), ddof=1) / np.sqrt(self.n_paths))

    def restricted_mean(self) -> float:
        """Mean of ``min(time, t_max)``, measured from ``t0``.

        Always defined, whether or not every path crossed, and equal to
        :meth:`mean` when all of them did.
        """
        return float(np.mean(self._restricted()))

    def restricted_sem(self) -> float:
        """Standard error of :meth:`restricted_mean`."""
        return float(np.std(self._restricted(), ddof=1) / np.sqrt(self.n_paths))

    def _restricted(self) -> Array:
        return np.where(self.crossed, self._duration(), self.t_max - self.t0)

    def survival(self, t: ArrayLike) -> float | Array:
        """Fraction of paths that had not reached a barrier by time ``t``."""
        t = np.asarray(t, dtype=float)
        if np.any(t > self.t_max):
            raise ValueError(f"nothing was simulated after t_max={self.t_max:g}")
        ordered = np.sort(self.times[self.crossed])
        out = 1.0 - np.searchsorted(ordered, t, side="right") / self.n_paths
        return float(out) if out.ndim == 0 else out

    def quantile(self, q: ArrayLike) -> float | Array:
        """Time by which a fraction ``q`` of all paths had reached a barrier.

        ``inf`` if fewer than that had done so by ``t_max``.
        """
        q = np.asarray(q, dtype=float)
        if np.any((q < 0) | (q > 1)):
            raise ValueError("q must be between 0 and 1")
        ordered = np.sort(np.where(self.crossed, self.times, np.inf))
        # np.quantile returns nan when a neighbour is infinite, so index directly.
        rank = np.ceil(q * self.n_paths - 1e-9).astype(int) - 1
        out = ordered[np.maximum(rank, 0)]
        return float(out) if out.ndim == 0 else out

    def _require_complete(self, name: str) -> None:
        if self.n_censored:
            raise ValueError(
                f"{self.n_censored} of {self.n_paths} paths had not reached a barrier by "
                f"t_max={self.t_max:g}, so {name}() is undefined. Increase t_max, or use "
                f"restricted_mean(), survival() or quantile(), which allow for this."
            )

    def __repr__(self) -> str:
        parts = [f"n_paths={self.n_paths}"]
        parts += [f"upper={self.prob_upper:.1%}", f"lower={self.prob_lower:.1%}"]
        parts += [f"not_crossed={self.n_censored}", f"t_max={self.t_max:g}"]
        return f"PassageResult({', '.join(parts)})"


@dataclass(frozen=True, repr=False)
class StepCheck:
    """Outcome of :func:`first_passage.check_step`.

    All times are restricted means, that is, means of ``min(time, t_max)``.

    Attributes
    ----------
    dt : float
        The step that was checked.
    coarse, fine : float
        Mean time with steps ``dt`` and ``dt / 2``.
    coarse_sem, fine_sem : float
        Their standard errors.
    """

    dt: float
    coarse: float
    coarse_sem: float
    fine: float
    fine_sem: float

    @property
    def change(self) -> float:
        """How much the mean moved when the step was halved."""
        return self.coarse - self.fine

    @property
    def change_sem(self) -> float:
        """Standard error of :attr:`change`."""
        return float(np.hypot(self.coarse_sem, self.fine_sem))

    @property
    def detected(self) -> bool:
        """True if halving the step changed the mean by more than 3 standard errors."""
        return abs(self.change) > 3.0 * self.change_sem

    def __repr__(self) -> str:
        if not self.fine:
            verdict = "Every path started on a barrier, so there is nothing to check."
        elif self.detected:
            verdict = (
                f"The step matters: halving it changed the mean by "
                f"{-self.change / self.fine:+.1%}. Use a smaller dt and check again."
            )
        else:
            # A true change of 5 standard errors passes the threshold of 3 with a
            # probability of 98%.
            verdict = (
                f"No effect of the step seen. With this many paths, a change of "
                f"{5.0 * self.change_sem / self.fine:.1%} would almost certainly have shown up."
            )
        return (
            f"StepCheck(\n"
            f"  dt={self.dt:g}: mean {self.coarse:.6g} +/- {self.coarse_sem:.2g}\n"
            f"  dt={self.dt / 2:g}: mean {self.fine:.6g} +/- {self.fine_sem:.2g}\n"
            f"  {verdict}\n)"
        )
