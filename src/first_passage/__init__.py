"""First-passage times of stochastic differential equations, without step-size bias."""

from ._bridge import barrier_shift
from ._exact import exact_mean, exact_prob_upper
from ._result import PassageResult, StepCheck
from ._simulate import check_step, from_paths, simulate

__version__ = "0.1.0"

__all__ = [
    "PassageResult",
    "StepCheck",
    "barrier_shift",
    "check_step",
    "exact_mean",
    "exact_prob_upper",
    "from_paths",
    "simulate",
]
