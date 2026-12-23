from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array: TypeAlias = NDArray[np.float64]
CoefficientLike: TypeAlias = Callable[..., ArrayLike] | ArrayLike
BarrierLike: TypeAlias = Callable[[float], ArrayLike] | ArrayLike | None
SeedLike: TypeAlias = Any  # an integer, or whatever numpy.random.default_rng accepts


def check_order(function: Callable[..., Any], name: str) -> None:
    """Raise if ``function`` looks like f(x, t), the order that some other packages use.

    Such a function often runs without an error when it is called as f(t, x), and then
    the result is wrong.
    """
    try:
        names = list(inspect.signature(function).parameters)[:2]
    except (TypeError, ValueError):  # some compiled functions do not tell
        return
    if len(names) == 2 and names[1] in ("t", "time") and names[0] not in ("t", "time"):
        raise ValueError(
            f"{name} is called as f(t, x), but yours takes ({names[0]}, {names[1]}). "
            f"Swap its two parameters."
        )
