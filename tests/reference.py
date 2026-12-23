"""Closed-form results that the tests compare against."""

import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.special import erfcx


def inverse_gaussian(distance, drift, sigma):
    """First-passage time of Brownian motion with drift to a barrier ahead of it."""
    shape = distance**2 / sigma**2
    return stats.invgauss(mu=(distance / drift) / shape, scale=shape)


def brownian_exit(x0, lower, upper, drift, sigma):
    """Mean exit time from an interval, and the probability of leaving at the top."""
    k = 2 * drift / sigma**2
    p = np.expm1(-k * (x0 - lower)) / np.expm1(-k * (upper - lower))
    return ((upper - lower) * p - (x0 - lower)) / drift, p


def ornstein_uhlenbeck_mean(rest, sigma, start, threshold):
    """Siegert's formula for dX = (rest - X) dt + sigma dW."""
    a, b = (start - rest) / sigma, (threshold - rest) / sigma
    return np.sqrt(np.pi) * quad(lambda z: erfcx(-z), a, b, epsabs=1e-13, epsrel=1e-13)[0]


def z_score(values, expected):
    values = np.asarray(values, dtype=float)
    return (values.mean() - expected) / (values.std(ddof=1) / np.sqrt(values.size))
