import numpy as np
import pytest
from scipy import stats

from first_passage import barrier_shift
from first_passage._bridge import first_hit


def hit_time_cdf(a, b, var):
    """CDF of the hitting time of a bridge that hits, from its density."""
    tau = np.linspace(0, 1, 400_001)[1:-1]
    log_density = -1.5 * np.log(tau) - 0.5 * np.log1p(-tau)
    log_density -= a**2 / (2 * var * tau) + b**2 / (2 * var * (1 - tau))
    cdf = np.cumsum(np.exp(log_density - log_density.max()))
    return lambda q: np.interp(q, tau, cdf / cdf[-1])


@pytest.mark.parametrize("a, b, var", [(0.3, 0.2, 0.1), (0.05, 0.4, 0.2), (1.0, 1.0, 1.0)])
def test_probability_of_a_crossing_between_grid_times(a, b, var):
    n = 400_000
    frac = first_hit(np.full(n, a), np.full(n, b), var, np.random.default_rng(1))
    p = np.exp(-2 * a * b / var)
    assert abs(np.isfinite(frac).mean() - p) < 4.5 * np.sqrt(p * (1 - p) / n)


@pytest.mark.parametrize("a, b, var", [(0.3, 0.2, 0.1), (0.05, 0.4, 0.2), (0.4, 0.01, 0.1)])
@pytest.mark.parametrize("beyond", [False, True])
def test_crossing_time_within_the_step(a, b, var, beyond):
    n = 300_000
    end = np.full(n, -b if beyond else b)
    frac = first_hit(np.full(n, a), end, var, np.random.default_rng(2))
    frac = frac[np.isfinite(frac)]
    assert np.all((frac > 0) & (frac <= 1))
    assert stats.kstest(frac, hit_time_cdf(a, b, var)).pvalue > 1e-4


def test_step_that_ends_exactly_on_the_barrier():
    n = 100_000
    frac = first_hit(np.full(n, 0.3), np.zeros(n), 0.1, np.random.default_rng(3))
    assert np.all((frac > 0) & (frac <= 1))
    assert stats.kstest(frac, hit_time_cdf(0.3, 0.0, 0.1)).pvalue > 1e-4


def test_without_noise_the_crossing_is_interpolated():
    start, end = np.array([1.0, 1.0, 1.0]), np.array([-1.0, -3.0, 0.5])
    frac = first_hit(start, end, 0.0, np.random.default_rng(0))
    np.testing.assert_allclose(frac, [0.5, 0.25, np.inf])


def test_without_the_bridge_only_grid_times_count():
    start, end = np.array([0.1, 0.1]), np.array([1e-9, -1e-9])
    frac = first_hit(start, end, 1.0, np.random.default_rng(0), bridge=False)
    np.testing.assert_array_equal(frac, [np.inf, 1.0])


@pytest.mark.parametrize("scale", [1e-150, 1e-8, 1e8, 1e150])
def test_extreme_scales_stay_finite(scale):
    rng = np.random.default_rng(0)
    a, b = scale * rng.random((2, 1000)) + scale * 1e-12
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        frac = first_hit(a, -b, scale**2, rng)
    assert np.all((frac > 0) & (frac <= 1))


def test_barrier_shift_constant():
    zeta_half = -1.4603545088095868
    assert barrier_shift(2.0, 0.25) == pytest.approx(-zeta_half / np.sqrt(2 * np.pi))
    with pytest.raises(ValueError, match="dt must be positive"):
        barrier_shift(1.0, 0.0)
