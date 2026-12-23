import numpy as np
import pytest
from reference import brownian_exit, inverse_gaussian, z_score
from scipy import stats

from first_passage import from_paths


def brownian_paths(t, n, drift, sigma, seed):
    dt = np.diff(t)[:, None]
    steps = drift * dt + sigma * np.sqrt(dt) * np.random.default_rng(seed).normal(
        size=(t.size - 1, n)
    )
    return np.vstack([np.zeros(n), np.cumsum(steps, axis=0)])


def test_exact_on_a_coarse_uneven_grid():
    t = np.concatenate([[0.0], np.cumsum(np.tile([0.1, 0.5, 1.0], 60))])
    x = brownian_paths(t, 60_000, 1.0, 0.8, seed=1)
    r = from_paths(t, x, sigma=0.8, upper=1.0, seed=2)
    assert r.n_censored == 0
    assert stats.kstest(r.times, inverse_gaussian(1.0, 1.0, 0.8).cdf).pvalue > 1e-4


def test_two_barriers():
    t = np.linspace(0, 20, 1001)
    x = brownian_paths(t, 60_000, 0.5, 1.0, seed=3)
    r = from_paths(t, x, sigma=1.0, upper=1.0, lower=-0.5, seed=4)
    mean, p_upper = brownian_exit(0.0, -0.5, 1.0, 0.5, 1.0)
    assert r.n_censored == 0
    assert abs(z_score(r.times, mean)) < 4.5
    assert abs(z_score(r.sides == 1, p_upper)) < 4.5


def test_equivalent_ways_to_pass_the_same_data():
    t = np.linspace(0, 5, 101)
    x = brownian_paths(t, 500, 0.5, 1.0, seed=5)
    expected = from_paths(t, x, sigma=1.0, upper=1.0, seed=6).times
    same = [
        from_paths(t, x.T, sigma=1.0, upper=1.0, seed=6, axis=1),
        from_paths(t, x, sigma=np.ones_like(x), upper=1.0, seed=6),
        from_paths(t, x.T, sigma=np.ones_like(x.T), upper=1.0, seed=6, axis=1),
        from_paths(t, x, sigma=lambda t, x: np.ones_like(x), upper=1.0, seed=6),
        from_paths(t, x, sigma=1.0, upper=lambda t: 1.0, seed=6),
        from_paths(t, x, sigma=1.0, upper=np.ones(500), seed=6),
    ]
    for r in same:
        np.testing.assert_allclose(r.times, expected, rtol=1e-12)


def test_amplitude_given_as_a_function():
    # Exact paths of dX = X dW. The chance of reaching 2 by time 2 follows from the
    # reflection principle for log(X). Looking only at grid times gives 0.044 too little.
    rng = np.random.default_rng(7)
    t = np.linspace(0, 40, 2001)
    dw = np.sqrt(np.diff(t))[:, None] * rng.standard_normal((2000, 20_000))
    x = np.exp(np.vstack([np.zeros(20_000), np.cumsum(dw - 0.01, axis=0)]))
    p = stats.norm.sf(np.log(2), -1.0, np.sqrt(2)) + np.exp(-np.log(2)) * stats.norm.cdf(
        -np.log(2), -1.0, np.sqrt(2)
    )
    r = from_paths(t, x, sigma=lambda t, x: x, upper=2.0, seed=8)
    assert abs((1 - r.survival(2.0)) - p) < 0.012


def test_amplitude_need_not_exist_beyond_the_barrier():
    x = np.array([0.5, 0.2, -0.1])
    r = from_paths([0.0, 1.0, 2.0], x, sigma=lambda t, x: np.sqrt(x), lower=0.0, seed=0)
    assert r.n_censored == 0


def test_single_path_without_noise():
    r = from_paths([0.0, 1.0, 3.0], [0.0, 0.5, 1.5], sigma=0.0, upper=1.0)
    np.testing.assert_allclose(r.times, [2.0])


def test_plain_grid_crossings():
    r = from_paths([0.0, 1.0, 3.0], [0.0, 0.999, 1.5], sigma=5.0, upper=1.0, bridge=False)
    np.testing.assert_array_equal(r.times, [3.0])


@pytest.mark.parametrize(
    "t, x, options, message",
    [
        ([0.0, 1.0, 1.0], np.zeros(3), {}, "increasing times"),
        ([0.0, 1.0], np.zeros(3), {}, "Use axis="),
        ([0.0, 1.0], np.zeros((2, 2, 2)), {}, "x must have shape"),
        ([0.0, 1.0], np.zeros(2), dict(axis=1), "axis=1 is out of range"),
        ([0.0, 1.0], [0.0, np.nan], {}, "infinite or nan"),
        ([0.0, 1.0], np.zeros(2), dict(sigma=lambda x, t: x), "Swap its two parameters"),
        ([0.0, 1.0], np.zeros(2), dict(sigma=np.ones(3)), "shape of x"),
        ([0.0, 1.0], np.zeros(2), dict(sigma=np.nan), "sigma contains"),
        ([0.0, 1.0], np.zeros(2), dict(sigma=lambda t, x: x * np.nan), "sigma is infinite"),
        ([0.0, 1.0], np.zeros(2), dict(upper=None), "at least one barrier"),
    ],
)
def test_wrong_input_is_explained(t, x, options, message):
    with pytest.raises(ValueError, match=message):
        from_paths(t, x, **{"sigma": 1.0, "upper": 1.0, **options})
