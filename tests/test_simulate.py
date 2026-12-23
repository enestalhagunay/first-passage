import numpy as np
import pytest
from reference import brownian_exit, inverse_gaussian, ornstein_uhlenbeck_mean, z_score
from scipy import stats

from first_passage import barrier_shift, exact_mean, simulate


# With constant coefficients and one barrier the method is exact for any step.
@pytest.mark.parametrize("dt", [0.05, 0.5, 2.0])
@pytest.mark.parametrize("drift, sigma, distance", [(1.0, 0.8, 1.0), (0.5, 2.0, 3.0)])
def test_exact_for_brownian_motion_at_any_step(dt, drift, sigma, distance):
    exact = inverse_gaussian(distance, drift, sigma)
    r = simulate(drift, sigma, 0.0, upper=distance, dt=dt, t_max=2000, n_paths=100_000, seed=1)
    assert stats.kstest(r.times, exact.cdf).pvalue > 1e-4


def test_lower_barrier_mirrors_the_upper_one():
    exact = inverse_gaussian(1.5, 1.0, 1.0)
    r = simulate(-1.0, 1.0, 0.5, lower=-1.0, dt=0.5, t_max=500, n_paths=100_000, seed=2)
    assert stats.kstest(r.times, exact.cdf).pvalue > 1e-4
    assert r.prob_lower == 1.0


def test_exact_for_a_barrier_that_moves_linearly():
    # In the frame of the barrier this is a drift of 1.0 - 0.4 towards a fixed one.
    exact = inverse_gaussian(1.0, 0.6, 1.0)
    r = simulate(
        1.0, 1.0, 0.0, upper=lambda t: 1.0 + 0.4 * t, dt=0.5, t_max=2000, n_paths=100_000, seed=3
    )
    assert stats.kstest(r.times, exact.cdf).pvalue > 1e-4


@pytest.mark.parametrize("sigma", [1.0, lambda t, x: np.ones_like(x)])
def test_barrier_that_appears_later(sigma):
    # At time 1, half of the paths are beyond the barrier. The others, at X < 1, need another
    # 1 - X on average, and the mean of max(1 - X, 0) is that of a half-normal, halved.
    r = simulate(
        1.0, sigma, 0.0, upper=lambda t: np.inf if t < 1.0 else 1.0,
        dt=0.25, t_max=200.0, n_paths=100_000, seed=25,
    )  # fmt: skip
    assert r.times.min() == 1.0
    assert abs(z_score(r.times == 1.0, 0.5)) < 4.5
    assert abs(z_score(r.times, 1.0 + 1.0 / np.sqrt(2.0 * np.pi))) < 4.5


@pytest.mark.parametrize("sigma", [1.0, lambda t, x: np.ones_like(x)])
def test_barrier_that_disappears_later(sigma):
    exact = inverse_gaussian(1.0, 1.0, 1.0)
    r = simulate(
        1.0, sigma, 0.0, upper=lambda t: 1.0 if t < 1.0 else np.inf,
        dt=0.25, t_max=3.0, n_paths=100_000, seed=26,
    )  # fmt: skip
    assert abs(z_score(r.crossed, exact.cdf(1.0))) < 4.5
    assert np.nanmax(r.times) <= 1.0


def test_two_barriers():
    mean, p_upper = brownian_exit(0.2, -0.5, 0.5, 0.8, 1.0)
    r = simulate(0.8, 1.0, 0.2, upper=0.5, lower=-0.5, dt=0.02, t_max=50, n_paths=300_000, seed=4)
    assert abs(z_score(r.times, mean)) < 4.5
    assert abs(z_score(r.sides == 1, p_upper)) < 4.5
    assert r.prob_upper + r.prob_lower == 1.0


def test_plain_simulation_is_biased_and_the_correction_is_not():
    # The case reported in HSSM issue 1413: the exact mean is a**2 = 0.25.
    args = dict(upper=0.5, lower=-0.5, dt=0.01, t_max=50, n_paths=200_000, seed=5)
    plain = simulate(0.0, 1.0, 0.0, bridge=False, **args)
    corrected = simulate(0.0, 1.0, 0.0, **args)
    assert plain.mean() / 0.25 - 1 > 0.2
    assert abs(z_score(corrected.times, 0.25)) < 4.5


def test_moving_the_barrier_removes_most_of_the_bias_of_a_plain_simulator():
    shift = barrier_shift(1.0, 0.01)
    r = simulate(
        0.0, 1.0, 0.0, upper=0.5 - shift, lower=-0.5 + shift,
        dt=0.01, t_max=50, n_paths=200_000, seed=6, bridge=False,
    )  # fmt: skip
    assert abs(r.mean() / 0.25 - 1) < 0.02


def test_error_is_second_order_in_the_step_for_a_noisy_neuron():
    exact = ornstein_uhlenbeck_mean(1.2, 0.5, 0.0, 1.0)
    error = {}
    for dt in (0.4, 0.2, 0.1):
        r = simulate(
            lambda t, v: 1.2 - v, 0.5, 0.0, upper=1.0, dt=dt, t_max=200, n_paths=400_000, seed=7
        )
        error[dt] = r.mean() / exact - 1
    assert 3.0 < error[0.4] / error[0.2] < 5.5
    assert abs(error[0.1]) < 0.006


@pytest.mark.parametrize(
    "noise, upper, lower",
    [
        (lambda t, x: 0.5 + 0.4 * x**2, 1.0, -1.0),
        (lambda t, x: 0.6 * np.exp(0.5 * x), 1.5, -1.0),
        (lambda t, x: 1.0 + 0.6 * x**2, 1.2, -1.0),
    ],
)
def test_coarse_step_with_noise_that_grows_towards_the_barrier(noise, upper, lower):
    # Without the careful step near the barrier, the last one is 3.3% too short.
    args = (lambda t, x: -x, noise, 0.0)
    exact = exact_mean(*args, upper=upper, lower=lower)
    r = simulate(*args, upper=upper, lower=lower, dt=0.1, t_max=1000, n_paths=200_000, seed=14)
    assert abs(r.mean() / exact - 1) < 0.015


def test_noise_that_varies_in_time():
    # Without drift, X at time t is Brownian motion at time v(t) = int sigma**2.
    r = simulate(
        0.0, lambda t, x: np.sqrt(1 + 0.9 * np.sin(3 * t)), 0.0,
        upper=1.0, dt=0.05, t_max=10.0, n_paths=200_000, seed=15,
    )  # fmt: skip
    t = np.array([0.5, 1.0, 2.0, 4.0, 10.0])
    v = t + 0.3 * (1 - np.cos(3 * t))
    np.testing.assert_allclose(r.survival(t), 1 - 2 * stats.norm.sf(1 / np.sqrt(v)), atol=0.006)


def test_noise_that_vanishes_at_both_barriers():
    # Time to fixation or loss of an allele in the Wright-Fisher diffusion. The square
    # root would produce nan if it were ever evaluated outside (0, 1).
    p = 0.3
    exact = -2 * (p * np.log(p) + (1 - p) * np.log(1 - p))
    r = simulate(
        0.0, lambda t, x: np.sqrt(x * (1 - x)), p,
        upper=1.0, lower=0.0, dt=0.05, t_max=100.0, n_paths=100_000, seed=16,
    )  # fmt: skip
    # This is the hardest case, and about 1.5% is a true error of the method at this step.
    assert abs(r.mean() / exact - 1) < 0.025
    assert abs(z_score(r.sides == 1, p)) < 4.5


def test_functions_are_never_called_beyond_a_barrier():
    def upper(t):
        return 1.0 - 0.1 * t

    def check(t, x):
        watched = x if x.ndim == 1 else x[:, 1]
        assert watched.max() <= upper(t) + 1e-12
        assert watched.min() >= -0.5
        return watched

    args = dict(upper=upper, lower=-0.5, dt=0.01, t_max=5.0, n_paths=5000, seed=17)
    simulate(lambda t, x: 0 * check(t, x), lambda t, x: 1 + 0 * check(t, x), 0.0, **args)
    simulate(
        lambda t, x: 0 * x * check(t, x)[:, None],
        lambda t, x: 1 + 0 * x * check(t, x)[:, None],
        [9.0, 0.0], component=1, **args,
    )  # fmt: skip


def test_geometric_brownian_motion():
    # The logarithm of geometric Brownian motion is Brownian motion with drift.
    exact = inverse_gaussian(np.log(1.5), 0.4 - 0.3**2 / 2, 0.3)
    r = simulate(
        lambda t, x: 0.4 * x, lambda t, x: 0.3 * x, 1.0,
        upper=1.5, dt=0.05, t_max=300, n_paths=200_000, seed=8,
    )  # fmt: skip
    assert abs(r.mean() / exact.mean() - 1) < 0.01


def test_noise_that_varies_far_from_the_barrier():
    # Most of the way, only Platen's terms see that the noise changes. Without them, some
    # paths jump below zero at this step and never come back.
    exact = np.log(20.0) / (1.0 - 0.8**2 / 2)
    r = simulate(
        lambda t, x: x, lambda t, x: 0.8 * x, 1.0,
        upper=20.0, dt=0.2, t_max=60.0, n_paths=100_000, seed=24,
    )  # fmt: skip
    assert abs(r.restricted_mean() / exact - 1) < 0.01


def test_barrier_on_one_component_of_a_larger_state():
    exact = inverse_gaussian(1.0, 1.0, 0.8)
    r = simulate(
        np.array([5.0, 1.0]), np.array([3.0, 0.8]), [0.0, 0.0], component=1,
        upper=1.0, dt=0.5, t_max=500, n_paths=100_000, seed=9,
    )  # fmt: skip
    assert stats.kstest(r.times, exact.cdf).pvalue > 1e-4


@pytest.mark.parametrize("as_callable", [False, True])
def test_noise_sources_shared_between_components(as_callable):
    # Component 0 feels both sources: its variance is 0.6**2 + 0.8**2 = 1.
    matrix = np.array([[0.6, 0.8, 0.0], [0.0, 2.0, 1.0]])
    noise = (lambda t, x: np.tile(matrix, (len(x), 1, 1))) if as_callable else matrix
    r = simulate(
        lambda t, x: np.ones_like(x), noise, [0.0, 0.0],
        upper=1.0, dt=0.5, t_max=500, n_paths=100_000, seed=10,
    )  # fmt: skip
    assert stats.kstest(r.times, inverse_gaussian(1.0, 1.0, 1.0).cdf).pvalue > 1e-4


def test_components_receive_correlated_noise():
    seen = []

    def drift(t, x):
        seen.append(x.copy())
        return np.zeros_like(x)

    simulate(
        drift, np.array([[1.0, 0.0], [0.6, 0.8]]), [0.0, 0.0],
        upper=1e9, dt=1.0, t_max=2.0, n_paths=200_000, seed=11,
    )  # fmt: skip
    np.testing.assert_allclose(np.cov(seen[1].T), [[1.0, 0.6], [0.6, 1.0]], atol=0.02)


def volatility(t, z):
    # The first component's noise depends on the second, and they share a noise source.
    v = np.exp(0.5 * z[:, 1])
    rows = [np.stack([0.8 * v, -0.6 * v], axis=1), np.tile([0.0, 0.8], (len(z), 1))]
    return np.stack(rows, axis=1)


def predation(t, z):
    return 0.35 * np.sqrt(np.maximum(z[:, :1], 0) * np.maximum(z[:, 1:], 0)) * np.ones(2)


@pytest.mark.parametrize(
    "drift, diffusion, x0, upper, expected, sem",
    [
        (lambda x, y: (0.05 + 0 * x, 1.5 * (np.log(0.09) - y)), volatility,
         [0.0, np.log(0.09)], 0.3, 4.5845, 0.0033),
        (lambda x, y: (0.8 - 0.5 * x * y, 0.5 * x * y - 0.6 * y), predation,
         [1.0, 1.0], 2.0, 5.7818, 0.0083),
    ],
)  # fmt: skip
def test_two_components_with_noise_that_depends_on_the_state(
    drift, diffusion, x0, upper, expected, sem
):
    # The expected means of min(time, 30) come from benchmarks/two_components.c, which takes
    # plain steps of 4e-4. At the step used here, plain steps are off by 11% and 13%.
    r = simulate(
        lambda t, z: np.stack(drift(z[:, 0], z[:, 1]), axis=1), diffusion, x0,
        upper=upper, dt=0.05, t_max=30.0, n_paths=40_000, seed=20,
    )  # fmt: skip
    assert abs(r.restricted_mean() - expected) < 4.5 * np.hypot(r.restricted_sem(), sem)


def test_path_args_stay_aligned_as_paths_finish():
    speed = np.random.default_rng(0).uniform(0.5, 5.0, 1000)
    r = simulate(
        lambda t, x, v: v, 0.0, 0.0,
        upper=1.0, dt=0.07, t_max=5.0, n_paths=1000, path_args=(speed,),
    )  # fmt: skip
    np.testing.assert_allclose(r.times, 1.0 / speed, rtol=1e-12)


def test_barrier_for_some_paths_only():
    r = simulate(
        1.0, lambda t, x: np.ones_like(x), np.zeros(4000), upper=np.tile([1.0, np.inf], 2000),
        dt=0.1, t_max=200.0, seed=27,
    )  # fmt: skip
    assert r.crossed[::2].all()
    assert not r.crossed[1::2].any()
    assert abs(z_score(r.times[::2], 1.0)) < 4.5


def test_barriers_and_starts_that_differ_between_paths():
    rng = np.random.default_rng(0)
    top, start = rng.uniform(1.0, 2.0, 500), rng.uniform(-1.0, 0.5, 500)
    r = simulate(1.0, 0.0, start, upper=top, dt=0.03, t_max=5.0)
    np.testing.assert_allclose(r.times, top - start, rtol=1e-12)


def test_time_dependent_drift_and_start_time():
    # dx = t dt from t0 = 1 reaches 1.5 when (t**2 - 1) / 2 = 1.5, that is at t = 2.
    r = simulate(lambda t, x: t, 0.0, 0.0, upper=1.5, t0=1.0, dt=1e-4, t_max=3.0, n_paths=1)
    assert r.times[0] == pytest.approx(2.0, abs=1e-3)
    assert r.mean() == pytest.approx(1.0, abs=1e-3)


def test_last_step_is_shortened_to_end_at_t_max():
    r = simulate(1.0, 0.0, 0.0, upper=[0.95, 1.05], dt=0.3, t_max=1.0, n_paths=2)
    np.testing.assert_allclose(r.times, [0.95, np.nan])
    np.testing.assert_array_equal(r.sides, [1, 0])


def test_censored_fraction_matches_theory():
    exact = inverse_gaussian(1.0, 0.5, 1.0)
    r = simulate(0.5, 1.0, 0.0, upper=1.0, dt=0.25, t_max=2.0, n_paths=200_000, seed=12)
    assert abs(z_score(r.sides == 0, exact.sf(2.0))) < 4.5
    assert abs(z_score(r.times > 1.1, exact.sf(1.1) - exact.sf(2.0))) < 4.5


def test_nothing_is_evaluated_when_every_path_starts_on_a_barrier():
    r = simulate(lambda t, x: 1 / 0, 1.0, [1.0, 3.0], upper=1.0, dt=0.1, t_max=1.0)
    np.testing.assert_array_equal(r.times, 0.0)


def test_paths_that_start_on_or_beyond_a_barrier():
    r = simulate(0.0, 1.0, [1.0, 2.0, -1.0, 0.0], upper=1.0, lower=-1.0, dt=0.01, t_max=1e-9)
    np.testing.assert_array_equal(r.sides, [1, 1, -1, 0])
    np.testing.assert_array_equal(r.times[:3], 0.0)


@pytest.mark.parametrize("make", [int, np.int64, np.random.default_rng, np.random.SeedSequence])
def test_same_seed_same_result(make):
    args = dict(upper=1.0, dt=0.1, t_max=5.0, n_paths=1000)
    a, b, c = (simulate(0.5, 1.0, 0.0, seed=make(s), **args).times for s in (1, 1, 2))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c, equal_nan=True)


def test_starting_points_may_come_from_the_same_seed():
    # If the noise reused the numbers that x0 was made from, the mean would be 9% too small.
    x0 = np.random.default_rng(5).normal(0, 0.2, 200_000)
    r = simulate(0.0, 1.0, x0, upper=1.0, lower=-1.0, dt=0.05, t_max=100.0, seed=5)
    assert abs(z_score(r.times, np.mean(1 - x0**2))) < 4.5


def test_agrees_with_quadrature_in_a_double_well():
    def drift(t, x):
        return x - x**3

    exact = exact_mean(drift, 0.9, -1.0, upper=1.0)
    r = simulate(drift, 0.9, -1.0, upper=1.0, dt=0.05, t_max=1000, n_paths=40_000, seed=13)
    assert abs(r.mean() / exact - 1) < 0.02


def test_functions_cannot_change_the_paths():
    def drift(t, x):
        x -= 1.0
        return x

    with pytest.raises(ValueError, match="read-only"):
        simulate(drift, 1.0, 0.0, upper=1.0, dt=0.1, t_max=1.0, n_paths=10, seed=0)


def test_inputs_are_not_modified():
    start = np.zeros(10)
    simulate(1.0, 1.0, start, upper=1.0, dt=0.1, t_max=1.0, seed=0)
    np.testing.assert_array_equal(start, 0.0)


def test_warns_when_one_step_can_span_the_gap():
    with pytest.warns(UserWarning, match="quarter of the gap") as record:
        simulate(0.0, 1.0, 0.0, upper=0.5, lower=-0.5, dt=0.2, t_max=5.0, n_paths=10, seed=0)
    assert record[0].filename == __file__


def test_warns_when_paths_leap_over_the_barrier_from_far_away():
    # Nothing holds the paths back, and far below the barrier the noise is enormous. The mean
    # comes out about 4% too short.
    with pytest.warns(UserWarning, match="noise is much larger") as record:
        simulate(
            0.0, lambda t, x: 0.6 + 0.18 * x**2, 0.0,
            upper=1.0, dt=0.1, t_max=50.0, n_paths=20_000, seed=0,
        )  # fmt: skip
    assert record[0].filename == __file__


def test_constant_noise_may_be_given_as_a_function():
    # This takes another route through the code, but the paths must be the same.
    def times(diffusion):
        return simulate(
            lambda t, x: 0.5 - x, diffusion, 0.0,
            upper=lambda t: 1.0 - 0.1 * t, lower=-1.0, dt=0.1, t_max=5.0, n_paths=20_000, seed=19,
        ).times  # fmt: skip

    np.testing.assert_allclose(times(0.7), times(lambda t, x: np.full_like(x, 0.7)), rtol=1e-9)


def test_reports_a_state_that_blows_up():
    with pytest.raises(FloatingPointError, match="dt is too"), np.errstate(all="ignore"):
        simulate(lambda t, x: -(x**3), 1.0, 5.0, upper=1e300, dt=1.0, t_max=99, n_paths=5, seed=0)


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(upper=None), "at least one barrier"),
        (dict(upper=1.0, lower=2.0), "upper must be above lower"),
        (dict(upper=float("nan")), "upper is nan"),
        (dict(upper=[1.0, 2.0]), "one entry per path"),
        (dict(upper=lambda t: [1.0, 2.0]), "must return one number"),
        (dict(dt=0.0), "dt must be"),
        (dict(t_max=0.0), "t_max must be"),
        (dict(n_paths=0), "positive integer"),
        (dict(n_paths=2.5), "positive integer"),
        (dict(n_paths=None), "give n_paths"),
        (dict(x0=np.zeros((4, 2))), "one starting state"),
        (dict(x0=float("inf")), "x0 contains"),
        (dict(component=1), "only to multi-dimensional"),
        (dict(x0=[0.0, 0.0], component=2), "out of range"),
        (dict(path_args=(np.zeros(3),)), "path_args needs 4 entries"),
        (dict(drift=lambda t, x: np.zeros(3)), "drift returned shape"),
        (dict(upper=lambda t: 1.0 if t < 0.5 else -np.inf), "must return one number"),
        (dict(drift=[1.0, 2.0]), "use path_args"),
        (dict(drift=np.ones((2, 2)), x0=[0.0, 0.0]), "too many dimensions"),
        (dict(drift=lambda x, t: 1.0 - x), "Swap its two parameters"),
        (dict(diffusion=lambda t, x: np.ones((2, 2))), "diffusion returned shape"),
        (dict(drift=[1.0, 2.0, 3.0], x0=[0.0, 0.0]), "must have 2 entries"),
        (dict(diffusion=float("nan")), "diffusion is infinite or nan"),
    ],
)
def test_wrong_input_is_explained(change, message):
    args = dict(drift=0.0, diffusion=1.0, x0=0.0, upper=1.0, dt=0.1, t_max=1.0, n_paths=4)
    args.update(change)
    with pytest.raises(ValueError, match=message):
        simulate(args.pop("drift"), args.pop("diffusion"), args.pop("x0"), **args)


def test_sign_of_the_noise_has_no_meaning():
    # The second component is driven by the first, so the two must move together. The
    # noise depends on the state to reach the careful step that is used near barriers.
    def run(sign):
        return simulate(
            lambda t, z: np.stack([3.0 * z[:, 1], -4.0 * z[:, 0]], axis=1),
            lambda t, z: sign * np.stack([1.0 + 0.3 * z[:, 0], 0.0 * z[:, 1]], axis=1),
            [0.0, 0.0], upper=1.0, dt=0.1, t_max=50.0, n_paths=100_000, seed=18,
        )  # fmt: skip

    a, b = run(1.0), run(-1.0)
    assert abs(a.mean() - b.mean()) < 4.5 * np.hypot(a.sem(), b.sem())
