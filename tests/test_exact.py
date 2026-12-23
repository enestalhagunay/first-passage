import numpy as np
import pytest
from reference import brownian_exit, ornstein_uhlenbeck_mean
from scipy.integrate import quad

from first_passage import exact_mean, exact_prob_upper


def test_brownian_motion_between_two_barriers():
    x0 = np.linspace(-1, 2, 13)
    np.testing.assert_allclose(
        exact_mean(0.0, 0.5, x0, upper=2.0, lower=-1.0), (2 - x0) * (x0 + 1) / 0.25, atol=1e-6
    )
    mean, p = brownian_exit(x0, -1.0, 2.0, -0.7, 1.3)
    np.testing.assert_allclose(exact_mean(-0.7, 1.3, x0, upper=2.0, lower=-1.0), mean, atol=1e-6)
    np.testing.assert_allclose(exact_prob_upper(-0.7, 1.3, x0, upper=2.0, lower=-1.0), p, atol=1e-7)


@pytest.mark.parametrize("rest, sigma", [(0.8, 0.5), (1.2, 0.3), (0.0, 0.4), (0.0, 0.25)])
def test_noisy_neuron_agrees_with_siegert(rest, sigma):
    found = exact_mean(lambda t, v: rest - v, sigma, 0.0, upper=1.0)
    assert found == pytest.approx(ornstein_uhlenbeck_mean(rest, sigma, 0.0, 1.0), rel=1e-6)


def test_single_barrier_on_either_side():
    x0 = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(exact_mean(2.0, 1.0, x0, upper=1.0), (1 - x0) / 2, atol=1e-7)
    np.testing.assert_allclose(exact_mean(-2.0, 1.0, x0, lower=0.0), x0 / 2, atol=1e-7)


@pytest.mark.parametrize("drift", [0.0, -0.1])
def test_infinite_mean(drift):
    assert exact_mean(drift, 1.0, 0.0, upper=1.0) == np.inf


def test_noise_that_vanishes_at_both_barriers():
    x0 = np.array([0.01, 0.3, 0.5, 0.9])
    fixation = -2 * (x0 * np.log(x0) + (1 - x0) * np.log(1 - x0))
    found = exact_mean(0.0, lambda t, x: np.sqrt(x * (1 - x)), x0, upper=1.0, lower=0.0)
    np.testing.assert_allclose(found, fixation, rtol=1e-6)


@pytest.mark.parametrize("sigma", [0.3, -0.3])  # the sign of the noise has no meaning
def test_geometric_brownian_motion_with_a_barrier_next_to_zero(sigma):
    found = exact_mean(lambda t, x: 0.4 * x, lambda t, x: sigma * x, 1.0, upper=1.5, lower=1e-6)
    assert found == pytest.approx(np.log(1.5) / (0.4 - sigma**2 / 2), rel=1e-6)


def test_deep_well_does_not_overflow():
    # Kramers' formula for V = x**4/4 - x**2/2 is accurate when the barrier of 1/4 is
    # many times the noise strength D. Its leading correction is of order D.
    d = 0.25 / 150
    found = exact_mean(lambda t, x: x - x**3, np.sqrt(2 * d), -1.0, upper=1.0)
    kramers = np.sqrt(2) * np.pi * np.exp(0.25 / d)
    assert found == pytest.approx(kramers, rel=0.02)


def test_state_dependent_noise_against_direct_integration():
    def drift(x):
        return np.sin(3 * x)

    def noise(x):
        return 1 + 0.5 * np.cos(x)

    def phi(x):
        return quad(lambda z: 2 * drift(z) / noise(z) ** 2, -1, x)[0]

    # P(upper) = int_{-1}^{0.3} s / int_{-1}^{1} s with s = exp(-phi)
    part, _ = quad(lambda x: np.exp(-phi(x)), -1, 0.3)
    rest, _ = quad(lambda x: np.exp(-phi(x)), 0.3, 1)
    found = exact_prob_upper(
        lambda t, x: drift(x), lambda t, x: noise(x), 0.3, upper=1.0, lower=-1.0
    )
    assert found == pytest.approx(part / (part + rest), rel=1e-7)


@pytest.mark.parametrize(
    "drift, noise, x0, barriers, message",
    [
        (0.0, 1.0, 0.0, {}, "at least one barrier"),
        (0.0, 1.0, 3.0, dict(upper=1.0, lower=-1.0), "between the barriers"),
        (0.0, 1.0, 3.0, dict(upper=1.0), "inner side"),
        (0.0, 1.0, 0.0, dict(upper=-1.0, lower=1.0), "upper must be above lower"),
        (0.0, 0.0, 0.0, dict(upper=1.0, lower=-1.0), "diffusion vanishes"),
        (0.0, lambda t, x: x, 0.5, dict(upper=1.0, lower=-1.0), "diffusion vanishes"),
        (0.4, lambda t, x: 0.3 * x, 1.0, dict(upper=1.5), "diffusion vanishes"),
        (0.4, lambda t, x: 0.3 * x, 1.0, dict(upper=2.0), "diffusion vanishes"),
        (0.4, lambda t, x: 0.3 * x, -1.0, dict(lower=-1.5), "diffusion vanishes"),
        (lambda t, x: x * np.nan, 1.0, 0.0, dict(upper=1.0, lower=-1.0), "must be finite"),
        (lambda x, t: -x, 1.0, 0.0, dict(upper=1.0), "Swap its two parameters"),
        (0.0, 1.0, np.nan, dict(upper=1.0), "x0 must be a finite number"),
        (0.0, 1.0, 0.0, dict(upper=np.nan), "inner side of the barrier"),
        (0.0, 1.0, 0.0, dict(upper=np.inf), "at least one barrier"),
    ],
)
def test_wrong_input_is_explained(drift, noise, x0, barriers, message):
    with pytest.raises(ValueError, match=message):
        exact_mean(drift, noise, x0, **barriers)


@pytest.mark.parametrize("unit", [1e-9, 1e-3, 1e9])
def test_units_do_not_matter(unit):
    # For example volts instead of nanovolts.
    found = exact_mean(lambda t, v: 1.2 * unit - v, 0.5 * unit, 0.0, upper=unit)
    assert found == pytest.approx(ornstein_uhlenbeck_mean(1.2, 0.5, 0.0, 1.0), rel=1e-6)


@pytest.mark.parametrize("sigma", [1.0, 0.1, 0.01, 0.001])
@pytest.mark.parametrize("start", [0.999, 0.0, -1000.0])
def test_weak_noise_and_distant_starts(sigma, start):
    # The scale and speed densities then change by many orders of magnitude inside a cell.
    found = exact_mean(lambda t, v: 1.5 - v, sigma, start, upper=1.0)
    assert found == pytest.approx(ornstein_uhlenbeck_mean(1.5, sigma, start, 1.0), rel=1e-6)


@pytest.mark.parametrize("sigma", [1.0, 0.1, 0.01, 0.001])
def test_weak_noise_between_two_barriers(sigma):
    x0 = np.array([-0.9999, 0.3, 0.9])
    mean, p = brownian_exit(x0, -1.0, 1.0, 0.7, sigma)
    np.testing.assert_allclose(exact_mean(0.7, sigma, x0, upper=1.0, lower=-1.0), mean, rtol=1e-8)
    np.testing.assert_allclose(
        exact_prob_upper(0.7, sigma, x0, upper=1.0, lower=-1.0), p, rtol=1e-8
    )


def test_warns_if_the_result_does_not_settle():
    # Geometric Brownian motion never reaches zero, so the true mean is infinite.
    with pytest.warns(UserWarning, match="still changed") as record:
        exact_mean(0.0, lambda t, x: x, 0.5, upper=1.0, lower=0.0)
    assert record[0].filename == __file__


def test_infinite_barrier_is_no_barrier():
    assert exact_mean(1.0, 1.0, 0.0, upper=2.0, lower=-np.inf) == pytest.approx(2.0)
    assert exact_mean(-1.0, 1.0, 2.0, upper=np.inf, lower=0.0) == pytest.approx(2.0)


def test_start_on_the_barrier():
    assert exact_mean(1.0, 1.0, 2.0, upper=2.0) == 0.0
    np.testing.assert_allclose(exact_mean(1.0, 1.0, [2.0, 1.0], upper=2.0), [0.0, 1.0], rtol=1e-6)
