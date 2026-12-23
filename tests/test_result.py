import numpy as np
import pytest

from first_passage import PassageResult, check_step


@pytest.fixture
def partly_censored():
    times = np.array([1.5, 2.0, np.nan, 3.0])
    return PassageResult(times, np.array([1, -1, 0, 1], dtype=np.int8), t0=1.0, t_max=4.0)


def test_summaries_that_allow_for_unfinished_paths(partly_censored):
    r = partly_censored
    assert (r.n_paths, r.n_censored, r.prob_upper, r.prob_lower) == (4, 1, 0.5, 0.25)
    assert r.restricted_mean() == pytest.approx((0.5 + 1.0 + 3.0 + 2.0) / 4)
    assert r.survival(2.0) == 0.5
    np.testing.assert_array_equal(r.survival([1.0, 1.5, 4.0]), [1.0, 0.75, 0.25])
    assert r.quantile(0.5) == 2.0
    np.testing.assert_array_equal(r.quantile([0.0, 0.75, 1.0]), [1.5, 3.0, np.inf])
    assert "not_crossed=1" in repr(r)


def test_mean_refuses_to_ignore_unfinished_paths(partly_censored):
    for name in ("mean", "sem"):
        with pytest.raises(ValueError, match="1 of 4 paths had not reached"):
            getattr(partly_censored, name)()


def test_mean_when_every_path_finished():
    r = PassageResult(np.array([1.0, 3.0]), np.array([1, 1], dtype=np.int8), t0=0.0, t_max=9.0)
    assert r.mean() == r.restricted_mean() == 2.0
    assert r.sem() == r.restricted_sem() == pytest.approx(1.0)


def test_questions_outside_the_simulated_period(partly_censored):
    with pytest.raises(ValueError, match="after t_max"):
        partly_censored.survival(5.0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        partly_censored.quantile(1.5)


def test_step_check_tells_a_coarse_step_from_a_fine_one():
    args = dict(upper=1.0, t_max=100.0, n_paths=100_000, seed=1)
    coarse = check_step(lambda t, v: 1.2 - v, 0.5, 0.0, dt=0.5, **args)
    assert coarse.detected
    assert "The step matters" in repr(coarse)
    fine = check_step(lambda t, v: 1.2 - v, 0.5, 0.0, dt=0.02, **args)
    assert not fine.detected
    assert "No effect of the step seen" in repr(fine)


def test_step_check_when_every_path_starts_on_the_barrier():
    check = check_step(0.0, 1.0, 1.0, upper=1.0, dt=0.1, t_max=1.0, n_paths=10)
    assert "nothing to check" in repr(check)
