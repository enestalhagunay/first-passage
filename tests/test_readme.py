import re
from pathlib import Path

import pytest

import first_passage as fp

README = Path(__file__).resolve().parent.parent / "README.md"


@pytest.fixture(scope="module")
def names():
    """Run all Python blocks of the README in order and return what they defined."""
    blocks = re.findall(
        r"^```python\n(.*?)^```", README.read_text("utf-8"), re.DOTALL | re.MULTILINE
    )
    assert len(blocks) == 5
    space = {}
    for block in blocks:
        exec(block, space)
    return space


def test_code_runs(names):
    assert names["spikes"].n_censored == 0
    assert names["result"].n_paths == 1000


def test_quoted_results(names):
    text = README.read_text("utf-8")
    assert repr(names["check"]) in text
    r = fp.simulate(
        0.8, 1.0, 0.0, upper=1.0, lower=-1.0, dt=0.01, t_max=50.0, n_paths=100_000, seed=1
    )
    assert f"result.mean()  # {r.mean():.2f}," in text
    assert f"result.prob_upper  # {r.prob_upper:.2f}," in text
    assert f"# {fp.exact_mean(names['drift'], 0.5, 0.0, upper=1.0):.4f}" in text
    assert f"# {fp.exact_prob_upper(0.8, 1.0, 0.0, upper=1.0, lower=-1.0):.4f}" in text
