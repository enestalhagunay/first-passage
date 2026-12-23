import doctest
from importlib import import_module

import pytest


@pytest.mark.parametrize("module", ["_bridge", "_exact", "_simulate"])
def test_examples(module):
    results = doctest.testmod(import_module(f"first_passage.{module}"))
    assert results.attempted > 0
    assert results.failed == 0
