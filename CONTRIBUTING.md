# Contributing

## Report a problem

The most useful report is a small problem whose exact answer you know, with the result that you got
instead. Please include the time step and the output of `first_passage.check_step`.

## Change the code

```
git clone https://github.com/enestalhagunay/first-passage
cd first-passage
pip install -e . --group dev
pytest
ruff check . && ruff format --check . && mypy src
```

`--group` needs pip 25.1 or later.

Two things to know about the tests:

- They compare simulations with exact results, at a tolerance of about 4.5 standard errors. With the
  fixed seeds they always give the same result. If you change how random numbers are drawn, even a
  correct method can fail one of them by chance: expect it about once in 500 such changes.
- A change to the method needs a test against a result that is known independently, not against the
  output of the previous version.
