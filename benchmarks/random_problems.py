"""Accuracy on random problems, judged by a solver that shares nothing with this package.

Draws one-dimensional problems with random forces, noise and barriers, and computes the exact
distribution of the crossing time of each from its Fokker-Planck equation. Then simulates it with

- a plain Euler-Maruyama loop that looks at the barriers at grid times,
- the same loop with the barriers moved inwards by ``barrier_shift``,
- the same loop with the textbook bridge formula, which takes the noise at the start of the step,
- ``first_passage.simulate``.

Writes the errors to benchmarks/random_problems.csv and prints the table in the README.

    python benchmarks/random_problems.py          # simulate (about 10 minutes on two cores)
    python benchmarks/random_problems.py --table  # print the table from the existing results
"""

import csv
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded

import first_passage as fp

RESULTS = Path(__file__).resolve().parent / "random_problems.csv"
# Numbers 0 to 59 were used to find weaknesses while the method was developed. These were not.
NUMBERS = range(60, 120)
STEPS = [0.1, 0.05, 0.02]
METHODS = ["plain", "moved barriers", "textbook bridge", "first-passage"]
PATHS = 200_000
T_MAX = 10.0
WALL = -7.0  # Where there is no lower barrier, the solver has a reflecting wall this far down.


def random_problem(number):
    """Everything about a problem follows from its number."""
    rng = np.random.default_rng([20261222, number])
    draw = rng.uniform

    force = ["constant", "linear", "cubic", "periodic"][number % 4]
    if force == "constant":
        c = rng.normal(0, 1)
        drift = lambda t, x: c + 0 * x
    elif force == "linear":
        rate, rest = draw(0.3, 2), draw(-1, 1.5)
        drift = lambda t, x: rate * (rest - x)
    elif force == "cubic":
        a, b, c = draw(0, 2), draw(0.5, 1.5), rng.normal(0, 0.4)
        drift = lambda t, x: a * x - b * x**3 + c
    else:
        a, k, phase, b, w = draw(0, 2), draw(1, 3), draw(0, 6), draw(0, 1.5), draw(1, 5)
        drift = lambda t, x: a * np.sin(k * x + phase) + b * np.sin(w * t)

    two = (number // 4) % 3 != 2
    kinds = ["constant", "affine", "quadratic", "exponential", "in time"]
    kinds = kinds if two else ["constant", "exponential", "in time"]
    noise = kinds[rng.integers(len(kinds))]
    s = draw(0.4, 1.1)
    if noise == "constant":
        sigma = lambda t, x: s + 0 * x
    elif noise == "affine":
        q = draw(-0.35, 0.35)
        sigma = lambda t, x: s * (1 + q * x)
    elif noise == "quadratic":
        q = draw(0, 0.6)
        sigma = lambda t, x: s * (1 + q * x**2)
    elif noise == "exponential":
        q = draw(-0.4, 0.4)
        sigma = lambda t, x: s * np.exp(q * x)
    else:
        w2 = draw(1, 6)
        sigma = lambda t, x: s * np.sqrt(1 + 0.6 * np.sin(w2 * t)) + 0 * x

    shape = ["fixed", "collapsing", "linear"][rng.integers(3)]
    top, bottom = draw(0.6, 1.5), -draw(0.6, 1.5)
    tau, slope = draw(0.5, 3), draw(-0.04, 0.1)
    if shape == "fixed":
        size = lambda t: 1.0
    elif shape == "collapsing":
        size = lambda t: 0.35 + 0.65 * np.exp(-t / tau)
    else:
        size = lambda t: 1 + slope * t
    x0 = bottom + (top - bottom) * draw(0.25, 0.75) if two else top - draw(0.4, 1.2)
    return dict(
        name=f"{force} force, {noise} noise, {shape} {'barriers' if two else 'barrier'}",
        drift=drift,
        sigma=sigma,
        x0=float(x0),
        upper=lambda t: top * size(t),
        lower=(lambda t: bottom * size(t)) if two else None,
    )


def exact_mean(problem, cells=2400, dt=2e-3):
    """Mean of min(crossing time, T_MAX), from the Fokker-Planck equation.

    Finite volumes in (x - lower) / (upper - lower), with Crank-Nicolson steps after a few
    implicit ones. Agrees with closed-form results to about 1e-5.
    """
    drift, sigma, x0 = problem["drift"], problem["sigma"], problem["x0"]
    upper, absorbs = problem["upper"], problem["lower"] is not None
    lower = problem["lower"] or (lambda t: WALL)
    cells = cells if absorbs else 6000
    dy = 1.0 / cells
    centre, face = (np.arange(cells) + 0.5) * dy, np.arange(cells + 1) * dy

    def speed(barrier, t):
        before, after = max(t - 1e-6, 0.0), t + 1e-6
        return (barrier(after) - barrier(before)) / (after - before)

    def operator(t):
        low, gap = lower(t), upper(t) - lower(t)
        d_low, d_gap = speed(lower, t), speed(upper, t) - speed(lower, t)
        flow = (drift(t, low + face * gap) - d_low - face * d_gap) / gap
        spread = 0.5 * (sigma(t, low + centre * gap) / gap) ** 2
        right = 0.5 * flow[1:-1] + spread[:-1] / dy
        left = 0.5 * flow[1:-1] - spread[1:] / dy
        above, main, below = np.zeros((3, cells))
        main[:-1] -= right / dy
        above[1:] -= left / dy
        main[1:] += left / dy
        below[:-1] += right / dy
        main[-1] -= 2 * spread[-1] / dy**2
        main[0] -= 2 * spread[0] / dy**2 if absorbs else 0.0
        return np.vstack([above, main, below])

    # Start from a narrow normal distribution, at the time at which it is right.
    low, gap = lower(0.0), upper(0.0) - lower(0.0)
    at_start = np.array([x0])
    width = 5 * dy * gap
    t = (width / sigma(0.0, at_start)[0]) ** 2
    density = np.exp(-0.5 * ((low + centre * gap - x0 - drift(0.0, at_start)[0] * t) / width) ** 2)
    density /= density.sum() * dy

    # The mean of min(time, T_MAX) is the integral of the probability of still running.
    mean, h, k = t, t / 4, 0
    while T_MAX - t > 1e-12:
        h = min(h * 1.03, dt, T_MAX - t) if k else h
        implicit = 1.0 if k < 8 else 0.5
        matrix = operator(t + h / 2)
        change = matrix[1] * density
        change[:-1] += matrix[0][1:] * density[1:]
        change[1:] += matrix[2][:-1] * density[:-1]
        system = -implicit * h * matrix
        system[1] += 1.0
        new = solve_banded((1, 1), system, density + (1 - implicit) * h * change)
        mean += 0.5 * h * (density.sum() + new.sum()) * dy
        density, t, k = new, t + h, k + 1
    return mean


def loop(problem, dt, seed, method):
    """What people write today, with one of the usual remedies."""
    rng = np.random.default_rng(seed)
    upper, lower = problem["upper"], problem["lower"] or (lambda t: -np.inf)
    x, total = np.full(PATHS, problem["x0"]), 0.0
    for k in range(round(T_MAX / dt)):
        t, t_next = k * dt, (k + 1) * dt
        noise = problem["sigma"](t, x) * np.sqrt(dt)
        y = x + problem["drift"](t, x) * dt + noise * rng.standard_normal(x.size)
        shift = fp.barrier_shift(noise, 1.0) if method == "moved barriers" else 0.0
        out = (y >= upper(t_next) - shift) | (y <= lower(t_next) + shift)
        if method == "textbook bridge":
            for start, end in [
                (upper(t) - x, upper(t_next) - y),
                (x - lower(t), y - lower(t_next)),
            ]:
                touched = np.exp(np.minimum(-2 * start * end / noise**2, 0.0))
                out |= rng.random(x.size) < touched
        total += np.count_nonzero(out) * (t + 0.5 * dt)
        x = y[~out]
        if not x.size:
            break
    return (total + x.size * T_MAX) / PATHS


def measure(number):
    """Relative error of the mean time, for every method and step."""
    problem = random_problem(number)
    exact = exact_mean(problem)
    rows = []
    for dt in STEPS:
        for method in METHODS:
            if method == "first-passage":
                try:
                    mean = fp.simulate(
                        problem["drift"], problem["sigma"], problem["x0"], dt=dt, t_max=T_MAX,
                        upper=problem["upper"], lower=problem["lower"], n_paths=PATHS, seed=number,
                    ).restricted_mean()  # fmt: skip
                except FloatingPointError:
                    mean = np.nan
            else:
                mean = loop(problem, dt, number, method)
            rows.append([number, problem["name"], dt, method, f"{mean / exact - 1:.5f}"])
    return rows


def print_table(rows):
    failed = {r[0] for r in rows if r[4] == "nan"}
    print(f"{len({r[0] for r in rows}) - len(failed)} problems. Left out, because first-passage")
    print(f"raised an error for at least one step: {', '.join(sorted(failed)) or 'none'}.\n")
    print("Error of the mean time, median (worst):\n")
    print("| step | " + " | ".join(METHODS) + " |\n|" + "---|" * (len(METHODS) + 1))
    for dt in STEPS:
        cells = []
        for method in METHODS:
            errors = [
                abs(float(r[4]))
                for r in rows
                if r[0] not in failed and float(r[2]) == dt and r[3] == method
            ]
            cells.append(f"{np.median(errors):.1%} ({max(errors):.1%})")
        print(f"| {dt} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    if "--table" not in sys.argv:
        with ProcessPoolExecutor() as pool:
            results = [row for rows in pool.map(measure, NUMBERS) for row in rows]
        with RESULTS.open("w", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerows([["number", "problem", "dt", "method", "error"], *results])
    with RESULTS.open(newline="") as file:
        print_table(list(csv.reader(file))[1:])
