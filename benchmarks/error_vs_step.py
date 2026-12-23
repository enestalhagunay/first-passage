"""Error of simulated mean first-passage times, as a function of the time step.

Compares first-passage with a plain Euler-Maruyama loop that looks at the barriers at
grid times, on three problems whose exact answer is known. Writes the results to
benchmarks/error_vs_step.csv and the figure in the README to docs/error_vs_step.png.

    python benchmarks/error_vs_step.py          # simulate and draw (takes minutes)
    python benchmarks/error_vs_step.py --draw   # draw from the existing results
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

import first_passage as fp

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "error_vs_step.csv"
FIGURE = ROOT / "docs" / "error_vs_step.png"
STEPS = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
PATHS = 200_000

PROBLEMS = {
    "Decision between two bounds": dict(
        equation="dX = dW,  bounds at ±1",
        drift=lambda t, x: np.zeros_like(x), sigma=1.0, x0=0.0,
        barriers=dict(upper=1.0, lower=-1.0),
    ),
    "Spike of a noisy neuron": dict(
        equation="dV = (1.2 − V) dt + 0.5 dW,  threshold at 1",
        drift=lambda t, x: 1.2 - x, sigma=0.5, x0=0.0, barriers=dict(upper=1.0),
    ),
    "Escape from a potential well": dict(
        equation="dX = (X − X³) dt + 0.7 dW,  from −1 to 0",
        drift=lambda t, x: x * (1 - x * x), sigma=0.7, x0=-1.0, barriers=dict(upper=0.0),
    ),
}  # fmt: skip


def plain_simulation(drift, sigma, x0, barriers, dt, seed):
    """What most people write: Euler-Maruyama, stopping at the first grid time beyond."""
    rng = np.random.default_rng(seed)
    upper, lower = barriers.get("upper", np.inf), barriers.get("lower", -np.inf)
    x, running, step = np.full(PATHS, x0), np.arange(PATHS), 0
    times = np.empty(PATHS)
    while running.size:
        x = x + drift(step * dt, x) * dt + sigma * np.sqrt(dt) * rng.standard_normal(x.size)
        step += 1
        out = (x >= upper) | (x <= lower)
        times[running[out]] = step * dt
        x, running = x[~out], running[~out]
    return times


def measure(name, dt):
    p, seed = PROBLEMS[name], round(1e4 * dt)
    args = p["drift"], p["sigma"], p["x0"]
    exact = fp.exact_mean(*args, **p["barriers"])
    plain = plain_simulation(*args, p["barriers"], dt, seed)
    ours = fp.simulate(*args, dt=dt, t_max=1e4, n_paths=PATHS, seed=seed, **p["barriers"]).times
    row = dict(problem=name, dt=dt, exact=exact)
    for label, times in (("plain", plain), ("first_passage", ours)):
        row[f"{label}_error"] = times.mean() / exact - 1
        row[f"{label}_stderr"] = times.std() / np.sqrt(PATHS) / exact
    return row


def simulate():
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(measure, *zip(*product(PROBLEMS, STEPS), strict=True)))
    with RESULTS.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})


def draw():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    ink, muted, grid, surface = "#191919", "#666666", "#e4e4e4", "#ffffff"
    series = {
        "plain": ("#f47230", "Plain simulation"),
        "first_passage": ("#257de0", "first-passage"),
    }
    with RESULTS.open() as file:
        rows = list(csv.DictReader(file))
    installed = {font.name for font in font_manager.fontManager.ttflist}
    fonts = ("Arial", "Liberation Sans", "DejaVu Sans")
    plt.rcParams["font.family"] = next(name for name in fonts if name in installed)
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.3), sharey=True, facecolor=surface)
    for ax, (name, p) in zip(axes, PROBLEMS.items(), strict=True):
        mine = [r for r in rows if r["problem"] == name]
        dt = np.array([float(r["dt"]) for r in mine])
        ax.axhline(0, color=muted, lw=1.2, dashes=(5, 3), zorder=1)
        for key, (color, label) in series.items():
            error = 100 * np.array([float(r[f"{key}_error"]) for r in mine])
            bars = 200 * np.array([float(r[f"{key}_stderr"]) for r in mine])
            ax.errorbar(dt, error, bars, color=color, lw=2, elinewidth=1.2, marker="o", ms=7,
                        mec=surface, mew=1.4, label=label, zorder=3)  # fmt: skip
            if key == "plain":
                at = int(np.argmin(np.abs(dt - 0.01)))
                ax.annotate(f"{error[at]:+.0f}%", (dt[at], error[at]), (-4, 9),
                            textcoords="offset points", ha="right", color=ink, size=11)  # fmt: skip
        ax.set_xscale("log")
        ax.set_xticks([0.001, 0.01, 0.1], ["0.001", "0.01", "0.1"])
        ax.xaxis.set_minor_formatter("")
        ax.set_yticks(range(0, 50, 10), [f"{v}%" for v in range(0, 50, 10)])
        ax.set_ylim(-4, 44)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(which="both", length=0, colors=muted, labelsize=10.5)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(name, loc="left", color=ink, size=12.5, weight="bold", pad=24)
        ax.text(0, 1.035, p["equation"], transform=ax.transAxes, color=muted, size=10)
        ax.set_xlabel("Time step", color=muted, size=10.5)
    axes[0].set_ylabel("Error of the mean time", color=muted, size=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.052, 1.0), ncols=2,
               frameon=False, labelcolor=ink, fontsize=11.5, handletextpad=0.6)  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.2)
    fig.savefig(FIGURE, dpi=170, facecolor=surface)


if __name__ == "__main__":
    if "--draw" not in sys.argv:
        simulate()
    draw()
