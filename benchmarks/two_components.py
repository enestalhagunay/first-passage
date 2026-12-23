"""Accuracy on models with two components, compared with brute force.

The reference is a separate program in C, two_components.c, that takes plain steps of 4e-4.
Needs a C compiler. Writes the results to benchmarks/two_components.csv.

    python benchmarks/two_components.py   # about 25 minutes on two cores
"""

import csv
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import first_passage as fp

HERE = Path(__file__).resolve().parent
STEPS = [0.1, 0.05, 0.02]
T_MAX = 30.0


def columns(*values):
    return np.stack(values, axis=-1)


def volatility_drift(t, z):
    return columns(np.full(len(z), 0.05), 1.5 * (np.log(0.09) - z[:, 1]))


def shared_noise(t, z):
    """Falling prices make the volatility rise."""
    v = np.exp(0.5 * z[:, 1])
    return np.stack([columns(0.8 * v, -0.6 * v), np.tile([0.0, 0.8], (len(z), 1))], axis=1)


def predation_noise(t, z):
    return 0.35 * np.sqrt(np.maximum(z[:, :1], 0) * np.maximum(z[:, 1:], 0)) * np.ones(2)


# Name, drift, diffusion, starting state and upper barrier for the first component.
MODELS = [
    ("neuron with coloured input", lambda t, z: columns(0.9 - z[:, 0] + z[:, 1], -z[:, 1] / 0.3),
     np.array([0.0, 0.9]), [0.0, 0.0], 1.0),
    ("coupled populations, shared noise",
     lambda t, z: columns(0.6 - z[:, 0] + 0.8 * z[:, 1], -0.5 * z[:, 1] - 0.4 * z[:, 0]),
     np.array([[0.6, 0.3], [0.0, 0.7]]), [0.0, 0.0], 1.0),
    ("FitzHugh-Nagumo neuron",
     lambda t, z: columns(z[:, 0] - z[:, 0] ** 3 / 3 - z[:, 1] + 0.35,
                          0.2 * (z[:, 0] + 0.7 - 0.8 * z[:, 1])),
     np.array([0.35, 0.1]), [-1.0, -0.4], 1.0),
    ("underdamped escape", lambda t, z: columns(z[:, 1], z[:, 0] - z[:, 0] ** 3 - 0.8 * z[:, 1]),
     np.array([0.0, 0.75]), [-1.0, 0.0], 0.5),
    ("stochastic volatility, shared noise", volatility_drift, shared_noise,
     [0.0, np.log(0.09)], 0.3),
    ("two species, noise grows with size",
     lambda t, z: columns(1.2 + 0.6 * z[:, 1] - z[:, 0], 0.5 - z[:, 1]),
     lambda t, z: np.array([0.45, 0.4]) * np.sqrt(0.2 + z * z), [0.5, 0.5], 2.2),
    ("stochastic volatility, independent noise", volatility_drift,
     lambda t, z: columns(np.exp(0.5 * z[:, 1]), np.full(len(z), 0.8)), [0.0, np.log(0.09)], 0.3),
    ("prey and predator, noise depends on both",
     lambda t, z: columns(0.8 - 0.5 * z[:, 0] * z[:, 1], 0.5 * z[:, 0] * z[:, 1] - 0.6 * z[:, 1]),
     predation_noise, [1.0, 1.0], 2.0),
]  # fmt: skip


def main():
    with tempfile.TemporaryDirectory() as folder:
        program = Path(folder) / "two_components"
        source = HERE / "two_components.c"
        subprocess.run(["cc", "-O3", "-o", program, source, "-lm"], check=True)

        def brute_force(job):
            command = [program, *map(str, job)]
            out = subprocess.run(command, capture_output=True, text=True, check=True).stdout
            return [float(v) for v in out.split()]

        numbers = range(1, len(MODELS) + 1)
        with ThreadPoolExecutor(2) as pool:
            exact = list(pool.map(brute_force, [(m, 4e-4, 400_000, T_MAX, m) for m in numbers]))
            jobs = [(m, dt, 400_000, T_MAX, 99, "plain") for m in numbers for dt in STEPS]
            plain = iter(list(pool.map(brute_force, jobs)))

    rows = []
    for (name, drift, diffusion, x0, barrier), (mean, sem) in zip(MODELS, exact, strict=True):
        print(f"{name}: {mean:.4f} +/- {sem:.4f}")
        for dt in STEPS:
            result = fp.simulate(
                drift, diffusion, x0, upper=barrier, dt=dt, t_max=T_MAX, n_paths=400_000, seed=5
            )
            loop, _ = next(plain)
            plainly, ours = loop / mean - 1, result.restricted_mean() / mean - 1
            noise = np.hypot(result.restricted_sem(), sem) / mean
            rows.append([name, dt, f"{plainly:.4f}", f"{ours:.4f}", f"{noise:.4f}"])
            print(f"  dt={dt}: plain {plainly:+.1%}, first-passage {ours:+.2%} +/- {noise:.2%}")
    with (HERE / "two_components.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerows([["model", "dt", "plain", "first_passage", "standard_error"], *rows])


if __name__ == "__main__":
    main()
