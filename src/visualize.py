import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    data = np.load(args.input)
    x = data["x"]
    t = data["t"]
    u = data["u"]

    M = u.shape[0] - 1
    indices = list(dict.fromkeys([0, M//30, M//10, 2*M//5, M]))

    fig, ax = plt.subplots(figsize=(8, 4))
    for m in indices:
        ax.plot(x, u[m], label=f"t = {t[m]:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("u")
    ax.grid()
    ax.legend()
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
