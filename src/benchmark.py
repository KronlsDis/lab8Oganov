import argparse
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "lab4Oganov/src"))
from benchmark import run


def save_results(rows, directory):
    directory.mkdir(parents=True, exist_ok=True)
    # Первой всегда запускается последовательная программа.
    base = rows[0]
    for row in rows:
        row["speedup"] = base["seconds"] / row["seconds"]
        row["efficiency"] = row["speedup"] / row["processes"]

    with (directory / "benchmark.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(base))
        writer.writeheader()
        writer.writerows(rows)

    processes = sorted({row["processes"] for row in rows[1:]})
    for field, label in (("seconds", "Время, с"), ("speedup", "Ускорение"),
                         ("efficiency", "Эффективность")):
        fig, ax = plt.subplots(figsize=(8, 4))
        for method in ["scatterv", "sendrecv"]:
            p, values = [], []
            for row in rows:
                if row["method"] == method:
                    p.append(row["processes"])
                    values.append(row[field])
            ax.plot(p, values, "o-", label=method)
        if field == "seconds":
            ax.axhline(base[field], color="gray", linestyle="--", label="Последовательно")
        elif field == "efficiency":
            ax.axhline(1, color="gray", linestyle="--", label="Идеальная эффективность")
        ax.set_xticks(processes)
        ax.set_xlabel("Число процессов")
        ax.set_ylabel(label)
        ax.grid()
        ax.legend()
        fig.tight_layout()
        name = "time" if field == "seconds" else field
        fig.savefig(directory / f"benchmark_{name}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--N", type=int, default=800)
    parser.add_argument("--M", type=int, default=300_000)
    parser.add_argument("--T", type=float, default=6.0)
    parser.add_argument("--processes", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--launcher", default="mpiexec")
    args = parser.parse_args()

    common = ["--N", args.N, "--M", args.M, "--T", args.T,
              "--repeats", args.repeats]
    rows = []
    rows.append(run(Path(__file__).with_name("sequential.py"), 1,
                    common, args.launcher))
    print("sequential 1", flush=True)

    for p in sorted(set(args.processes)):
        rows.append(run(Path(__file__).with_name("parallel_scatterv.py"), p,
                        common, args.launcher))
        print("scatterv", p, flush=True)
        rows.append(run(Path(__file__).with_name("parallel_sendrecv.py"), p,
                        common, args.launcher))
        print("sendrecv", p, flush=True)

    save_results(rows, args.output)
