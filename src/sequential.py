import argparse
import json
from pathlib import Path
import time
import numpy as np


def u_init(x):
    return np.sin(3*np.pi*(x - 1/6))


def u_left(t):
    return -1.0


def u_right(t):
    return 1.0


def next_layer(u, h, tau, eps):
    # Срезы задают левых соседей, внутренние узлы и правых соседей.
    left, center, right = u[:-2], u[1:-1], u[2:]
    d2 = (right - 2*center + left) / h**2
    d1 = (right - left) / (2*h)
    return center + eps*tau*d2 + tau*center*d1 + tau*center**3


def auxiliary_arrays_determination(length, numprocs):
    if length < numprocs:
        raise SystemExit("Число процессов превышает число узлов")
    ave, res = divmod(length, numprocs)
    rcounts = np.empty(numprocs, dtype=np.int32)
    displs = np.zeros(numprocs, dtype=np.int32)
    for k in range(numprocs):
        rcounts[k] = ave + (k < res)
        if k > 0:
            displs[k] = displs[k-1] + rcounts[k-1]
    return rcounts, displs


def solve(N, M, T):
    a, b = 0.0, 1.0
    t_0 = 0.0
    eps = 10**(-1.5)

    x, h = np.linspace(a, b, N+1, retstep=True)
    t, tau = np.linspace(t_0, T, M+1, retstep=True)

    u = np.empty((M+1, N+1))

    u[0] = u_init(x)
    for m in range(M+1):
        u[m, 0] = u_left(t[m])
        u[m, N] = u_right(t[m])

    for m in range(M):
        u[m+1, 1:-1] = next_layer(u[m], h, tau, eps)

    return x, t, u


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=800)
    parser.add_argument("--M", type=int, default=300_000)
    parser.add_argument("--T", type=float, default=6.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    times = []
    for _ in range(args.repeats):
        x = t = u = None
        start = time.perf_counter()
        x, t, u = solve(args.N, args.M, args.T)
        times.append(time.perf_counter() - start)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.output, x=x, t=t, u=u)

    row = dict(method="sequential", N=args.N, M=args.M, T=args.T, processes=1,
               seconds=float(np.median(times)),
               max_abs=float(np.max(np.abs(u[-1]))))
    print(json.dumps(row))


if __name__ == "__main__":
    main()
