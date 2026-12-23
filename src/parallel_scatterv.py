import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
from mpi4py import MPI
from sequential import (u_init, u_left, u_right, next_layer,
                        auxiliary_arrays_determination, solve as sequential_solve)


def solve(N, M, T, comm):
    if comm.Get_size() == 1:
        return sequential_solve(N, M, T)

    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    a, b = 0.0, 1.0
    t_0 = 0.0
    eps = 10**(-1.5)

    x, h = np.linspace(a, b, N+1, retstep=True)
    t, tau = np.linspace(t_0, T, M+1, retstep=True)

    rcounts, displs = auxiliary_arrays_determination(N+1, numprocs)
    N_part = int(rcounts[rank])
    # Крайним блокам нужен один соседний узел, остальным два.
    rcounts_from_0 = rcounts + 2
    rcounts_from_0[0] -= 1
    rcounts_from_0[-1] -= 1
    displs_from_0 = displs - 1
    displs_from_0[0] = 0

    u = None
    if rank == 0:
        u = np.empty((M+1, N+1))
        u[0] = u_init(x)
        u[0, 0], u[0, -1] = u_left(t[0]), u_right(t[0])

    u_part = np.empty(N_part)
    u_part_aux = np.empty(rcounts_from_0[rank])
    first = 1 if rank == 0 else 0
    end = N_part-1 if rank == numprocs-1 else N_part
    send = recv = None
    for m in range(M):
        if rank == 0:
            send = [u[m], rcounts_from_0, displs_from_0, MPI.DOUBLE]
            recv = [u[m+1], rcounts, displs, MPI.DOUBLE]
        comm.Scatterv(send, [u_part_aux, MPI.DOUBLE], root=0)
        u_part[first:end] = next_layer(u_part_aux, h, tau, eps)
        if rank == 0:
            u_part[0] = u_left(t[m+1])
        if rank == numprocs-1:
            u_part[-1] = u_right(t[m+1])
        comm.Gatherv([u_part, MPI.DOUBLE], recv, root=0)

    return x, t, u


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=800)
    parser.add_argument("--M", type=int, default=300_000)
    parser.add_argument("--T", type=float, default=6.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    times = []
    for _ in range(args.repeats):
        x = t = u = None
        comm.Barrier()
        start = MPI.Wtime()
        x, t, u = solve(args.N, args.M, args.T, comm)
        comm.Barrier()
        elapsed = np.array([MPI.Wtime() - start])
        longest = np.empty(1)
        comm.Reduce(elapsed, longest, op=MPI.MAX, root=0)
        if rank == 0:
            times.append(float(longest[0]))

    if rank == 0:
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.output, x=x, t=t, u=u)

        row = dict(method="scatterv", N=args.N, M=args.M, T=args.T,
                   processes=comm.Get_size(), seconds=float(median(times)),
                   max_abs=float(np.max(np.abs(u[-1]))))
        print(json.dumps(row))


if __name__ == "__main__":
    main()
