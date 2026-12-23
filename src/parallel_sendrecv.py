import argparse
import json
from pathlib import Path
from statistics import median
import numpy as np
from mpi4py import MPI
from sequential import (u_init, u_left, u_right, next_layer,
                        auxiliary_arrays_determination, solve as sequential_solve)


def solve(N, M, T, comm_cart):
    numprocs = comm_cart.Get_size()
    rank_cart = comm_cart.Get_rank()

    if numprocs == 1:
        x, t, u = sequential_solve(N, M, T)
        return x, t, u, u[-1]

    a, b = 0.0, 1.0
    t_0 = 0.0
    eps = 10**(-1.5)

    x, h = np.linspace(a, b, N+1, retstep=True)
    t, tau = np.linspace(t_0, T, M+1, retstep=True)

    rcounts, displs = auxiliary_arrays_determination(N+1, numprocs)
    left, right = comm_cart.Shift(0, 1)
    first = 0 if rank_cart == 0 else 1
    end = first + int(rcounts[rank_cart])
    N_part_aux = end if rank_cart == numprocs-1 else end+1
    begin = int(displs[rank_cart]) - first
    u_part_aux = np.empty((M+1, N_part_aux))
    u_part_aux[0] = u_init(x[begin:begin+N_part_aux])

    for m in range(M):
        layer = u_part_aux[m+1]
        layer[1:-1] = next_layer(u_part_aux[m], h, tau, eps)
        if rank_cart == 0:
            layer[0] = u_left(t[m+1])
        if rank_cart == numprocs-1:
            layer[-1] = u_right(t[m+1])

        # Два встречных обмена. За краем отрезка Shift возвращает MPI.PROC_NULL.
        comm_cart.Sendrecv(layer[1:2], dest=left, recvbuf=layer[-1:], source=right)
        comm_cart.Sendrecv(layer[-2:-1], dest=right, recvbuf=layer[:1], source=left)

    u_T = recv = None
    if rank_cart == 0:
        u_T = np.empty(N+1)
        recv = [u_T, rcounts, displs, MPI.DOUBLE]
    comm_cart.Gatherv([u_part_aux[M, first:end], MPI.DOUBLE], recv, root=0)

    return x, t, u_part_aux, u_T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=800)
    parser.add_argument("--M", type=int, default=300_000)
    parser.add_argument("--T", type=float, default=6.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    comm_cart = comm.Create_cart(dims=[comm.Get_size()], periods=[False], reorder=True)
    rank_cart = comm_cart.Get_rank()

    times = []
    for _ in range(args.repeats):
        x = t = u_part_aux = u_T = None
        comm_cart.Barrier()
        start = MPI.Wtime()
        x, t, u_part_aux, u_T = solve(args.N, args.M, args.T, comm_cart)
        comm_cart.Barrier()
        elapsed = np.array([MPI.Wtime() - start])
        longest = np.empty(1)
        comm_cart.Reduce(elapsed, longest, op=MPI.MAX, root=0)
        if rank_cart == 0:
            times.append(float(longest[0]))

    if rank_cart == 0:
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.output, x=x, t=t, u_T=u_T)

        row = dict(method="sendrecv", N=args.N, M=args.M, T=args.T,
                   processes=comm_cart.Get_size(), seconds=float(median(times)),
                   max_abs=float(np.max(np.abs(u_T))))
        print(json.dumps(row))

    comm_cart.Free()


if __name__ == "__main__":
    main()
