import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
MPIEXEC = shutil.which("mpiexec") or shutil.which("mpirun")


def run_mpi(script, processes, *args):
    if MPIEXEC is None:
        pytest.skip("Не найден mpiexec или mpirun.")
    env = os.environ.copy()
    env.update(
        PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
        OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1",
        OMPI_MCA_rmaps_base_oversubscribe="1",
        OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
    )
    return subprocess.run(
        [MPIEXEC, "-n", str(processes), sys.executable, "-B",
         str(SRC / script), *map(str, args)],
        env=env, capture_output=True, encoding="utf-8", timeout=90,
    )


@pytest.mark.parametrize("script,processes,N", [
    ("sequential.py", 1, 12),
    ("parallel_scatterv.py", 1, 12), ("parallel_sendrecv.py", 1, 12),
    ("parallel_scatterv.py", 2, 11), ("parallel_sendrecv.py", 2, 11),
    ("parallel_scatterv.py", 4, 12), ("parallel_sendrecv.py", 4, 12),
    ("parallel_scatterv.py", 8, 7), ("parallel_sendrecv.py", 8, 7),
    ("parallel_scatterv.py", 16, 20), ("parallel_sendrecv.py", 16, 20),
])
def test_explicit_scheme(script, processes, N, tmp_path):
    M, T = 5, 0.01
    x = np.linspace(0, 1, N+1)
    h, tau = 1/N, T/M
    u = np.empty((M+1, N+1))
    u[0] = -np.cos(3*np.pi*x)
    u[:, 0], u[:, -1] = -1, 1
    # Считаем по одному узлу, включая узлы на стыках блоков.
    for m in range(M):
        for i in range(1, N):
            left, center, right = u[m, i-1:i+2]
            diffusion = 10**(-1.5)*(left - 2*center + right)/h**2
            flow = center*(right - left)/(2*h)
            u[m+1, i] = center + tau*(diffusion + flow + center**3)

    args = ["--N", N, "--M", M, "--T", T]
    file = tmp_path / "solution.npz"
    result = run_mpi(script, processes, *args, "--output", file)
    assert result.returncode == 0, result.stdout + result.stderr
    row = json.loads(result.stdout.splitlines()[-1])
    assert row["processes"] == processes
    with np.load(file) as data:
        np.testing.assert_allclose(data["x"], x)
        np.testing.assert_allclose(data["t"], np.linspace(0, T, M+1))
        if "u" in data:
            np.testing.assert_allclose(data["u"], u, atol=1e-11, rtol=1e-10)
        else:
            np.testing.assert_allclose(data["u_T"], u[-1], atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("script", ["parallel_scatterv.py", "parallel_sendrecv.py"])
def test_too_many_processes(script):
    result = run_mpi(script, 4, "--N", 2, "--M", 1)
    assert result.returncode != 0
    assert "превышает число узлов" in result.stdout + result.stderr
