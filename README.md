# Лабораторная работа №8

Команды Git Bash из папки `lab8Oganov`

```bash
python -m pip install -r requirements.txt
export MSMPI_PROGRESS_SPIN_LIMIT=16
export PYTHONUTF8=1
python src/sequential.py --N 80 --M 3000 --T 6 --output results/local/sequential.npz
mpiexec -n 4 python src/parallel_scatterv.py --N 80 --M 3000 --T 6 --output results/local/scatterv_4.npz
mpiexec -n 4 python src/parallel_sendrecv.py --N 80 --M 3000 --T 6 --output results/local/sendrecv_4.npz
python src/compare.py results/local/sequential.npz results/local/scatterv_4.npz
python src/compare.py results/local/sequential.npz results/local/sendrecv_4.npz
python src/visualize.py results/local/sequential.npz results/full/profiles.png
python src/benchmark.py results/full --N 800 --M 300000 --T 6 --repeats 1
python -m pytest -q tests
```

Проверочные примеры используют уменьшенные сетки. Замеры для сетки из задания находятся в `results/full`.

Таблицы, графики и пояснения приведены в [отчёте](report.md).
