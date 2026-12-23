import argparse
import numpy as np


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference")
    parser.add_argument("result")
    args = parser.parse_args()

    reference = np.load(args.reference)
    result = np.load(args.result)

    if not np.array_equal(reference["x"], result["x"]):
        raise SystemExit("Сетки не совпадают")
    if reference["t"][-1] != result["t"][-1]:
        raise SystemExit("Разное конечное время")
    u_ref = reference["u_T"] if "u_T" in reference.files else reference["u"]
    u_res = result["u_T"] if "u_T" in result.files else result["u"]
    if u_ref.ndim == 2 and u_res.ndim == 2 and np.array_equal(reference["t"], result["t"]):
        # Сравниваем по слоям, чтобы не создавать ещё один массив размером со всю сетку.
        full_error = 0.0
        for m in range(len(u_ref)):
            diff = np.max(np.abs(u_ref[m] - u_res[m]))
            if not np.isfinite(diff):
                raise SystemExit("Некорректное значение в решении")
            full_error = max(full_error, diff)
        print(f"Максимальная ошибка по всем слоям: {full_error:.3e}")
        if full_error > 1e-8:
            raise SystemExit("Временные слои различаются")
    if u_ref.ndim == 2:
        u_ref = u_ref[-1]
    if u_res.ndim == 2:
        u_res = u_res[-1]
    if u_ref.shape != u_res.shape:
        raise SystemExit("Размеры решений не совпадают")
    error = float(np.max(np.abs(u_ref - u_res)))
    print(f"Максимальная ошибка финального слоя: {error:.3e}")
    print(f"Максимум |u|: {np.max(np.abs(u_res)):.6f}")
    print(f"Все значения конечны: {bool(np.all(np.isfinite(u_res)))}")
    if not np.isfinite(error) or error > 1e-8:
        raise SystemExit("Решения различаются")
