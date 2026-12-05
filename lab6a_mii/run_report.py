import numpy as np
from transformer_lab import task1_parameters, task2_equivariance, task3_softmax_jacobian


def main():
    print("=" * 70)
    print("ЛАБОРАТОРНАЯ РАБОТА 6А. САМОВНИМАНИЕ И СЛОИ ТРАНСФОРМЕРОВ")
    print("=" * 70)

    print("\n[ЗАДАЧА 1] Число параметров блока самовнимания")
    print("Формула Q/K/V: 3D(D + 1)")
    print("Матрица внимания: N^2 элементов (0 обучаемых весов)")
    print("Формула MLP: 2DNH + H + DN (при H = DN)")
    print("-" * 70)
    print(f"{'N':<5} | {'Q/K/V веса':<12} | {'Элементы A':<12} | {'MLP (H=DN)':<12} | {'MLP / QKV':<10}")
    print("-" * 70)

    d = 64
    for n in [1, 4, 16, 64, 256]:
        qkv, attn, mlp = task1_parameters(d, n, h=d * n)
        ratio = mlp / qkv
        print(f"{n:<5} | {qkv:<12} | {attn:<12} | {mlp:<12} | {ratio:.3f}")

    print("\n[ЗАДАЧА 2] Эквивариантность самовнимания")
    print("Проверка Sa(XP) == Sa(X)P на случайных данных")
    print("-" * 70)
    print(f"{'D':<5} | {'N':<5} | {'max abs ΔSa':<15} | {'max abs ΔA':<15}")
    print("-" * 70)

    test_cases = [(3, 4), (8, 7), (16, 32)]
    for d_val, n_val in test_cases:
        diff_sa, diff_a = task2_equivariance(d_val, n_val)
        print(f"{d_val:<5} | {n_val:<5} | {diff_sa:.3e}       | {diff_a:.3e}")

    print("\nВывод: Разности на уровне машинного эпсилон (1e-16), доказательство верно.")

    print("\n[ЗАДАЧА 3] Якобиан функции softmax")
    z = [-3, 1, 100, 5, -1]
    print(f"Входные логиты: z = {z}")

    y, jacobian = task3_softmax_jacobian(z)
    print("\nВероятности y_i:")
    for i, val in enumerate(y):
        print(f"  y_{i + 1} = {val:.10e}")

    print("\nМатрица Якоби (J_ij = dy_i / dz_j):")
    print("    " + "".join([f"{'j=' + str(j + 1):<16}" for j in range(5)]))
    for i in range(5):
        row_str = "".join([f"{jacobian[i, j]:<16.6e}" for j in range(5)])
        print(f"i={i + 1} | {row_str}")

    print("\nВывод: Матрица почти нулевая (порядка 1e-42). Это означает,")
    print("что при таком доминировании одного логита градиенты затухают (vanishing gradient).")



if __name__ == '__main__':
    main()