# Точка входа для лабораторной работы 2 «Свойства случайных матриц»

import numpy as np
from random_matrices import analyze_ensemble, analytic_sign_2x2


def main():
    print("=" * 60)
    print("Лабораторная работа №2. Свойства случайных матриц")
    print("=" * 60)

    # Шаги 1-8: нормальное распределение (GOE)
    print("\n[1] Генерация для нормального распределения N(0,1)...")
    for size in [2, 4, 16]:
        print(f"  Размер {size}x{size}...")
        analyze_ensemble(size, n_matrices=1000,
                         distribution='normal', plot=True)

    # Шаг 9: распределение {-1, 1}
    print("\n[2] Генерация для матриц из {-1, 1}...")
    for size in [2, 4, 16]:
        print(f"  Размер {size}x{size}...")
        analyze_ensemble(size, n_matrices=1000,
                         distribution='sign', plot=True)

    # Шаги 10–11: аналитический результат для 2 на 2 sign
    print("\n[3] Аналитическое распределение для 2x2 sign:")
    values = analytic_sign_2x2()
    unique, counts = np.unique(values, return_counts=True)
    for v, c in zip(unique, counts):
        print(f"  s = {v:.4f}  (встречается {c} раз)")


if __name__ == '__main__':
    main()