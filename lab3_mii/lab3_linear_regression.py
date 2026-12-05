import numpy as np
import pandas as pd
from linear_regression import ols_regression, calculate_statistics, confidence_intervals


def main():
    print("=" * 80)
    print("Лабораторная работа №3. Линейная регрессия (Липофильность)")
    print("=" * 80)

    # 1. Загрузка данных
    try:
        data = pd.read_csv('lipo.csv')
    except FileNotFoundError:
        print("Ошибка: файл lipo.csv не найден в текущей директории.")
        return

    # Сохраняем названия регрессоров для вывода
    feature_names = data.columns[2:].tolist()

    # Первая колонка — "Вещество" (пропускаем), вторая — logP (целевая),
    # остальные — 24 регрессора
    y = data.iloc[:, 1].values
    X = data.iloc[:, 2:].values

    n_samples, n_features = X.shape
    print(f"Размер выборки: {n_samples} веществ, {n_features} регрессоров.\n")

    # 2. Поиск МНК-оценок
    b, X_aug = ols_regression(X, y)

    # 3-5. Расчет остатков, дисперсии и R^2
    y_pred, e, s2, s, r2 = calculate_statistics(X_aug, y, b)

    print(f"Дисперсия ошибки (s^2): {s2:.4f}")
    print(f"Стандартная ошибка (s): {s:.4f}")
    print(f"Коэффициент детерминации (R^2): {r2:.4f}\n")

    # 6. Расчет доверительных интервалов
    lower, upper, se_b, t_crit = confidence_intervals(X_aug, y, b)

    # 7. Вывод таблицы коэффициентов
    print("Таблица коэффициентов регрессии (95% доверительный интервал):")
    print(
        f"{'Переменная':<12} | {'Оценка (b_i)':<12} | {'Ст. ошибка':<12} | {'Нижняя граница':<15} | {'Верхняя граница':<15}")
    print("-" * 78)

    # b[0] - это свободный член (intercept)
    print(f"{'Intercept':<12} | {b[0]:<12.4f} | {se_b[0]:<12.4f} | {lower[0]:<15.4f} | {upper[0]:<15.4f}")

    # b[1:] - это регрессоры
    for i, name in enumerate(feature_names):
        idx = i + 1  # сдвиг из-за свободного члена
        print(f"{name:<12} | {b[idx]:<12.4f} | {se_b[idx]:<12.4f} | {lower[idx]:<15.4f} | {upper[idx]:<15.4f}")

    # 8. Поиск значимых коэффициентов
    print("\nЗначимые коэффициенты (доверительный интервал не содержит 0):")
    significant = False
    for i in range(len(b)):
        if lower[i] > 0 or upper[i] < 0:
            name = "Свободный член" if i == 0 else feature_names[i - 1]
            print(f" - {name}: [{lower[i]:.4f}, {upper[i]:.4f}]")
            significant = True

    if not significant:
        print("  (нет значимых коэффициентов на уровне 95%)")


if __name__ == '__main__':
    main()