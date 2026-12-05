import numpy as np
import matplotlib.pyplot as plt

# Настройка шрифтов для русских подписей на графиках
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']


def wigner_surmise(s):
    # Теоретическая кривая Вигнера (формула 15 методички)
    return (np.pi * s / 2) * np.exp(-np.pi * s ** 2 / 4)


def get_unfolded_spacings(eigenvalues):
    # Разности между соседними собственными числами
    spacings = np.diff(eigenvalues)
    mean_spacing = np.mean(spacings)

    # Защита от деления на ноль
    if mean_spacing == 0:
        return spacings

    # Нормировка: среднее значение разностей должно быть равно 1
    return spacings / mean_spacing


def generate_goe_matrix(n_size, distribution='normal'):
    # Генерация исходной матрицы A с заданным распределением элементов
    if distribution == 'normal':
        A = np.random.normal(0, 1, (n_size, n_size))
    elif distribution == 'sign':
        A = np.random.choice([-1, 1], size=(n_size, n_size)).astype(float)
    else:
        raise ValueError(f"Неизвестное распределение: {distribution}")

    # Симметризация по формуле (8): B = A + A^T
    # Диагональ получает σ = 2, недиагональ — σ = √2
    B = A + A.T
    return B


def analyze_ensemble(n_size, n_matrices=1000, distribution='normal', plot=False):
    all_spacings = []

    for _ in range(n_matrices):
        # Генерируем симметричную матрицу
        B = generate_goe_matrix(n_size, distribution)

        # Собственные числа (eigh уже возвращает их по возрастанию)
        vals = np.linalg.eigh(B)[0]
        vals = np.sort(vals)

        # Нормированные разности для одной матрицы
        s = get_unfolded_spacings(vals)
        all_spacings.extend(s)

    all_spacings = np.array(all_spacings)

    # Построение гистограммы и теоретической кривой
    if plot:
        plt.figure(figsize=(8, 5))
        plt.hist(all_spacings, bins=50, density=True, alpha=0.6,
                 color='g', label='Гистограмма')

        # Кривая Вигнера на том же холсте
        s_theory = np.linspace(0, 3, 100)
        plt.plot(s_theory, wigner_surmise(s_theory), 'r-', lw=2,
                 label='Вигнер (GOE)')

        plt.title(f'Размер матрицы: {n_size}x{n_size}, '
                  f'Распределение: {distribution}')
        plt.xlabel('Нормированная разность s')
        plt.ylabel('Плотность вероятности')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlim(0, 3)
        plt.show()

    return all_spacings


def analytic_sign_2x2():
    # Перебор всех 16 комбинаций элементов A, B, C, D ∈ {-1, 1}
    values = []
    for A in [-1, 1]:
        for B in [-1, 1]:
            for C in [-1, 1]:
                for D in [-1, 1]:
                    # Формула (5): s = 2 * sqrt(d^2 + b^2)
                    b = (B + C) / np.sqrt(2)
                    d = (D - A) / np.sqrt(2)
                    s_raw = 2 * np.sqrt(d ** 2 + b ** 2)
                    values.append(s_raw)

    values = np.array(values)

    # Нормировка на среднее (unfolding)
    values = values / np.mean(values)
    return values