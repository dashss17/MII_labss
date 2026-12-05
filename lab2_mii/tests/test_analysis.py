import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from random_matrices import (
    wigner_surmise,
    get_unfolded_spacings,
    generate_goe_matrix,
    analyze_ensemble,
    analytic_sign_2x2,
)


def test_wigner_surmise_zero():
    # Кривая Вигнера в нуле равна нулю (отталкивание уровней)
    assert wigner_surmise(0.0) == pytest.approx(0.0)


def test_wigner_surmise_positive():
    # Кривая Вигнера положительна при s > 0
    s = np.linspace(0.01, 3, 50)
    assert np.all(wigner_surmise(s) > 0)


def test_unfolded_spacings_mean_is_one():
    # Среднее нормированных разностей должно быть равно 1
    vals = np.array([1.0, 2.0, 4.0, 7.0, 11.0])
    s = get_unfolded_spacings(vals)
    assert np.mean(s) == pytest.approx(1.0)


def test_generate_goe_symmetric():
    # Сгенерированная матрица должна быть симметричной
    np.random.seed(42)
    B = generate_goe_matrix(4, 'normal')
    assert np.allclose(B, B.T)


def test_generate_goe_diag_variance():
    # Проверка дисперсий
    np.random.seed(42)
    n = 20
    size = 2000
    diag_vals = []
    offdiag_vals = []
    for _ in range(size):
        B = generate_goe_matrix(n, 'normal')
        diag_vals.extend(np.diag(B))
        offdiag_vals.extend(B[np.triu_indices(n, k=1)])
    assert np.var(diag_vals) == pytest.approx(4.0, rel=0.1)
    assert np.var(offdiag_vals) == pytest.approx(2.0, rel=0.1)


def test_generate_sign_values():
    # Для distribution='sign' элементы B кратны 2 или равны 0
    np.random.seed(42)
    B = generate_goe_matrix(4, 'sign')
    assert np.all(np.isin(B, [-2, 0, 2]))


def test_analyze_ensemble_returns_array():
    # analyze_ensemble должен вернуть массив разностей
    np.random.seed(42)
    spacings = analyze_ensemble(4, n_matrices=50, distribution='normal')
    assert isinstance(spacings, np.ndarray)
    assert len(spacings) == 50 * 3  # (n-1) разностей на матрицу


def test_analytic_sign_2x2():
    # Аналитическое распределение для 2 на 2 sign содержит 16 значений
    values = analytic_sign_2x2()
    assert len(values) == 16
    assert np.all(values >= 0)