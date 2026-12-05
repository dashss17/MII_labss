import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from linear_regression import ols_regression, calculate_statistics, confidence_intervals


def test_perfect_linear_relationship():
    # Проверка на идеальных данных: y = 2 + 3*x1 - 1*x2
    np.random.seed(42)
    X = np.random.rand(100, 2)
    y = 2.0 + 3.0 * X[:, 0] - 1.0 * X[:, 1]

    b, X_aug = ols_regression(X, y)
    assert np.allclose(b, [2.0, 3.0, -1.0])

    y_pred, e, s2, s, r2 = calculate_statistics(X_aug, y, b)
    assert np.allclose(e, 0.0)
    assert r2 == pytest.approx(1.0)


def test_r2_bounds():
    # Значение R^2 для модели с константой должно лежать в пределах [0, 1]
    np.random.seed(42)
    X = np.random.rand(50, 3)
    y = 5.0 + np.dot(X, [1.5, -2.0, 0.5]) + np.random.normal(0, 1, 50)

    b, X_aug = ols_regression(X, y)
    _, _, _, _, r2 = calculate_statistics(X_aug, y, b)

    assert 0 <= r2 <= 1


def test_confidence_intervals_shape():
    # Проверка корректности возвращаемых массивов и их границ
    np.random.seed(42)
    X = np.random.rand(20, 2)
    y = np.random.rand(20)

    b, X_aug = ols_regression(X, y)
    lower, upper, se, t_crit = confidence_intervals(X_aug, y, b)

    # Длина массивов должна совпадать с числом параметров (2 регрессора + 1 константа)
    assert len(lower) == 3
    assert len(upper) == 3
    assert len(se) == 3
    # Оценка должна лежать внутри своего доверительного интервала
    assert np.all(lower <= b)
    assert np.all(upper >= b)