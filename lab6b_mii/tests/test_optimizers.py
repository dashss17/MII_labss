import numpy as np
import pytest
from optim_lab import (
    f1, golden_section_search, linear_model, train_gd, train_sgd, train_adam
)


def test_golden_section():
    # Минимум f1 находится примерно в точке 0.35 или 0.65
    min_x = golden_section_search(f1, 0, 1.5)
    assert 0.3 < min_x < 0.7


def test_gd_learning():
    # Проверка, что градиентный спуск уменьшает ошибку
    x = np.array([1, 2, 3, 4])
    y = 2 * x + 1
    params, history = train_gd(linear_model, x, y, np.zeros(2), lr=0.01, epochs=100)
    assert history[-1] < history[0]


def test_sgd_learning():
    # Проверка, что SGD тоже учится
    x = np.array([1, 2, 3, 4])
    y = 2 * x + 1
    params, history = train_sgd(linear_model, x, y, np.zeros(2), lr=0.01, epochs=100)
    assert history[-1] < history[0]


def test_adam_learning():
    # Проверка, что Adam работает
    x = np.array([1, 2, 3, 4])
    y = 2 * x + 1
    params, history = train_adam(linear_model, x, y, np.zeros(2), lr=0.01, epochs=100)
    assert history[-1] < history[0]