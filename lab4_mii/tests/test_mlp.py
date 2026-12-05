import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from mlp_perceptron import MLP, standardize, relu, relu_derivative


def test_relu():
    # Проверка ReLU: отрицательные -> 0, положительные без изменений
    x = np.array([-1.0, 0.0, 2.0])
    assert np.allclose(relu(x), [0.0, 0.0, 2.0])
    assert np.allclose(relu_derivative(x), [0.0, 0.0, 1.0])


def test_standardize():
    # Проверка стандартизации: среднее -> 0, ст. отклонение -> 1
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    x_scaled, mean, std = standardize(x)

    assert np.allclose(np.mean(x_scaled, axis=0), 0.0, atol=1e-7)
    assert np.allclose(np.std(x_scaled, axis=0), 1.0, atol=1e-7)


def test_mlp_forward_shape():
    # Проверка размерностей на выходе прямого прохода
    model = MLP(input_size=24, hidden_size=8)
    x = np.random.rand(10, 24)
    y_pred, z1, a1 = model.forward(x)

    assert y_pred.shape == (10, 1)
    assert z1.shape == (10, 8)
    assert a1.shape == (10, 8)


def test_mlp_learning():
    # Проверка, что на простых данных ошибка уменьшается
    np.random.seed(42)
    x = np.random.rand(100, 2)
    y = 2.0 * x[:, 0] + 3.0 * x[:, 1] + 1.0
    y = y.reshape(-1, 1)

    model = MLP(input_size=2, hidden_size=8)
    initial_loss = model.compute_loss(y, model.predict(x))
    model.fit(x, y, epochs=100, learning_rate=0.1, tol=1e-10)
    final_loss = model.compute_loss(y, model.predict(x))

    # Ошибка должна снизиться
    assert final_loss < initial_loss