import numpy as np


# Функция и метод золотого сечения
def f1(z):
    return 1 - 0.5 * np.exp(-10 * (z - 0.65) ** 2) - 0.45 * np.exp(-50 * (z - 0.35) ** 2)


def golden_section_search(func, a, b, tol=1e-6):
    phi = (1 + np.sqrt(5)) / 2
    resphi = 2 - phi

    x1 = a + resphi * (b - a)
    x2 = b - resphi * (b - a)
    f1_val = func(x1)
    f2_val = func(x2)

    while (b - a) > tol:
        if f1_val < f2_val:
            b = x2
            x2 = x1
            f2_val = f1_val
            x1 = a + resphi * (b - a)
            f1_val = func(x1)
        else:
            a = x1
            x1 = x2
            f1_val = f2_val
            x2 = b - resphi * (b - a)
            f2_val = func(x2)

    return (a + b) / 2


# Численный градиент
def numerical_gradient(func, params, eps=1e-6):
    grad = np.zeros_like(params)
    for i in range(len(params)):
        p_plus = params.copy()
        p_minus = params.copy()
        p_plus[i] += eps
        p_minus[i] -= eps
        grad[i] = (func(p_plus) - func(p_minus)) / (2 * eps)
    return grad


# Модели
def linear_model(x, params):
    w, b = params
    return w * x + b


def quadratic_model(x, params):
    w1, w2, b = params
    return w1 * x ** 2 + w2 * x + b


def relu(x):
    return np.maximum(0, x)


def mlp_model(x, params):
    w11, w12, b11, b12, w21, w22, b21 = params
    h1 = relu(w11 * x + b11)
    h2 = relu(w12 * x + b12)
    return relu(w21 * h1 + w22 * h2 + b21)


# Функции потерь
def loss_mse(y_true, y_pred):
    return np.sum((y_true - y_pred) ** 2)


def loss_mse_penalty(y_true, y_pred, params, lam=0.01):
    mse = np.sum((y_true - y_pred) ** 2)
    penalty = lam * np.sum(params ** 2)
    return mse + penalty


# Оптимизаторы
def train_gd(model_func, x, y, initial_params, lr=0.01, epochs=1000, lam=0.0):
    params = initial_params.copy()
    history = []

    def loss_fn(p):
        return loss_mse_penalty(y, model_func(x, p), p, lam)

    for _ in range(epochs):
        loss = loss_fn(params)
        history.append(loss)
        grad = numerical_gradient(loss_fn, params)
        params -= lr * grad

    return params, history


def train_sgd(model_func, x, y, initial_params, lr=0.01, epochs=1000, batch_size=4, lam=0.0):
    params = initial_params.copy()
    history = []
    n = len(x)

    def loss_fn(p, x_batch, y_batch):
        return loss_mse_penalty(y_batch, model_func(x_batch, p), p, lam)

    for _ in range(epochs):
        indices = np.random.permutation(n)
        epoch_loss = 0
        for i in range(0, n, batch_size):
            batch_idx = indices[i:i + batch_size]
            x_batch, y_batch = x[batch_idx], y[batch_idx]

            grad = numerical_gradient(lambda p: loss_fn(p, x_batch, y_batch), params)
            params -= lr * grad
            epoch_loss += loss_fn(params, x_batch, y_batch)

        history.append(epoch_loss / (n / batch_size))

    return params, history


def train_momentum(model_func, x, y, initial_params, lr=0.01, epochs=1000, beta=0.9, lam=0.0):
    params = initial_params.copy()
    v = np.zeros_like(params)
    history = []

    def loss_fn(p):
        return loss_mse_penalty(y, model_func(x, p), p, lam)

    for _ in range(epochs):
        loss = loss_fn(params)
        history.append(loss)
        grad = numerical_gradient(loss_fn, params)
        v = beta * v + (1 - beta) * grad
        params -= lr * v

    return params, history


def train_adam(model_func, x, y, initial_params, lr=0.01, epochs=1000, beta1=0.9, beta2=0.999, eps=1e-8, lam=0.0):
    params = initial_params.copy()
    m = np.zeros_like(params)
    v = np.zeros_like(params)
    history = []

    def loss_fn(p):
        return loss_mse_penalty(y, model_func(x, p), p, lam)

    for t in range(1, epochs + 1):
        loss = loss_fn(params)
        history.append(loss)
        grad = numerical_gradient(loss_fn, params)

        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad ** 2)

        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)

        params -= lr * m_hat / (np.sqrt(v_hat) + eps)

    return params, history