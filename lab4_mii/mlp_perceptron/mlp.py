import numpy as np


def standardize(x_train, x_test=None):
    # Стандартизация признаков (вычитание среднего и деление на ст. отклонение)
    mean = np.mean(x_train, axis=0)
    std = np.std(x_train, axis=0)
    std[std == 0] = 1.0  # Защита от деления на ноль

    x_train_scaled = (x_train - mean) / std
    if x_test is not None:
        x_test_scaled = (x_test - mean) / std
        return x_train_scaled, x_test_scaled, mean, std
    return x_train_scaled, mean, std


def relu(x):
    # Функция активации ReLU
    return np.maximum(0, x)


def relu_derivative(x):
    # Производная ReLU: 1, если x > 0, иначе 0
    return (x > 0).astype(float)


class MLP:
    def __init__(self, input_size, hidden_size, output_size=1, random_state=42):
        np.random.seed(random_state)
        # Инициализация весов (метод Ксавье)
        self.w1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros((1, output_size))

    def forward(self, x):
        # Прямой проход
        z1 = np.dot(x, self.w1) + self.b1
        a1 = relu(z1)
        z2 = np.dot(a1, self.w2) + self.b2
        return z2, z1, a1

    def compute_loss(self, y_true, y_pred):
        # MSE (Mean Squared Error)
        return np.mean((y_true - y_pred) ** 2)

    def backward(self, x, y_true, y_pred, z1, a1):
        # Обратный проход (вычисление градиентов)
        m = x.shape[0]

        # Градиент для выходного слоя
        dz2 = 2 * (y_pred - y_true) / m
        dw2 = np.dot(a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # Градиент для скрытого слоя
        da1 = np.dot(dz2, self.w2.T)
        dz1 = da1 * relu_derivative(z1)
        dw1 = np.dot(x.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        return dw1, db1, dw2, db2

    def update_weights(self, dw1, db1, dw2, db2, learning_rate):
        # Обновление весов (шаг градиентного спуска)
        self.w1 -= learning_rate * dw1
        self.b1 -= learning_rate * db1
        self.w2 -= learning_rate * dw2
        self.b2 -= learning_rate * db2

    def fit(self, x, y, epochs=1000, learning_rate=0.01, tol=1e-5, decay_rate=0.0):
        # Обучение модели
        losses = []
        prev_loss = float('inf')

        for epoch in range(epochs):
            # Прямой проход
            y_pred, z1, a1 = self.forward(x)
            loss = self.compute_loss(y, y_pred)
            losses.append(loss)

            # Проверка на сходимость
            if abs(prev_loss - loss) < tol:
                print(f"  Сошлось на итерации {epoch} (loss: {loss:.5f})")
                break
            prev_loss = loss

            # Обратный проход и обновление
            dw1, db1, dw2, db2 = self.backward(x, y, y_pred, z1, a1)

            # Если задан decay, уменьшаем шаг
            lr = learning_rate / (1.0 + decay_rate * epoch)
            self.update_weights(dw1, db1, dw2, db2, lr)
        else:
            print(f"  Достигнут лимит итераций ({epochs}), финальный loss: {loss:.5f}")

        return losses

    def predict(self, x):
        # Предсказание (только прямой проход)
        y_pred, _, _ = self.forward(x)
        return y_pred