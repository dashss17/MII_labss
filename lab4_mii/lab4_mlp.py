import numpy as np
import pandas as pd
from mlp_perceptron import MLP, standardize
from sklearn.neural_network import MLPRegressor


def main():
    print("=" * 60)
    print("Лабораторная работа №4. Двухслойный перцептрон (MLP)")
    print("=" * 60)

    # Загрузка данных
    try:
        data = pd.read_csv('lipo.csv')
    except FileNotFoundError:
        print("Ошибка: файл lipo.csv не найден.")
        return

    # Первая колонка - названия, вторая - y, остальные - X
    y = data.iloc[:, 1].values.reshape(-1, 1)
    x = data.iloc[:, 2:].values

    # Стандартизация X
    x_scaled, mean, std = standardize(x)

    # Параметры
    learning_rate = 0.01
    epochs = 5000
    tol = 1e-5
    hidden_sizes = [2, 4, 8, 16, 32]

    print(f"\nСкорость обучения (epsilon): {learning_rate}")
    print(f"Точность (delta): {tol}")
    print(f"Максимум итераций: {epochs}")
    print("-" * 60)

    # Ручная реализация
    for hidden_size in hidden_sizes:
        print(f"\nАрхитектура: 24 -> {hidden_size} -> 1")

        model = MLP(input_size=24, hidden_size=hidden_size)
        losses = model.fit(x_scaled, y, epochs=epochs,
                           learning_rate=learning_rate, tol=tol)

        final_mse = losses[-1]
        print(f"Финальный MSE (ручной GD): {final_mse:.5f}")

        # Анализ важности (норма весов w1)
        feature_importance = np.sum(np.abs(model.w1), axis=1)
        top_features = np.argsort(feature_importance)[::-1][:3]

        print("  Топ-3 самых важных регрессора (по норме весов):")
        for idx in top_features:
            feature_name = data.columns[idx + 2]
            print(f"    - {feature_name}: вес {feature_importance[idx]:.4f}")

    # Сравнение с sklearn
    print("\n" + "=" * 60)
    print("Сравнение с scikit-learn (MLPRegressor)")
    print("=" * 60)
    print("Примечание: sklearn использует оптимизатор Adam, поэтому")
    print("ошибка будет ниже, а итераций меньше, чем у ручного GD.\n")

    for hidden_size in hidden_sizes:
        # Создаем модель sklearn с такой же архитектурой
        sk_model = MLPRegressor(
            hidden_layer_sizes=(hidden_size,),
            activation='relu',
            solver='adam',
            learning_rate_init=learning_rate,
            max_iter=epochs,
            tol=tol,
            random_state=42
        )

        # Обучение (y нужно сделать одномерным)
        sk_model.fit(x_scaled, y.ravel())

        # Предсказание и MSE
        y_pred_sk = sk_model.predict(x_scaled).reshape(-1, 1)
        sk_mse = np.mean((y - y_pred_sk) ** 2)

        print(f"Архитектура 24 -> {hidden_size} -> 1:")
        print(f"  MSE (sklearn): {sk_mse:.5f}")
        print(f"  Число итераций: {sk_model.n_iter_}")


if __name__ == '__main__':
    main()