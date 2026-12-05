import numpy as np
import matplotlib.pyplot as plt
from optim_lab import (
    f1, golden_section_search, linear_model, quadratic_model, mlp_model,
    train_gd, train_sgd, train_momentum, train_adam
)


def main():
    print("=" * 70)
    print("ЛАБОРАТОРНАЯ РАБОТА 6b. ОПТИМИЗАЦИЯ И ГРАДИЕНТНЫЙ СПУСК")
    print("=" * 70)

    print("\n[ЗАДАЧА 1] Поиск минимума функции методом золотого сечения")
    min_x = golden_section_search(f1, 0, 1.5)
    print(f"Найденный минимум: x = {min_x:.6f}, f(x) = {f1(min_x):.6f}")

    z = np.linspace(0, 1.5, 200)
    plt.figure(figsize=(8, 4))
    plt.plot(z, f1(z), label='f(z)')
    plt.scatter([min_x], [f1(min_x)], color='red', label='Минимум')
    plt.title('Задача 1: Метод золотого сечения')
    plt.legend()
    plt.grid(True)
    plt.savefig('task1.png')
    plt.close()
    print("График сохранен как 'task1.png'")

    # Данные
    x_data = np.array([0.03, 0.19, 0.34, 0.46, 0.78, 0.81, 1.08, 1.18, 1.39, 1.60, 1.65, 1.90])
    y_data = np.array([0.67, 0.85, 1.05, 1.00, 1.40, 1.50, 1.30, 1.54, 1.55, 1.68, 1.73, 1.60])

    models = {
        'Линейная': (linear_model, np.zeros(2)),
        'Квадратичная': (quadratic_model, np.zeros(3)),
        'MLP': (mlp_model, np.random.randn(7))
    }

    # GD
    print("\n[ЗАДАЧА 2] Классический градиентный спуск (GD)")
    for name, (func, init_p) in models.items():
        params, history = train_gd(func, x_data, y_data, init_p, lr=0.01, epochs=2000)
        print(f"  {name:<12}: Финальный loss = {history[-1]:.4f}")

        plt.figure(figsize=(8, 4))
        plt.plot(history, label=f'GD - {name}')
        plt.title(f'Сходимость loss (GD) - {name}')
        plt.xlabel('Итерация')
        plt.ylabel('MSE Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'task2_gd_{name}.png')
        plt.close()

    # SGD
    print("\n[ЗАДАЧА 3] Стохастический градиентный спуск (SGD)")
    func, init_p = models['MLP']
    for bs in [2, 4, 8]:
        params, history = train_sgd(func, x_data, y_data, init_p, lr=0.01, epochs=1000, batch_size=bs)
        print(f"  MLP, batch_size={bs}: Финальный loss = {history[-1]:.4f}")

        plt.figure(figsize=(8, 4))
        plt.plot(history, label=f'SGD (bs={bs})')
        plt.title(f'Сходимость loss (SGD, bs={bs})')
        plt.xlabel('Эпоха')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'task3_sgd_bs{bs}.png')
        plt.close()

    # Momentum и Adam
    print("\n[ЗАДАЧА 4] Импульс Нестерова (Momentum) и Adam")

    params, history_mom = train_momentum(func, x_data, y_data, init_p, lr=0.01, epochs=1000)
    print(f"  MLP, Momentum: Финальный loss = {history_mom[-1]:.4f}")

    params, history_adam = train_adam(func, x_data, y_data, init_p, lr=0.01, epochs=1000)
    print(f"  MLP, Adam:     Финальный loss = {history_adam[-1]:.4f}")

    plt.figure(figsize=(8, 4))
    plt.plot(history_mom, label='Momentum')
    plt.plot(history_adam, label='Adam')
    plt.title('Сравнение оптимизаторов (MLP)')
    plt.xlabel('Итерация')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('task4_optimizers.png')
    plt.close()

    # Квадратичный штраф
    print("\n[ЗАДАЧА 5] Квадратичный штраф (L2-регуляризация)")
    lam_val = 0.1
    print(f"Коэффициент штрафа lambda = {lam_val}")

    _, hist_no_pen = train_adam(func, x_data, y_data, init_p, lr=0.01, epochs=1000, lam=0.0)
    print(f"  MLP, Adam без штрафа: Финальный loss = {hist_no_pen[-1]:.4f}")

    _, hist_pen = train_adam(func, x_data, y_data, init_p, lr=0.01, epochs=1000, lam=lam_val)
    print(f"  MLP, Adam со штрафом: Финальный loss = {hist_pen[-1]:.4f}")

    plt.figure(figsize=(8, 4))
    plt.plot(hist_no_pen, label='Adam (без штрафа)')
    plt.plot(hist_pen, label=f'Adam (со штрафом λ={lam_val})')
    plt.title('Сравнение с L2-регуляризацией и без')
    plt.xlabel('Итерация')
    plt.ylabel('Loss (MSE + Penalty)')
    plt.legend()
    plt.grid(True)
    plt.savefig('task5_penalty.png')
    plt.close()

if __name__ == '__main__':
    main()