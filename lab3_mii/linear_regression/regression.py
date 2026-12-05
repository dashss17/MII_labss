import numpy as np
from scipy import stats
k

def ols_regression(X, y):
    # Добавляем столбец из единиц для оценки свободного члена (intercept)
    n_samples, n_features = X.shape
    X_aug = np.hstack([np.ones((n_samples, 1)), X])

    # Находим МНК-оценки: b = (X^T X)^(-1) X^T y
    # Используем lstsq для лучшей численной устойчивости
    b, residuals, rank, s = np.linalg.lstsq(X_aug, y, rcond=None)

    return b, X_aug


def calculate_statistics(X_aug, y, b):
    n, k = X_aug.shape

    # Вектор предсказанных значений и вектор остатков
    y_pred = X_aug @ b
    e = y - y_pred

    # Сумма квадратов остатков (RSS)
    rss = np.sum(e ** 2)

    # Дисперсия ошибки (s^2) и стандартная ошибка регрессии (s)
    # Количество степеней свободы: n - k (где k — число параметров)
    df = n - k
    s2 = rss / df
    s = np.sqrt(s2)

    # Общая сумма квадратов (TSS) для расчета R^2
    tss = np.sum((y - np.mean(y)) ** 2)

    # Коэффициент детерминации R^2
    r2 = 1 - (rss / tss)

    return y_pred, e, s2, s, r2


def confidence_intervals(X_aug, y, b, confidence=0.95):
    n, k = X_aug.shape
    df = n - k

    # Считаем остатки и дисперсию ошибки для ковариационной матрицы
    y_pred = X_aug @ b
    e = y - y_pred
    rss = np.sum(e ** 2)
    s2 = rss / df

    # Ковариационная матрица оценок: s^2 * (X^T X)^(-1)
    XtX_inv = np.linalg.inv(X_aug.T @ X_aug)
    cov_b = s2 * XtX_inv

    # Стандартные ошибки коэффициентов (корни из диагонали)
    se_b = np.sqrt(np.diag(cov_b))

    # Критическое значение t-статистики (двустороннее)
    alpha = 1 - confidence
    t_crit = stats.t.ppf(1 - alpha / 2, df)

    # Границы доверительных интервалов
    lower = b - t_crit * se_b
    upper = b + t_crit * se_b

    return lower, upper, se_b, t_crit