import numpy as np
from decimal import Decimal, getcontext

getcontext().prec = 110


def task1_parameters(d, n, h=None):
    qkv_params = 3 * (d * d + d)
    attention_elements = n * n

    if h is None:
        h = d * n
    mlp_params = 2 * d * n * h + h + d * n

    return qkv_params, attention_elements, mlp_params


def task2_equivariance(d, n, seed=42):
    np.random.seed(seed)
    x = np.random.randn(d, n)

    w_q = np.random.randn(d, d)
    w_k = np.random.randn(d, d)
    w_v = np.random.randn(d, d)

    b_q = np.random.randn(d, 1)
    b_k = np.random.randn(d, 1)
    b_v = np.random.randn(d, 1)

    p = np.eye(n)
    p = np.roll(p, shift=1, axis=1)

    def self_attention(x_in):
        q = w_q @ x_in + b_q
        k = w_k @ x_in + b_k
        v = w_v @ x_in + b_v

        s = k.T @ q / np.sqrt(d)

        s_exp = np.exp(s - np.max(s, axis=0, keepdims=True))
        a = s_exp / np.sum(s_exp, axis=0, keepdims=True)

        return v @ a, a

    sa_x, a_x = self_attention(x)
    sa_xp, a_xp = self_attention(x @ p)

    diff_sa = np.max(np.abs(sa_xp - sa_x @ p))
    diff_a = np.max(np.abs(a_xp - p.T @ a_x @ p))

    return diff_sa, diff_a


def task3_softmax_jacobian(z_vals):
    z = [Decimal(str(val)) for val in z_vals]

    exp_z = [val.exp() for val in z]
    sum_exp = sum(exp_z)
    y = [val / sum_exp for val in exp_z]

    n = len(z)
    j = np.zeros((n, n), dtype=object)

    for i in range(n):
        for j_idx in range(n):
            if i == j_idx:
                j[i, j_idx] = y[i] * (sum_exp - exp_z[i]) / sum_exp
            else:
                j[i, j_idx] = -y[i] * y[j_idx]

    y_floats = [float(val) for val in y]
    j_floats = np.array([[float(val) for val in row] for row in j])

    return y_floats, j_floats