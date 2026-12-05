import numpy as np
import pytest
from transformer_lab import task1_parameters, task2_equivariance, task3_softmax_jacobian


def test_task1():
    qkv, attn, _ = task1_parameters(64, 1)
    assert qkv == 12480
    assert attn == 1

    qkv, attn, _ = task1_parameters(64, 16, h=64 * 16)
    assert qkv == 12480
    assert attn == 256


def test_task2_equivariance():
    diff_sa, diff_a = task2_equivariance(d=16, n=32)
    assert diff_sa < 1e-12
    assert diff_a < 1e-12


def test_task3_jacobian():
    z = [-3, 1, 100, 5, -1]
    y, jacobian = task3_softmax_jacobian(z)

    assert np.isclose(sum(y), 1.0)
    assert jacobian[2, 2] > 0
    assert jacobian[2, 2] < 1e-40
    assert jacobian[0, 2] < 0
    assert jacobian[1, 3] < 0