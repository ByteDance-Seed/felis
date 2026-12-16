# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import numpy as np
from numpy.typing import NDArray
import scipy.special as ss

_rng = np.random.default_rng(seed=None)


def uniform(low=0.0, high=1.0, size=None):
    return _rng.uniform(low, high, size)


def categorical_sample(rand: float, prob_list) -> int:
    cume_prob = np.cumsum(prob_list)
    return np.searchsorted(cume_prob, rand, side="right")


def softmax(logits):
    return ss.softmax(logits)


def logsumexp_fast(x):
    return np.logaddexp.reduce(x)


def logsumexp(x, axis=None):
    return ss.logsumexp(x, axis)


def logsumexp_with_coeff(expoents, coefficients, axis=None):
    return ss.logsumexp(a=expoents, b=coefficients, axis=axis, return_sign=True)


def solve_Qp_p(Qmatrix: NDArray) -> NDArray:
    """
    Solve Qp = p and sum p = 1.0

    Return p
    """

    n_windows, _n2 = Qmatrix.shape
    assert n_windows == _n2
    A = Qmatrix - np.eye(n_windows)
    A[0, :] = 1.0
    rhs = np.zeros(n_windows)
    rhs[0] = 1.0
    try:
        pj = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        pj = np.linalg.lstsq(A, rhs, rcond=None)[0]
    pj = np.maximum(pj, np.finfo(float).eps)
    pj /= np.sum(pj)
    return pj


class PerReplicaIncrement:

    def __init__(self, num_rungs: int, min_rung_index: int):
        self._num_rungs: int = num_rungs
        self._min_rung_index: int = min_rung_index

        self.current_count: int = 0
        self.current_rung_count: NDArray = np.zeros(num_rungs, dtype=int)
        self.current_energies: NDArray = np.zeros(num_rungs, dtype=float)
        self.current_energies_left_right: list = [None, None]

    def __getstate__(self):
        return {
            "num_rungs": self._num_rungs,
            "min_rung_index": self._min_rung_index,
        }

    def __setstate__(self, state):
        num_rungs = state["num_rungs"]
        min_rung_index = state["min_rung_index"]
        self.__init__(num_rungs, min_rung_index)

    def clear(self):
        self.current_count = 0
        self.current_rung_count.fill(0)
        self.current_energies.fill(0.0)
        self.current_energies_left_right = [None, None]

    def compute_energy_derivatives(self) -> NDArray:
        energies = self.current_energies
        el, er = self.current_energies_left_right
        num_rungs = len(energies)
        assert num_rungs > 1
        deriv = np.zeros(num_rungs, dtype=float)
        if el is None:
            deriv[0] = energies[1] - energies[0]
        else:
            deriv[0] = (energies[1] - el) / 2
        deriv[1:num_rungs - 1] = (energies[2:num_rungs] - energies[0:num_rungs - 2]) / 2
        if er is None:
            deriv[num_rungs - 1] = energies[num_rungs - 1] - energies[num_rungs - 2]
        else:
            deriv[num_rungs - 1] = (er - energies[num_rungs - 2]) / 2
        return deriv


class PerEpochVariables:

    def __init__(self, num_rungs: int):
        self.cume_count: int = 0

        self.cume_rung_count: int = 0  # special counter for tilts
        self.cume_NTilt: NDArray = np.zeros(num_rungs, dtype=float)

        self.cume_log_NZ: NDArray = np.full(num_rungs, -np.inf, dtype=float)

        self.expo_cume_log_NZmu1: NDArray = np.full(num_rungs, -np.inf, dtype=float)
        self.sign_cume_log_NZmu1: NDArray = np.full(num_rungs, 0.0, dtype=float)
        self.cume_log_NZmu2: NDArray = np.full(num_rungs, -np.inf, dtype=float)
