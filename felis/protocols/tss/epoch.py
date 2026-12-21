# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import numpy as np
from numpy.typing import NDArray


class Epoch:

    def __init__(self, nepochs: int, forget_ratio: float, t_base: int):
        self._n_epochs: int = nepochs
        assert forget_ratio >= 0.0 and forget_ratio <= 1.0
        self._alpha: float = forget_ratio
        self._t_base: int = t_base
        assert t_base in (0, 1)

        self._phi = 2.0 if forget_ratio == 0 else forget_ratio**(-1.0 / nepochs)
        self._precomputed_tau: NDArray = np.zeros(nepochs, dtype=int)

        self._t_max: int = 0
        self._current_last_index: int = -1
        if forget_ratio == 0:
            self._precomputed_tau[0] = np.iinfo(self._precomputed_tau.dtype).max
            self._t_max = self._precomputed_tau[0]
            self._current_last_index = 0

    def __repr__(self) -> str:
        s = ""
        s = s + f"  Epoch nep: {self._n_epochs} base: {self._t_base}\n"
        s = s + f"    alpha: {self._alpha} phi: {self._phi}\n"
        s = s + f"    t_max: {self._t_max}\n"
        return s

    @property
    def overflowed(self) -> bool:
        return self._current_last_index >= self._n_epochs

    @property
    def nepochs(self) -> int:
        return self._n_epochs

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def phi(self) -> float:
        return self._phi

    @property
    def t_max(self) -> int:
        return self._t_max + self._t_base - 1

    def need_update(self, current_t: int) -> bool:
        return current_t > self.t_max

    def update_tau(self, s: float):
        s = s + 1 - self._t_base
        last_index = min(self._current_last_index, self._n_epochs - 1)
        last_value = self._precomputed_tau[last_index]
        if s <= last_value:
            return
        next_value = int(np.ceil(self._phi * last_value))
        next_value = max(1, next_value)
        last_index += 1
        self._current_last_index = last_index
        self._t_max = next_value
        if self.overflowed:
            self._precomputed_tau[0:-1] = self._precomputed_tau[1:]
            self._precomputed_tau[-1] = next_value
        else:
            self._precomputed_tau[last_index] = next_value

    def n(self, s: float):
        s = s + 1 - self._t_base
        for idx in range(self._n_epochs):
            if s <= self._precomputed_tau[idx]:
                return idx
        return self._n_epochs
