# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

from dataclasses import dataclass


@dataclass
class GKTss:
    windows: list[list[int]] = None
    visit_control_eta: float = 2.0
    coordinate_invariant: int = 1
    forget_ratio_alpha: float = 0.19
    regularization_gamma: float = 0.01
    regularization_pi: float = 0.001
    nepochs: int = 16

    nworkers: int = 1
    nreplicas: int = 1

    # inferred
    K: int = None
    J: int = None
    wink: list[list[int]] = None
    rung_volumes: list[float] = None

    def __post_init__(self):
        if self.windows is None:
            self.windows = [[0, 1]]
        if not isinstance(self.windows, (list, tuple)):
            raise ValueError("windows must be a sequence of windows")
        if not self.windows:
            raise ValueError("windows must contain at least one window")

        validated_windows = []
        for iw, window in enumerate(self.windows):
            if not isinstance(window, (list, tuple)):
                raise ValueError(f"window {iw} must be a sequence of rungs")
            if not window:
                raise ValueError(f"window {iw} must not be empty")
            if len(window) < 2:
                raise ValueError(f"window {iw} must contain at least two rungs")
            if any(not isinstance(rung, int) or isinstance(rung, bool) for rung in window):
                raise ValueError(f"window {iw} rungs must be integers")
            if len(set(window)) != len(window):
                raise ValueError(f"window {iw} must not contain duplicate rungs")

            sorted_window = sorted(window)
            if any(right != left + 1 for left, right in zip(sorted_window, sorted_window[1:])):
                raise ValueError(f"window {iw} rungs must be strictly consecutive after sorting")
            validated_windows.append(sorted_window)
        self.windows = validated_windows

        rung_list = [idx for window in self.windows for idx in window]
        rung_set = set(rung_list)
        rung_count = len(rung_set)
        if rung_set != set(range(rung_count)):
            raise ValueError("global rungs must cover every integer starting at 0")
        self.K = rung_count
        self.J = len(self.windows)

        self.wink = list([] for _ in range(rung_count))
        for iw, window in enumerate(self.windows):
            for ik in window:
                self.wink[ik].append(iw)
        for ik, window_indices in enumerate(self.wink):
            if not window_indices:
                raise ValueError(f"global rung {ik} must belong to at least one window")
            window_indices.sort()

        self.rung_volumes = [1.0 for _ in range(self.K)]
        self.rung_volumes[0] = 0.5
        self.rung_volumes[self.K - 1] = 0.5

        if self.nworkers <= 0:
            raise ValueError("nworkers must be greater than 0")
        if self.forget_ratio_alpha < 0 or self.forget_ratio_alpha >= 1:
            raise ValueError("forget_ratio_alpha must be in the range [0,1)")
        if self.nworkers > self.nreplicas:
            raise ValueError("nworkers must be less than or equal to nreplicas")
