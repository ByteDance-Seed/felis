# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import random
import subprocess


class CudaMpsHandle:

    def __init__(self, gpu_id: int):
        self.gpu_id: int = gpu_id

        self.CUDA_MPS_PIPE_DIRECTORY: str = None
        self.CUDA_MPS_LOG_DIRECTORY: str = None
        self.CUDA_VISIBLE_DEVICES: str = None
        self._init_env()

        self._init_mps()

    def _init_env(self):
        random_suffix = f"{random.randint(0, 0xFFFFFF):06x}"
        self.CUDA_VISIBLE_DEVICES = f"{self.gpu_id}"
        self.CUDA_MPS_PIPE_DIRECTORY = f"/tmp/cuda_mps_pipe_{self.gpu_id}_{random_suffix}"
        self.CUDA_MPS_LOG_DIRECTORY = f"/tmp/cuda_mps_log_{self.gpu_id}_{random_suffix}"

    def _init_mps(self):
        bash_str = rf"""
            export CUDA_MPS_PIPE_DIRECTORY={self.CUDA_MPS_PIPE_DIRECTORY}
            export CUDA_MPS_LOG_DIRECTORY={self.CUDA_MPS_LOG_DIRECTORY}
            echo quit | nvidia-cuda-mps-control 2>/dev/null || true
            mkdir -p {self.CUDA_MPS_PIPE_DIRECTORY} {self.CUDA_MPS_LOG_DIRECTORY}
            unset CUDA_VISIBLE_DEVICES
            nvidia-cuda-mps-control -d 2>/dev/null || true
        """
        subprocess.run(["bash", "-c", bash_str], check=True)

    def to_dict(self):
        return {
            "gpu_id": self.gpu_id,
            "CUDA_VISIBLE_DEVICES": self.CUDA_VISIBLE_DEVICES,
            "CUDA_MPS_PIPE_DIRECTORY": self.CUDA_MPS_PIPE_DIRECTORY,
            "CUDA_MPS_LOG_DIRECTORY": self.CUDA_MPS_LOG_DIRECTORY,
        }
