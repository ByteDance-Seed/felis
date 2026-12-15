# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Pytest configuration for PerturbNonbondedPlugin Python regression tests."""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "cuda: tests requiring the CUDA platform and a GPU (executed in GPU gate).",
    )
