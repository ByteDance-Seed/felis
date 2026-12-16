# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import pytest

from felis.app.dyn.tss import _handle_termination_signal
from felis.protocols.tss.mp_worker import MultiProcessWorkerPool


class _FakeProcess:

    def __init__(self):
        self.terminated = False

    def is_alive(self):
        return not self.terminated

    def terminate(self):
        self.terminated = True


class _FakeExecutor:

    def __init__(self, processes):
        self._processes = processes
        self.shutdown_calls = []

    def shutdown(self, *, wait, cancel_futures):
        self.shutdown_calls.append((wait, cancel_futures))


def test_sigterm_uses_keyboard_interrupt_cleanup_path():
    with pytest.raises(KeyboardInterrupt, match="Received signal"):
        _handle_termination_signal(15, None)


def test_worker_pool_terminate_signals_all_processes_before_shutdown():
    process0 = _FakeProcess()
    process1 = _FakeProcess()
    executor0 = _FakeExecutor({10: process0})
    executor1 = _FakeExecutor({11: process1})
    pool = MultiProcessWorkerPool.__new__(MultiProcessWorkerPool)
    pool.executors = [executor0, executor1]

    pool.terminate()

    assert process0.terminated
    assert process1.terminated
    assert executor0.shutdown_calls == [(True, True)]
    assert executor1.shutdown_calls == [(True, True)]


def test_worker_pool_terminate_handles_unstarted_executor():
    executor = _FakeExecutor(None)
    pool = MultiProcessWorkerPool.__new__(MultiProcessWorkerPool)
    pool.executors = [executor]

    pool.terminate()

    assert executor.shutdown_calls == [(True, True)]
