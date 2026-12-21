# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

from pathlib import Path
import sqlite3
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from felis.configs import GKTss
from felis.configs import GlobalKeys
from felis.protocols.tss.epoch import Epoch
from felis.protocols.tss.estimator_global import GlobalEstimator
from felis.protocols.tss.estimator_per_window import WindowEstimator
from felis.protocols.tss.mp_replica import MultiProcessReplica
from felis.protocols.tss.mp_simulations import MultiProcessSimulations
from felis.protocols.tss.run_metadata import build_run_metadata
from felis.protocols.tss.tss_db import RungStateStore


def test_rung_state_roundtrip_and_counts(tmp_path):
    path = tmp_path / "test.rung.sqlite"
    store = RungStateStore(path, reset=True)
    try:
        store.append_update(1, {0: (0, 0), 1: (1, 2)}, 2)
        store.append_update(2, {0: (0, 1), 1: (1, 2)}, 2)
        store.flush()

        assert store.load_update(2, 2) == {0: (0, 1), 1: (1, 2)}
    finally:
        store.close()

    assert RungStateStore.read_rung_counts(path, 2) == {0: 1, 1: 1, 2: 2}


def test_tss_state_commits_with_rung_rows(tmp_path):
    path = tmp_path / "test.rung.sqlite"
    store = RungStateStore(path, reset=True)
    state = {"n_completed_updates": 1, "payload": [1, 2, 3]}
    try:
        store.append_update(1, {0: (0, 2)}, 1)
        store.flush(1, state)

        assert store.load_update(1, 1) == {0: (0, 2)}
        assert store.load_latest_tss_state() == (1, state)
    finally:
        store.close()


def test_tss_state_roundtrip_preserves_shared_references(tmp_path):
    shared = []
    state = {"window_estimators": shared, "global_window_estimators": shared}
    store = RungStateStore(tmp_path / "test.rung.sqlite", reset=True)
    try:
        store.flush(1, state)
        _, restored = store.load_latest_tss_state()
    finally:
        store.close()

    assert restored["window_estimators"] is restored["global_window_estimators"]


def test_multi_process_simulations_state_roundtrip(tmp_path):
    tss = GKTss(windows=[[0, 1]], nreplicas=1, nworkers=1)
    epoch = Epoch(nepochs=tss.nepochs, forget_ratio=tss.forget_ratio_alpha, t_base=0)
    estimators = [
        WindowEstimator(
            window=tss.windows[0],
            rung_volumes=tss.rung_volumes,
            nreplicas=tss.nreplicas,
            regularization_gamma=tss.regularization_gamma,
            coordinate_invariant=bool(tss.coordinate_invariant),
            nepochs=epoch.nepochs,
        )
    ]
    global_estimator = GlobalEstimator(
        windows=tss.windows,
        wink=tss.wink,
        visit_control_eta=tss.visit_control_eta,
        regularization_pi=tss.regularization_pi,
        window_estimators=estimators,
    )
    simulation = MultiProcessSimulations(
        n_completed_updates=4,
        elapsed_second=3.5,
        epoch=epoch,
        window_estimators=estimators,
        global_estimator=global_estimator,
        run_metadata=build_run_metadata(GlobalKeys()),
    )

    store = RungStateStore(tmp_path / "test.rung.sqlite", reset=True)
    try:
        store.flush(4, simulation.__getstate__())
        update_id, state = store.load_latest_tss_state()
    finally:
        store.close()

    restored = MultiProcessSimulations.from_state(state)
    assert update_id == 4
    assert restored.run_metadata == simulation.run_metadata
    assert restored.n_completed_updates == 4
    assert restored.warmup_adjusted_elapsed_second == 3.5
    assert restored.global_estimator._window_estimators is restored.window_estimators
    assert restored.global_estimator._window_estimators[0] is restored.window_estimators[0]


def test_metrics_preserve_special_values_and_missing(tmp_path):
    path = tmp_path / "test.rung.sqlite"
    store = RungStateStore(path, reset=True)
    try:
        store.append_metrics(1, {
            "reported_df_kt": np.nan,
            "reported_error_kt": None,
            "visit_control_df_kt": np.inf,
        })
        store.append_metrics(2, {
            "reported_df_kt": -np.inf,
            "reported_error_kt": 0.5,
            "visit_control_df_kt": None,
        })
        store.flush()
    finally:
        store.close()

    metrics = RungStateStore.read_metrics(path, 2)
    assert np.isnan(metrics[0]["reported_df_kt"])
    assert metrics[0]["reported_error_kt"] is None
    assert metrics[0]["visit_control_df_kt"] == np.inf
    assert metrics[1] == {
        "update_id": 2,
        "reported_df_kt": -np.inf,
        "reported_error_kt": 0.5,
        "visit_control_df_kt": None,
    }


def test_rung_state_rejects_incomplete_update(tmp_path):
    store = RungStateStore(tmp_path / "test.rung.sqlite", reset=True)
    try:
        with pytest.raises(RuntimeError, match="Incomplete rung state update"):
            store.append_update(1, {0: (0, 0)}, 2)
    finally:
        store.close()


def test_rung_state_update_is_idempotent(tmp_path):
    path = tmp_path / "test.rung.sqlite"
    store = RungStateStore(path, reset=True)
    try:
        store.append_update(1, {0: (0, 0)}, 1)
        store.flush()
        store.append_update(1, {0: (1, 2)}, 1)
        store.flush()
        assert store.load_update(1, 1) == {0: (1, 2)}
    finally:
        store.close()

    conn = sqlite3.connect(str(path))
    try:
        assert conn.execute("SELECT COUNT(*) FROM rung_states").fetchone()[0] == 1
    finally:
        conn.close()


def test_rung_state_delete_after_resume_point(tmp_path):
    store = RungStateStore(tmp_path / "test.rung.sqlite", reset=True)
    try:
        for update_id in range(1, 4):
            store.append_update(update_id, {0: (0, update_id)}, 1)
        store.flush()
        store.delete_after(2)

        assert store.load_update(2, 1) == {0: (0, 2)}
        with pytest.raises(RuntimeError, match="Incomplete rung state"):
            store.load_update(3, 1)
    finally:
        store.close()


def test_replica_checkpoint_roundtrip_requires_matching_update(tmp_path):
    checkpoint = MultiProcessReplica.checkpoint_path(tmp_path, "test", 0, 7)
    box = np.arange(9).reshape(3, 3)
    pos = np.arange(12).reshape(4, 3)
    vel = np.arange(12, 24).reshape(4, 3)

    MultiProcessReplica.serialize(checkpoint, 7, box, pos, vel)

    loaded_box, loaded_pos, loaded_vel = MultiProcessReplica.deserialize(checkpoint, 7)
    np.testing.assert_array_equal(loaded_box, box)
    np.testing.assert_array_equal(loaded_pos, pos)
    np.testing.assert_array_equal(loaded_vel, vel)
    with pytest.raises(RuntimeError, match="checkpoint update mismatch"):
        MultiProcessReplica.deserialize(checkpoint, 6)


def test_uncommitted_checkpoint_generation_is_not_used_for_resume(tmp_path, monkeypatch):
    gk = GlobalKeys()
    gk.dir.trj = str(tmp_path)
    gk.filename.stem = "test"
    gk.tss = GKTss(windows=[[0, 1], [1, 2]], nreplicas=2)
    store = RungStateStore(RungStateStore.rung_state_path(str(tmp_path), "test"), reset=True)
    try:
        store.append_update(1, {0: (0, 0), 1: (0, 1)}, 2)
        store.flush(
            1, {
                "n_completed_updates": 1,
                "warmup_adjusted_elapsed_second": 0.0,
                "epoch": None,
                "window_estimators": None,
                "global_estimator": None,
                "run_metadata": build_run_metadata(gk),
            })
    finally:
        store.close()

    for update_id in (1, 2):
        for replica_id in range(2):
            checkpoint = MultiProcessReplica.checkpoint_path(tmp_path, "test", replica_id, update_id)
            MultiProcessReplica.serialize(checkpoint, update_id, np.zeros((3, 3)), np.zeros((1, 3)), np.zeros((1, 3)))

    restored = SimpleNamespace(n_completed_updates=1)
    captured = {}

    def init_by_gk(_gk, rung_states=None, resume_update_id=None):
        captured["rung_states"] = rung_states
        captured["resume_update_id"] = resume_update_id

    restored.init_by_gk = init_by_gk
    monkeypatch.setattr(MultiProcessSimulations, "from_state", staticmethod(lambda _state: restored))

    result = MultiProcessSimulations.from_global_keys(gk)

    assert result is restored
    assert captured == {
        "rung_states": {
            0: (0, 0),
            1: (0, 1)
        },
        "resume_update_id": 1,
    }
    assert MultiProcessReplica.checkpoint_path(tmp_path, "test", 0, 2).is_file()


def test_delete_checkpoint_generations_keeps_committed_update(tmp_path):
    for update_id in (1, 2):
        for replica_id in range(2):
            MultiProcessReplica.checkpoint_path(tmp_path, "test", replica_id, update_id).write_bytes(b"checkpoint")

    MultiProcessReplica.delete_checkpoint_generations_except(tmp_path, "test", 2)

    assert not MultiProcessReplica.checkpoint_path(tmp_path, "test", 0, 1).exists()
    assert not MultiProcessReplica.checkpoint_path(tmp_path, "test", 1, 1).exists()
    assert MultiProcessReplica.checkpoint_path(tmp_path, "test", 0, 2).is_file()
    assert MultiProcessReplica.checkpoint_path(tmp_path, "test", 1, 2).is_file()


def test_resume_rejects_rung_database_without_tss_state(tmp_path):
    gk = GlobalKeys()
    gk.dir.trj = str(tmp_path)
    gk.filename.stem = "test"
    store = RungStateStore(RungStateStore.rung_state_path(str(tmp_path), "test"), reset=True)
    try:
        store.append_update(1, {0: (0, 0)}, 1)
        store.flush()
    finally:
        store.close()

    with pytest.raises(RuntimeError, match="no TSS state"):
        MultiProcessSimulations.from_global_keys(gk)


def test_resume_requires_all_replica_checkpoints(tmp_path, monkeypatch):
    gk = GlobalKeys()
    gk.dir.trj = str(tmp_path)
    gk.filename.stem = "test"
    gk.tss = GKTss(windows=[[0, 1], [1, 2]], nreplicas=2)
    checkpoint0 = MultiProcessReplica.checkpoint_path(tmp_path, "test", 0, 1)
    checkpoint0.write_bytes(b"checkpoint")

    store = RungStateStore(RungStateStore.rung_state_path(str(tmp_path), "test"), reset=True)
    try:
        store.append_update(1, {0: (0, 0), 1: (1, 2)}, 2)
        store.flush(
            1, {
                "n_completed_updates": 1,
                "warmup_adjusted_elapsed_second": 0.0,
                "epoch": None,
                "window_estimators": None,
                "global_estimator": None,
                "run_metadata": build_run_metadata(gk),
            })
    finally:
        store.close()

    restored = SimpleNamespace(n_completed_updates=1)
    monkeypatch.setattr(MultiProcessSimulations, "from_state", staticmethod(lambda _state: restored))

    with pytest.raises(RuntimeError, match="Missing replica checkpoint files"):
        MultiProcessSimulations.from_global_keys(gk)


def test_fresh_run_rejects_existing_replica_files(tmp_path):
    gk = GlobalKeys()
    gk.dir.trj = str(tmp_path)
    gk.filename.stem = "test"
    (tmp_path / "test.replicackp.000.npz").write_bytes(b"checkpoint")

    with pytest.raises(RuntimeError, match="exist without TSS state"):
        MultiProcessSimulations.from_global_keys(gk)


@pytest.mark.parametrize("suffix", ["replicackp.000.npz", "trj.000.dcd"])
def test_fresh_run_detects_checkpoint_and_trajectory_files(tmp_path, suffix):
    (tmp_path / f"test.{suffix}").write_bytes(b"artifact")

    paths = MultiProcessReplica.existing_state_files(str(tmp_path), "test")

    assert paths == [tmp_path / f"test.{suffix}"]


def test_resume_loads_rung_state_at_database_update(tmp_path, monkeypatch):
    gk = GlobalKeys()
    gk.dir.trj = str(tmp_path)
    gk.filename.stem = "test"
    gk.tss = GKTss(windows=[[0, 1], [1, 2]], nreplicas=2)

    store = RungStateStore(RungStateStore.rung_state_path(str(tmp_path), "test"), reset=True)
    try:
        store.append_update(1, {0: (0, 0), 1: (1, 2)}, 2)
        store.flush(
            1, {
                "n_completed_updates": 1,
                "warmup_adjusted_elapsed_second": 0.0,
                "epoch": None,
                "window_estimators": None,
                "global_estimator": None,
                "run_metadata": build_run_metadata(gk),
            })
    finally:
        store.close()

    for replica_id in range(2):
        MultiProcessReplica.checkpoint_path(tmp_path, "test", replica_id, 1).write_bytes(b"checkpoint")

    restored = SimpleNamespace(n_completed_updates=1)
    captured = {}

    def init_by_gk(restored_gk, rung_states=None, resume_update_id=None):
        captured["gk"] = restored_gk
        captured["rung_states"] = rung_states
        captured["resume_update_id"] = resume_update_id

    restored.init_by_gk = init_by_gk
    monkeypatch.setattr(MultiProcessSimulations, "from_state", staticmethod(lambda _state: restored))

    result = MultiProcessSimulations.from_global_keys(gk)

    assert result is restored
    assert captured == {
        "gk": gk,
        "rung_states": {
            0: (0, 0),
            1: (1, 2)
        },
        "resume_update_id": 1,
    }


def test_read_latest_tss_state_is_read_only(tmp_path):
    path = tmp_path / "saved.rung.sqlite"
    store = RungStateStore(path)
    state = {"run_metadata": build_run_metadata(GlobalKeys())}
    try:
        store.flush(1, state)
    finally:
        store.close()
    original = path.read_bytes()

    assert RungStateStore.read_latest_tss_state(path) == (1, state)
    assert path.read_bytes() == original


def test_read_latest_tss_state_does_not_create_missing_database(tmp_path):
    path = tmp_path / "missing" / "saved.rung.sqlite"
    with pytest.raises(FileNotFoundError):
        RungStateStore.read_latest_tss_state(path)
    assert not path.parent.exists()


def test_saved_controller_state_does_not_import_workers_or_system_builder():
    script = """
import importlib.abc
import sys

blocked = ('openmm', 'bytemol', 'propka', 'felis.utils.omm',
           'felis.protocols.tss.mp_worker', 'felis.protocols.tss.mp_replica')
class BlockRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        assert not any(fullname == name or fullname.startswith(name + '.') for name in blocked), fullname
        return None

sys.meta_path.insert(0, BlockRuntimeImports())
from felis.protocols.tss.mp_simulations import MultiProcessSimulations
restored = MultiProcessSimulations.from_state({
    'n_completed_updates': 1,
    'warmup_adjusted_elapsed_second': 2.0,
    'epoch': object(),
    'window_estimators': [],
    'global_estimator': object(),
})
assert restored.n_completed_updates == 1
assert restored.worker_pool is None
assert restored.gpus == []
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
