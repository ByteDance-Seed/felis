# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Shared step-based checkpoint settings and explicit fresh-run policy."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from felis.app.dyn.tss import mainfunc as cli_mainfunc
from felis.configs import GlobalKeys
from felis.protocols.tss.checkpointing import checkpoint_interval_updates
from felis.protocols.tss.mp_simulations import MultiProcessSimulations
from felis.protocols.tss.run_metadata import build_run_metadata
from felis.protocols.tss.run_metadata import get_target_temperature
from felis.protocols.tss.run_metadata import validate_resume_metadata
from felis.protocols.tss.tss_db import RungStateStore


def _run_config(tmp_path):
    gk = GlobalKeys()
    gk.dir.trj = str(tmp_path)
    gk.filename.stem = "test"
    gk.integrator.nstep_per_snapshot = 2500
    gk.integrator.nsnapshots = 100
    gk.openmm.checkpoint_interval = 125000
    return gk


def test_checkpoint_interval_is_derived_without_changing_config(tmp_path):
    gk = _run_config(tmp_path)
    assert checkpoint_interval_updates(gk.openmm.checkpoint_interval, gk.integrator.nstep_per_snapshot) == 50
    metadata = build_run_metadata(gk)
    assert metadata["version"] == 2
    assert metadata["compatibility"]["openmm"]["checkpoint_interval"] == 125000
    assert gk.openmm.checkpoint_interval == 125000


@pytest.mark.parametrize("source", ["cfg", "tkv"])
def test_direct_cli_resume_false_rejects_existing_run(tmp_path, monkeypatch, source):
    db_path = tmp_path / "test.rung.sqlite"
    db_path.write_bytes(b"existing output")
    cfg_path = tmp_path / "input.json"
    cfg_path.write_text(
        json.dumps({
            "filename": {
                "stem": "test"
            },
            "dir": {
                "trj": str(tmp_path)
            },
            "openmm": {
                "resume": False
            },
        }))
    argv = ["--cfg", str(cfg_path)] if source == "cfg" else [
        "--tkv",
        "s:filename.stem:test",
        f"s:dir.trj:{tmp_path}",
        "i:openmm.resume:0",
    ]

    def unexpected(*_args, **_kwargs):
        pytest.fail("resume=False must fail before database or worker initialization")

    monkeypatch.setattr(RungStateStore, "__init__", unexpected)
    monkeypatch.setattr(MultiProcessSimulations, "init_by_gk", unexpected)
    monkeypatch.setattr("felis.app.dyn.tss.setup_logger", lambda _path: logging.getLogger(__name__))
    with pytest.raises(RuntimeError, match="resume=False"):
        cli_mainfunc(argv, MultiProcessSimulations.from_global_keys, None)
    assert db_path.read_bytes() == b"existing output"


@pytest.mark.parametrize(("checkpoint_steps", "update_steps"), [
    (0, 2500),
    (-1, 2500),
    (125001, 2500),
    (1250, 2500),
    (125000, 0),
    (125000, -1),
    (True, 1),
    (125000, True),
    (125000.0, 2500),
    (125000, 2500.0),
])
def test_invalid_checkpoint_settings_are_rejected(checkpoint_steps, update_steps):
    with pytest.raises(ValueError, match="TSS"):
        checkpoint_interval_updates(checkpoint_steps, update_steps)


@pytest.mark.parametrize("source", ["cfg", "tkv", "override"])
def test_direct_cli_preserves_step_units_and_resume_flag(tmp_path, monkeypatch, source):
    cfg_path = tmp_path / "input.json"
    data = {
        "filename": {
            "stem": "test"
        },
        "dir": {
            "trj": str(tmp_path / "trj")
        },
        "integrator": {
            "nstep_per_snapshot": 2500,
            "nsnapshots": 100
        },
        "openmm": {
            "checkpoint_interval": 125000,
            "resume": False
        },
    }
    overrides = [
        "s:filename.stem:test",
        f"s:dir.trj:{tmp_path / 'trj'}",
        "i:integrator.nstep_per_snapshot:2500",
        "i:integrator.nsnapshots:100",
        "i:openmm.checkpoint_interval:125000",
        "i:openmm.resume:0",
    ]
    if source == "override":
        data["openmm"]["checkpoint_interval"] = 1  # Must be replaced before protocol validation.
        data["openmm"]["resume"] = True
    cfg_path.write_text(json.dumps(data))
    argv = [] if source == "tkv" else ["--cfg", str(cfg_path)]
    if source != "cfg":
        argv.extend(["--tkv", *overrides])
    observed = []

    def fake_setup(self, config, **_kwargs):
        self.gk, self.tssipt = config, config.tss

    def protocol(config):
        simulation = MultiProcessSimulations.from_global_keys(config)
        observed.append(simulation)

    monkeypatch.setattr(MultiProcessSimulations, "init_by_gk", fake_setup)
    monkeypatch.setattr("felis.app.dyn.tss.setup_logger", lambda _path: logging.getLogger(__name__))
    cli_mainfunc(argv, protocol, None)
    assert len(observed) == 1
    simulation = observed[0]
    assert simulation.gk.openmm.checkpoint_interval == 125000
    assert simulation.gk.integrator.nstep_per_snapshot == 2500
    assert not simulation.gk.openmm.resume
    assert simulation.n_completed_updates == 0
    assert simulation.run_metadata["version"] == 2


@pytest.mark.parametrize("source", ["cfg", "tkv"])
@pytest.mark.parametrize(("checkpoint_steps", "update_steps"), [(0, 2500), (125001, 2500), (125000, 0), (1250, 2500)])
def test_direct_cli_rejects_invalid_cadence_before_database_or_workers(
    tmp_path,
    monkeypatch,
    source,
    checkpoint_steps,
    update_steps,
):
    config = {
        "dir": {
            "trj": str(tmp_path)
        },
        "filename": {
            "stem": "test"
        },
        "openmm": {
            "checkpoint_interval": checkpoint_steps
        },
        "integrator": {
            "nstep_per_snapshot": update_steps
        },
    }
    cfg_path = tmp_path / "invalid.json"
    cfg_path.write_text(json.dumps(config))
    if source == "cfg":
        argv = ["--cfg", str(cfg_path)]
    else:
        argv = [
            "--tkv", f"s:dir.trj:{tmp_path}", "s:filename.stem:test",
            f"i:openmm.checkpoint_interval:{checkpoint_steps}", f"i:integrator.nstep_per_snapshot:{update_steps}"
        ]

    def unexpected(*_args, **_kwargs):
        pytest.fail("Invalid cadence must not initialize workers or create the database")

    monkeypatch.setattr(MultiProcessSimulations, "init_by_gk", unexpected)
    monkeypatch.setattr(RungStateStore, "__init__", unexpected)
    monkeypatch.setattr("felis.app.dyn.tss.setup_logger", lambda _path: logging.getLogger(__name__))
    with pytest.raises(ValueError, match="TSS"):
        cli_mainfunc(argv, MultiProcessSimulations.from_global_keys, None)
    assert not (tmp_path / "test.rung.sqlite").exists()


@pytest.mark.parametrize("output", [
    "empty_database",
    "saved_database",
    "test.rung.sqlite",
    "test.rung.sqlite-wal",
    "test.rung.sqlite-shm",
    "test.rung.sqlite-journal",
    "test.replicackp.000.npz",
    "test.replicackp.000.000000050.npz",
    "test.trj.000.dcd",
])
def test_resume_disabled_rejects_existing_outputs_without_modification(tmp_path, monkeypatch, output):
    gk = _run_config(tmp_path)
    gk.openmm.resume = False
    if output in ("empty_database", "saved_database"):
        store = RungStateStore(tmp_path / "test.rung.sqlite")
        try:
            if output == "saved_database":
                store.flush(50, {"n_completed_updates": 50, "run_metadata": build_run_metadata(gk)})
        finally:
            store.close()
    else:
        (tmp_path / output).write_bytes(b"existing output must not be touched")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    def unexpected(*_args, **_kwargs):
        pytest.fail("resume=False must reject before database writes, state restore or worker startup")

    monkeypatch.setattr(RungStateStore, "__init__", unexpected)
    monkeypatch.setattr(MultiProcessSimulations, "from_state", unexpected)
    monkeypatch.setattr(MultiProcessSimulations, "init_by_gk", unexpected)
    with pytest.raises(RuntimeError, match="resume=False"):
        MultiProcessSimulations.from_global_keys(gk)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("resume", [False, True])
def test_fresh_run_is_allowed_and_ignores_other_stems_and_logs(tmp_path, monkeypatch, resume):
    gk = _run_config(tmp_path)
    gk.openmm.resume = resume
    (tmp_path / "other.rung.sqlite").write_bytes(b"other run")
    (tmp_path / "test.tss.log").write_text("current CLI log")

    def fake_setup(self, config, **_kwargs):
        self.gk, self.tssipt = config, config.tss

    monkeypatch.setattr(MultiProcessSimulations, "init_by_gk", fake_setup)
    simulation = MultiProcessSimulations.from_global_keys(gk)
    assert simulation.n_completed_updates == 0
    assert simulation.run_metadata["version"] == 2
    assert (tmp_path / "other.rung.sqlite").read_bytes() == b"other run"
    assert (tmp_path / "test.tss.log").read_text() == "current CLI log"


def test_legacy_update_based_metadata_is_not_reinterpreted(tmp_path):
    gk = _run_config(tmp_path)
    legacy = build_run_metadata(gk)
    legacy["version"] = 1
    legacy["compatibility"]["openmm"]["checkpoint_interval"] = 50
    with pytest.raises(RuntimeError, match="metadata version: 1"):
        validate_resume_metadata(legacy, gk, 50)
    with pytest.raises(RuntimeError, match="metadata version: 1"):
        get_target_temperature(legacy)


@pytest.mark.parametrize(("start", "total", "expected"), [(0, 100, [50, 100]), (0, 105, [50, 100, 105]),
                                                          (50, 100, [100])])
def test_sampling_loop_uses_step_based_checkpoint_cadence(tmp_path, monkeypatch, start, total, expected):
    gk = _run_config(tmp_path)
    gk.integrator.nsnapshots = total
    simulation = MultiProcessSimulations.__new__(MultiProcessSimulations)
    simulation.gk, simulation.tssipt = gk, gk.tss
    simulation.gpus = [object()]
    simulation.n_completed_updates = start
    simulation.warmup_adjusted_elapsed_second = 0.0
    simulation.run_metadata = build_run_metadata(gk)
    simulation.epoch = SimpleNamespace(need_update=lambda _update: False)
    simulation.window_estimators = [
        SimpleNamespace(
            add_count=lambda *_args: None,
            receive_energies=lambda *_args: None,
            update_local_estimates=lambda *_args: None,
        )
    ]
    simulation.global_estimator = SimpleNamespace(update_estimates_with_all_windows=lambda **_kwargs: {
        "reported_df_kt": 1.0,
        "reported_error_kt": 0.1
    },)
    calls = []
    closed = []
    result = SimpleNamespace(replica_id=0, j=0, k=0, e_window=[0.0, 0.0], e_lr=[0.0, 0.0])

    def submit_run(**kwargs):
        calls.append(kwargs)
        return [SimpleNamespace(result=lambda: [result])]

    simulation.worker_pool = SimpleNamespace(
        exec_warmup=lambda: None,
        submit_run=submit_run,
        submit_set_new_rung_window=lambda **_kwargs: [],
        shutdown=lambda: closed.append(True),
    )
    monkeypatch.setattr(simulation, "propose_new_rung_for_all_replicas", lambda _warmup, results: results)
    monkeypatch.setattr(simulation, "propose_new_window_for_all_replicas", lambda results: results)
    monkeypatch.setattr(
        simulation, "__getstate__", lambda: {
            "n_completed_updates": simulation.n_completed_updates,
            "run_metadata": simulation.run_metadata,
        })
    checkpoints = []
    flush = RungStateStore.flush

    def capture_flush(self, update_id=None, tss_state=None):
        checkpoints.append(update_id)
        return flush(self, update_id, tss_state)

    monkeypatch.setattr(RungStateStore, "flush", capture_flush)
    simulation.run()
    assert checkpoints == expected
    assert [call["update_id"] for call in calls if call["write_output"]] == expected
    assert all(call["steps"] == 2500 for call in calls)
    assert simulation.gk.openmm.checkpoint_interval == 125000
    assert closed == [True]
    update_id, state = RungStateStore.read_latest_tss_state(tmp_path / "test.rung.sqlite")
    assert update_id == total
    assert state["run_metadata"]["compatibility"]["openmm"]["checkpoint_interval"] == 125000


def test_worker_passes_md_steps_to_dcd_writer(tmp_path, monkeypatch):
    from felis.protocols.tss.mp_worker import MultiProcessWorker

    gk = _run_config(tmp_path)
    gk.openmm.platform = "Reference"
    context = MagicMock()
    context.getParameters.return_value = {"replica_id": 0.0}
    monkeypatch.setattr("felis.protocols.tss.mp_worker.Context", lambda *_args: context)
    monkeypatch.setattr("felis.utils.omm.omm_integrator.get_integrator", lambda _gk: object())
    intervals = []

    def fake_replica(**kwargs):
        intervals.append(kwargs["dcd_interval"])
        return SimpleNamespace(k=0, omm_box=[None, None, None], omm_pos=None, omm_vel=None)

    monkeypatch.setattr("felis.protocols.tss.mp_worker.MultiProcessReplica", fake_replica)
    MultiProcessWorker(0, gk, object(), object(), None, [None, None, None])
    assert intervals == [125000]
