# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Run identity, fail-closed resume and extension regression tests."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from felis.configs import GKTss
from felis.configs import GlobalKeys
from felis.protocols.tss.mp_replica import MultiProcessReplica
from felis.protocols.tss.mp_simulations import MultiProcessSimulations
from felis.protocols.tss.run_metadata import build_run_metadata
from felis.protocols.tss.run_metadata import get_target_temperature
from felis.protocols.tss.run_metadata import validate_resume_metadata
from felis.protocols.tss.tss_db import RungStateStore


@pytest.fixture(name="gk")
def run_config(tmp_path):
    config = GlobalKeys()
    config.dir.trj = str(tmp_path)
    config.filename.stem = "test"
    for name in ("sys", "crd", "monomer", "atom_ids"):
        path = tmp_path / f"{name}.{'top' if name == 'sys' else 'dat'}"
        path.write_text("; input\n")
        setattr(config.filename, name, str(path))
    # Keep mutation baselines independent of production defaults.
    config.integrator.npt = 0
    config.integrator.dt_ps = 0.002
    config.integrator.constraint_tol = 1e-8
    config.integrator.hmr = None
    config.integrator.nstep_per_snapshot = 2500
    config.openmm.checkpoint_interval = 125000
    config.integrator.nsnapshots = 100
    config.integrator.targetT_K = 310.0
    config.tss = GKTss(windows=[[0, 1], [1, 2]], nreplicas=2)
    config.ab.lambda_schedules = {key: [0.0, 0.5, 1.0] for key in config.ab.lambda_schedules}
    return config


def _set_config(config, path, value):
    section, key = path.split(".")
    setattr(getattr(config, section), key, value)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("integrator.targetT_K", 298.15),
        ("integrator.targetP_bar", 2.0),
        ("integrator.npt", 1),
        ("integrator.npt_mc_freq", 100),
        ("integrator.dt_ps", 0.004),
        ("integrator.constraint_tol", 1e-6),
        ("integrator.friction_1_ps", 1.0),
        ("integrator.hmr", 3.0),
        ("integrator.name", "BrownianIntegrator"),
        ("integrator.nstep_per_snapshot", 1000),
        ("tss.windows", [[1, 2], [0, 1]]),
        ("tss.nreplicas", 3),
        ("tss.visit_control_eta", 0.0),
        ("tss.coordinate_invariant", 0),
        ("tss.forget_ratio_alpha", 0.1),
        ("tss.regularization_gamma", 0.1),
        ("tss.regularization_pi", 0.1),
        ("tss.nepochs", 8),
        ("ab.ligatoms", [0, 1]),
        ("ab.reslam", 0.5),
        ("posres.k_kcal", 40.0),
        ("boresch.k_r_a_dih_kcal", [1.0, 2.0, 3.0]),
        ("openmm.precision", "double"),
        ("openmm.checkpoint_interval", 100000),
    ],
)
def test_changed_config_is_incompatible(gk, field, value):
    section, key = field.split(".")
    assert getattr(getattr(gk, section), key) != value, f"{field} mutation must change the fixture value"
    saved = build_run_metadata(gk)
    _set_config(gk, field, value)

    with pytest.raises(RuntimeError, match=field):
        validate_resume_metadata(saved, gk, 20)


def test_same_size_lambda_change_is_incompatible(gk):
    saved = build_run_metadata(gk)
    gk.ab.lambda_schedules["lambdaA_charge"][1] = 0.25
    with pytest.raises(RuntimeError, match="ab.lambda_schedules.lambdaA_charge"):
        validate_resume_metadata(saved, gk, 20)


@pytest.mark.parametrize("name", ["sys", "crd", "monomer", "atom_ids"])
def test_input_contents_not_just_paths_are_checked(gk, name):
    saved = build_run_metadata(gk)
    Path(getattr(gk.filename, name)).write_text("; changed\n")
    with pytest.raises(RuntimeError, match=f"input_sha256.{name}"):
        validate_resume_metadata(saved, gk, 20)


def test_nested_topology_include_is_checked(gk, tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    Path(gk.filename.sys).write_text('#include "nested/outer.itp"\n')
    (nested / "outer.itp").write_text('#include "inner.itp"\n')
    included = nested / "inner.itp"
    included.write_text("; original force field\n")
    saved = build_run_metadata(gk)
    included.write_text("; changed force field\n")
    with pytest.raises(RuntimeError, match="input_sha256.sys"):
        validate_resume_metadata(saved, gk, 20)


def test_topology_uses_builder_include_order_and_conditionals(gk, tmp_path, monkeypatch):
    nested = tmp_path / "nested"
    nested.mkdir()
    gmxdata = tmp_path / "gmxdata"
    (gmxdata / "top").mkdir(parents=True)
    monkeypatch.setenv("GMXDATA", str(gmxdata))
    Path(gk.filename.sys).write_text('#include "nested/outer.itp"\n')
    (nested / "outer.itp").write_text('#ifdef FLEXIBLE\n#include "inner.itp"\n'
                                      '#else\n#include "missing.itp"\n#endif\n')
    # The global include directory precedes the containing file's directory.
    global_include = gmxdata / "top" / "inner.itp"
    local_include = nested / "inner.itp"
    global_include.write_text("; selected\n")
    local_include.write_text("; shadowed\n")
    saved = build_run_metadata(gk)
    local_include.write_text("; still shadowed\n")
    assert validate_resume_metadata(saved, gk, 20) == saved
    global_include.write_text("; changed selected file\n")
    with pytest.raises(RuntimeError, match="input_sha256.sys"):
        validate_resume_metadata(saved, gk, 20)


def test_missing_input_fails_closed(gk, tmp_path):
    saved = build_run_metadata(gk)
    gk.filename.crd = str(tmp_path / "missing.gro")
    with pytest.raises(FileNotFoundError):
        validate_resume_metadata(saved, gk, 20)


def test_default_seed_and_output_location_do_not_prevent_resume(gk, tmp_path):
    saved = build_run_metadata(gk)
    gk.integrator.randomseed += 1
    gk.dir.trj = str(tmp_path / "new_trj")
    gk.filename.stem = "new_stem"
    assert validate_resume_metadata(saved, gk, 20) == saved


def test_extensions_preserve_original_warmup_and_saved_metadata(gk):
    saved = build_run_metadata(gk)
    gk.integrator.nsnapshots = 1000
    extended = validate_resume_metadata(saved, gk, 20)
    assert saved["requested_updates"] == 100
    assert extended["requested_updates"] == 1000
    assert extended["warmup_updates"] == 5
    gk.integrator.nsnapshots = 2000
    assert validate_resume_metadata(extended, gk, 1000)["warmup_updates"] == 5


@pytest.mark.parametrize("requested_updates", [10, 50])
def test_shortened_run_is_rejected(gk, requested_updates):
    saved = build_run_metadata(gk)
    gk.integrator.nsnapshots = requested_updates
    with pytest.raises(RuntimeError, match="only extensions"):
        validate_resume_metadata(saved, gk, 20)


@pytest.mark.parametrize("metadata", [None, {}, {"version": 999}])
def test_missing_or_unknown_metadata_is_rejected(gk, metadata):
    with pytest.raises(RuntimeError, match="run metadata"):
        validate_resume_metadata(metadata, gk, 20)


def test_incomplete_compatibility_record_is_rejected(gk):
    saved = build_run_metadata(gk)
    del saved["compatibility"]["ab"]
    with pytest.raises(RuntimeError, match="ab: missing"):
        validate_resume_metadata(saved, gk, 20)


def _make_saved_run(gk, monkeypatch):

    def fake_init(self, config, **_kwargs):
        self.gk = config
        self.tssipt = config.tss

    monkeypatch.setattr(MultiProcessSimulations, "init_by_gk", fake_init)
    simulation = MultiProcessSimulations(gk)
    simulation.n_completed_updates = 20
    path = RungStateStore.rung_state_path(gk.dir.trj, gk.filename.stem)
    store = RungStateStore(path)
    try:
        store.append_update(20, {0: (0, 0), 1: (1, 2)}, 2)
        store.flush(20, simulation.__getstate__())
        # Uncommitted generation: a failed compatibility check must not delete it.
        store.append_update(21, {0: (0, 1), 1: (1, 2)}, 2)
        store.append_metrics(21, {"reported_df_kt": 1.0})
        store.flush()
    finally:
        store.close()
    for replica_id in range(2):
        checkpoint = MultiProcessReplica.checkpoint_path(gk.dir.trj, gk.filename.stem, replica_id, 20)
        MultiProcessReplica.serialize(checkpoint, 20, np.zeros((3, 3)), np.zeros((1, 3)), np.zeros((1, 3)))
    return path


@pytest.mark.parametrize("change", ["temperature", "lambda", "windows", "replicas", "legacy", "version"])
def test_resume_refuses_before_cleanup_or_startup(gk, monkeypatch, change):
    path = _make_saved_run(gk, monkeypatch)
    if change in ("legacy", "version"):
        store = RungStateStore(path)
        try:
            update_id, state = store.load_latest_tss_state()
            if change == "legacy":
                del state["run_metadata"]
            else:
                state["run_metadata"]["version"] = 999
            store.flush(update_id, state)
        finally:
            store.close()
    elif change == "temperature":
        gk.integrator.targetT_K = 298.15
    elif change == "lambda":
        gk.ab.lambda_schedules["lambdaA_charge"][1] = 0.25
    elif change == "windows":
        gk.tss.windows.reverse()
    else:
        gk.tss.nreplicas = 3
    original = path.read_bytes()

    def unexpected(*_args, **_kwargs):
        pytest.fail("Must validate run metadata before cleanup, restore or startup")

    monkeypatch.setattr(RungStateStore, "delete_after", unexpected)
    monkeypatch.setattr(MultiProcessSimulations, "from_state", unexpected)
    monkeypatch.setattr(MultiProcessSimulations, "init_by_gk", unexpected)
    with pytest.raises(RuntimeError, match="run metadata|Incompatible TSS"):
        MultiProcessSimulations.from_global_keys(gk)
    assert path.read_bytes() == original


def test_resume_extension_roundtrip(gk, monkeypatch):
    path = _make_saved_run(gk, monkeypatch)
    _, old_state = RungStateStore.read_latest_tss_state(path)
    gk.integrator.nsnapshots = 1000
    restored = MultiProcessSimulations.from_global_keys(gk)
    assert restored.n_completed_updates == 20
    assert restored.run_metadata["warmup_updates"] == 5
    assert restored.run_metadata["requested_updates"] == 1000
    assert restored.epoch.__dict__.keys() == old_state["epoch"].__dict__.keys()
    np.testing.assert_array_equal(restored.epoch._precomputed_tau, old_state["epoch"]._precomputed_tau)
    assert RungStateStore.read_rung_counts(path, 21) == {0: 1, 2: 1}
    assert RungStateStore.read_metrics(path, 21) == []

    store = RungStateStore(path)
    try:
        store.flush(20, restored.__getstate__())
    finally:
        store.close()
    again = MultiProcessSimulations.from_global_keys(gk)
    assert again.run_metadata == restored.run_metadata


def test_run_extension_does_not_reenter_warmup(gk, monkeypatch):
    _make_saved_run(gk, monkeypatch)
    gk.integrator.nsnapshots = 1000
    restored = MultiProcessSimulations.from_global_keys(gk)
    restored.worker_pool = SimpleNamespace(
        exec_warmup=lambda: None,
        submit_run=lambda **_kwargs: [],
        terminate=lambda: None,
    )
    restored.epoch = SimpleNamespace(need_update=lambda _update: False)
    observed = []

    def observe_warmup(in_warmup, _results):
        observed.append(in_warmup)
        raise KeyboardInterrupt

    monkeypatch.setattr(restored, "propose_new_rung_for_all_replicas", observe_warmup)
    with pytest.raises(KeyboardInterrupt):
        restored.run()
    assert observed == [False]


def test_checkpoint_metadata_is_a_snapshot(gk, monkeypatch):
    path = _make_saved_run(gk, monkeypatch)
    _, state = RungStateStore.read_latest_tss_state(path)
    restored = MultiProcessSimulations.from_state(state)
    snapshot = restored.__getstate__()
    expected = deepcopy(snapshot["run_metadata"])
    restored.run_metadata["compatibility"]["integrator"]["targetT_K"] = 280.0
    assert snapshot["run_metadata"] == expected
    assert state["run_metadata"] == expected


@pytest.mark.parametrize("temperature", [None, 0, -10, float("nan"), float("inf"), True])
def test_invalid_stored_temperature_is_rejected(gk, temperature):
    metadata = build_run_metadata(gk)
    metadata["compatibility"]["integrator"]["targetT_K"] = temperature
    with pytest.raises(RuntimeError, match="temperature"):
        get_target_temperature(metadata)


def test_temperature_override_can_only_confirm_recorded_value(gk):
    metadata = build_run_metadata(gk)
    assert get_target_temperature(metadata) == 310.0
    assert get_target_temperature(metadata, 310.0) == 310.0
    with pytest.raises(ValueError, match="temperature conflicts"):
        get_target_temperature(metadata, 298.15)


def test_direct_tss_run_rejects_relocation_mc_before_startup(gk, monkeypatch):
    gk.relocation_mc.enable = True

    def unexpected(*_args, **_kwargs):
        pytest.fail("Unsupported RelocationMC must not reach worker or system initialization")

    monkeypatch.setattr(MultiProcessSimulations, "init_by_gk", unexpected)
    with pytest.raises(ValueError, match="TSS does not support RelocationMC"):
        MultiProcessSimulations(gk)


def test_tss_resume_rejects_relocation_mc_before_cleanup(gk, monkeypatch):
    path = _make_saved_run(gk, monkeypatch)
    original = path.read_bytes()
    gk.relocation_mc.enable = True

    def unexpected(*_args, **_kwargs):
        pytest.fail("Unsupported RelocationMC must not clean the database or start workers")

    monkeypatch.setattr(RungStateStore, "delete_after", unexpected)
    monkeypatch.setattr(MultiProcessSimulations, "init_by_gk", unexpected)
    with pytest.raises(ValueError, match="TSS does not support RelocationMC"):
        MultiProcessSimulations.from_global_keys(gk)
    assert path.read_bytes() == original


@pytest.mark.parametrize("resume", [False, True])
def test_resume_flag_controls_existing_checkpoint(gk, monkeypatch, resume):
    path = _make_saved_run(gk, monkeypatch)
    original = path.read_bytes()
    gk.openmm.resume = resume
    if resume:
        restored = MultiProcessSimulations.from_global_keys(gk)
        assert restored.n_completed_updates == 20
    else:
        with pytest.raises(RuntimeError, match="resume=False"):
            MultiProcessSimulations.from_global_keys(gk)
        assert path.read_bytes() == original


def test_cli_analysis_reads_real_checkpoint_and_preserves_units(gk, monkeypatch, tmp_path):
    """Exercise pickle restoration and the real CLI, not a mocked controller."""
    path = _make_saved_run(gk, monkeypatch)
    store = RungStateStore(path)
    try:
        store.append_metrics(19, {"reported_df_kt": 1.0, "reported_error_kt": 0.25})
        store.append_metrics(20, {"reported_df_kt": 2.0, "reported_error_kt": None})
        store.flush()
    finally:
        store.close()
    before = path.read_bytes()
    _, saved_state = RungStateStore.read_latest_tss_state(path)
    expected_summary = str(MultiProcessSimulations.from_state(saved_state))
    # The completed database must remain analyzable without any sampling files.
    for filename in (gk.filename.sys, gk.filename.crd, gk.filename.monomer, gk.filename.atom_ids):
        Path(filename).unlink()
    for replica_id in range(gk.tss.nreplicas):
        MultiProcessReplica.checkpoint_path(gk.dir.trj, gk.filename.stem, replica_id, 20).unlink()
    outdir = tmp_path / "analysis"
    result_path = outdir / "sysA_free_energy.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "felis.app.stats.tss",
            "--trj",
            gk.dir.trj,
            "--stem",
            gk.filename.stem,
            "--outdir",
            str(outdir),
            "--result-json",
            str(result_path),
        ],
        cwd=Path(__file__).resolve().parents[4],
        env={
            **os.environ, "MPLBACKEND": "Agg"
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    kbt = 0.00831446261815324 * 310.0
    assert json.loads(result_path.read_text()) == {"Delta_f": 2.0 * kbt, "dDelta_f": 0.25 * kbt}
    assert (outdir / "test.tss.txt").read_text() == expected_summary
    assert (outdir / "test.rung_count.png").is_file()
    assert (outdir / "test.df.png").is_file()
    assert path.read_bytes() == before
