# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import numpy as np
import pytest

from felis.configs import GlobalKeys
from felis.protocols.stats.tss_analysis import _final_reported_result
from felis.protocols.stats.tss_analysis import _plot_dF_plot
from felis.protocols.stats.tss_analysis import analyze_tss
from felis.protocols.stats.tss_analysis import read_tss_results
from felis.protocols.tss.epoch import Epoch
from felis.protocols.tss.estimator import GlobalEstimator
from felis.protocols.tss.estimator import WindowEstimator
from felis.protocols.tss.run_metadata import build_run_metadata
from felis.protocols.tss.tss_db import RungStateStore


def _write_analysis_database(tmp_path, target_temperature_k=310.0, *, metadata_change=None, stem="test"):
    gk = GlobalKeys()
    gk.integrator.targetT_K = target_temperature_k
    gk.integrator.nsnapshots = 100
    tss = gk.tss
    epoch = Epoch(nepochs=tss.nepochs, forget_ratio=tss.forget_ratio_alpha, t_base=0)
    estimators = [
        WindowEstimator(
            window=window,
            rung_volumes=tss.rung_volumes,
            nreplicas=tss.nreplicas,
            regularization_gamma=tss.regularization_gamma,
            coordinate_invariant=bool(tss.coordinate_invariant),
            nepochs=tss.nepochs,
        ) for window in tss.windows
    ]
    state = {
        "n_completed_updates":
            2,
        "warmup_adjusted_elapsed_second":
            1.25,
        "epoch":
            epoch,
        "window_estimators":
            estimators,
        "global_estimator":
            GlobalEstimator(
                windows=tss.windows,
                wink=tss.wink,
                visit_control_eta=tss.visit_control_eta,
                regularization_pi=tss.regularization_pi,
                window_estimators=estimators,
            ),
        "run_metadata":
            build_run_metadata(gk),
    }
    if metadata_change is not None:
        metadata_change(state)
    db_path = RungStateStore.rung_state_path(tmp_path, stem)
    store = RungStateStore(db_path)
    try:
        for update_id in (1, 2):
            store.append_update(update_id, {0: (0, update_id - 1)}, 1)
            store.append_metrics(update_id, {
                "reported_df_kt": float(update_id),
                "reported_error_kt": 0.25,
            })
        store.flush(2, state)
    finally:
        store.close()
    return db_path


@pytest.mark.parametrize("temperature", [285.0, 310.0])
@pytest.mark.parametrize("explicit_override", [False, True])
def test_analysis_uses_recorded_temperature(tmp_path, monkeypatch, temperature, explicit_override):
    db_path = _write_analysis_database(tmp_path, temperature)
    before = db_path.read_bytes()
    outdir = tmp_path / "analysis"
    monkeypatch.setattr("matplotlib.pyplot.savefig", lambda *_args, **_kwargs: None)

    results = analyze_tss(
        tmp_path,
        "test",
        outdir,
        target_temperature_k=temperature if explicit_override else None,
        result_json=outdir / "sysA_free_energy.json",
    )
    assert results.completed_updates == 2
    assert results.target_temperature_k == temperature
    assert "WindowEstimator 0" in results.summary
    assert "GlobalEstimator" in results.summary
    assert "n_completed_updates: 2" in results.summary
    assert "Elapsed: 0:00:01.250000" in results.summary
    assert "Epoch nep: 16 base: 0" in results.summary

    result = json.loads((outdir / "sysA_free_energy.json").read_text())
    kbt_kj_mol = 0.00831446261815324 * temperature
    assert result == {"Delta_f": 2.0 * kbt_kj_mol, "dDelta_f": 0.25 * kbt_kj_mol}
    assert json.loads((outdir / "test.rung_count.json").read_text()) == {"0": 1, "1": 1}
    assert (outdir / "test.tss.txt").is_file()
    assert db_path.read_bytes() == before


@pytest.mark.parametrize("override", [298.15, 0.0, np.nan, np.inf])
def test_analysis_rejects_conflicting_or_invalid_temperature_override(tmp_path, override):
    db_path = _write_analysis_database(tmp_path)
    before = db_path.read_bytes()
    outdir = tmp_path / "analysis"
    with pytest.raises(ValueError, match="temperature"):
        analyze_tss(tmp_path, "test", outdir, target_temperature_k=override)

    assert not outdir.exists()
    assert db_path.read_bytes() == before


@pytest.mark.parametrize("metadata_change", [
    lambda state: state.pop("run_metadata"),
    lambda state: state["run_metadata"].update(version=999),
])
def test_analysis_rejects_missing_or_unsupported_metadata(tmp_path, metadata_change):
    db_path = _write_analysis_database(tmp_path, metadata_change=metadata_change)
    before = db_path.read_bytes()
    outdir = tmp_path / "analysis"
    with pytest.raises(RuntimeError):
        analyze_tss(tmp_path, "test", outdir, target_temperature_k=310.0)

    assert not outdir.exists()
    assert db_path.read_bytes() == before


def test_analysis_does_not_create_missing_database(tmp_path):
    outdir = tmp_path / "analysis"
    with pytest.raises(FileNotFoundError):
        analyze_tss(tmp_path, "test", outdir)

    assert not RungStateStore.rung_state_path(tmp_path, "test").exists()
    assert not outdir.exists()


def test_final_reported_result_matches_legacy_json_schema():
    result = _final_reported_result([
        {
            "update_id": 1,
            "reported_df_kt": 1.0,
            "reported_error_kt": 0.25,
            "visit_control_df_kt": None,
        },
        {
            "update_id": 2,
            "reported_df_kt": 2.0,
            "reported_error_kt": np.inf,
            "visit_control_df_kt": 0.1,
        },
    ], 310.0)

    kbt_kj_mol = 0.00831446261815324 * 310.0
    assert result == {
        "Delta_f": 2.0 * kbt_kj_mol,
        "dDelta_f": 0.25 * kbt_kj_mol,
    }


def test_plot_df_uses_previous_finite_error(tmp_path, monkeypatch):
    captured = {}

    def fake_fill_between(x, lower, upper, **_kwargs):
        captured["x"] = np.asarray(x)
        captured["lower"] = np.asarray(lower)
        captured["upper"] = np.asarray(upper)

    monkeypatch.setattr("matplotlib.pyplot.fill_between", fake_fill_between)
    monkeypatch.setattr("matplotlib.pyplot.savefig", lambda *_args, **_kwargs: None)

    _plot_dF_plot(
        [
            {
                "update_id": 1,
                "reported_df_kt": 1.0,
                "reported_error_kt": None,
                "visit_control_df_kt": None,
            },
            {
                "update_id": 2,
                "reported_df_kt": 2.0,
                "reported_error_kt": 0.5,
                "visit_control_df_kt": 0.1,
            },
            {
                "update_id": 3,
                "reported_df_kt": 3.0,
                "reported_error_kt": np.inf,
                "visit_control_df_kt": 0.2,
            },
            {
                "update_id": 4,
                "reported_df_kt": 4.0,
                "reported_error_kt": np.nan,
                "visit_control_df_kt": 0.3,
            },
        ],
        tmp_path / "df.png",
        310.0,
    )

    conversion = 0.00831446261815324 * 310.0 / 4.184
    np.testing.assert_array_equal(captured["x"], [2, 3, 4])
    np.testing.assert_allclose(captured["lower"], np.array([1.5, 2.5, 3.5]) * conversion)
    np.testing.assert_allclose(captured["upper"], np.array([2.5, 3.5, 4.5]) * conversion)


def test_reader_only_includes_committed_updates(tmp_path):
    path = _write_analysis_database(tmp_path)
    store = RungStateStore(path)
    try:
        store.append_update(3, {0: (0, 1)}, 1)
        store.append_metrics(3, {"reported_df_kt": 999.0, "reported_error_kt": 9.0})
        store.flush()
    finally:
        store.close()
    before = path.read_bytes()
    results = read_tss_results(tmp_path, "test")
    assert results.completed_updates == 2
    assert results.rung_counts == {0: 1, 1: 1}
    assert [row["update_id"] for row in results.metrics] == [1, 2]
    assert path.read_bytes() == before


def test_analysis_rejects_checkpoint_update_mismatch(tmp_path):
    path = _write_analysis_database(tmp_path, metadata_change=lambda state: state.update(n_completed_updates=3))
    before = path.read_bytes()
    outdir = tmp_path / "analysis"
    with pytest.raises(RuntimeError, match="TSS state update mismatch"):
        analyze_tss(tmp_path, "test", outdir)
    assert not outdir.exists()
    assert path.read_bytes() == before


def test_analysis_requires_a_saved_checkpoint(tmp_path):
    path = RungStateStore.rung_state_path(tmp_path, "test")
    RungStateStore(path).close()
    outdir = tmp_path / "analysis"
    with pytest.raises(RuntimeError, match="No TSS state"):
        analyze_tss(tmp_path, "test", outdir)
    assert not outdir.exists()


def test_all_reader_connections_are_read_only(tmp_path, monkeypatch):
    _write_analysis_database(tmp_path)
    connect = sqlite3.connect
    connections = []

    def readonly_connect(database, **kwargs):
        assert database.endswith("?mode=ro")
        assert kwargs.get("uri") is True
        connections.append(database)
        return connect(database, **kwargs)

    monkeypatch.setattr("felis.protocols.tss.tss_db.sqlite3.connect", readonly_connect)
    read_tss_results(tmp_path, "test")
    assert len(connections) == 3


@pytest.mark.parametrize("field", ["reported_df_kt", "reported_error_kt"])
@pytest.mark.parametrize("invalid", [None, np.nan, np.inf])
def test_final_result_rejects_missing_finite_values(field, invalid):
    row = {"update_id": 1, "reported_df_kt": 1.0, "reported_error_kt": 0.1}
    row[field] = invalid
    with pytest.raises(RuntimeError, match="No finite reported"):
        _final_reported_result([row], 310.0)


@pytest.mark.parametrize(("stem", "temperature", "result_name"), [
    ("a", 285.0, "sysA_free_energy.json"),
    ("b", 310.0, "sysB_free_energy.json"),
])
def test_database_analysis_without_simulation_dependencies(tmp_path, stem, temperature, result_name):
    """Analyze a real estimator pickle while all simulation imports are blocked."""
    path = _write_analysis_database(tmp_path, temperature, stem=stem)
    before = path.read_bytes()
    script = """
import importlib.abc
from pathlib import Path
import runpy
import sys

forbidden = (
    'openmm', 'simtk', 'bytemol', 'propka', 'PerturbNonbondedPlugin',
    'RelocationMCPlugin', 'felis.utils.omm', 'felis.protocols.tss.mp_simulations',
    'felis.protocols.tss.mp_worker', 'felis.protocols.tss.mp_replica',
    'felis.protocols.tss.mp_gpu', 'felis.protocols.abfe', 'felis.protocols.abfe_v2',
)
def is_forbidden(name):
    return any(name == prefix or name.startswith(prefix + '.') for prefix in forbidden)

class BlockSimulationImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        assert not is_forbidden(fullname), 'Unexpected simulation dependency: ' + fullname
        return None

assert not any(is_forbidden(name) for name in sys.modules)
sys.meta_path.insert(0, BlockSimulationImports())
from felis.protocols.stats.tss_analysis import read_tss_results
trj, stem, temperature, result_name = sys.argv[1:]
results = read_tss_results(trj, stem)
assert results.completed_updates == 2
assert results.target_temperature_k == float(temperature)
assert 'WindowEstimator 0' in results.summary
assert 'matplotlib.pyplot' not in sys.modules, 'The reader should not initialize plotting'
outdir = Path(trj) / 'analysis'
sys.argv = ['tss', '--trj', trj, '--stem', stem, '--outdir', str(outdir),
            '--result-json', str(outdir / result_name)]
runpy.run_module('felis.app.stats.tss', run_name='__main__')
assert not any(is_forbidden(name) for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), stem,
         str(temperature), result_name],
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
    outdir = tmp_path / "analysis"
    kbt = 0.00831446261815324 * temperature
    assert json.loads((outdir / result_name).read_text()) == {"Delta_f": 2.0 * kbt, "dDelta_f": 0.25 * kbt}
    assert (outdir / f"{stem}.df.png").read_bytes().startswith(b"\x89PNG")
    assert (outdir / f"{stem}.rung_count.png").read_bytes().startswith(b"\x89PNG")
    summary = (outdir / f"{stem}.tss.txt").read_text()
    assert result.stdout == summary + "\n"
    assert path.read_bytes() == before
