# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Command and workflow contracts at the ABFE/TSS delegation boundary."""

import importlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest

from felis.configs import GlobalKeys
from felis.protocols.abfe.config_types import ABFEInputConfig
from felis.protocols.abfe.config_types import ABStage
from felis.protocols.abfe.config_types import ABStageExecutionBase
from felis.protocols.abfe.job_context import JobContext
from felis.protocols.boresch.main_boresch_restraints import BORESCH_CFG_JSON
from felis.protocols.tss.checkpointing import checkpoint_interval_updates
from felis.protocols.tss.mp_simulations import MultiProcessSimulations


def _make_stage(tmp_path, monkeypatch, leg, tss_enable, rmc_enable, *, returncode=0):
    calls = []
    builds = []

    def fake_subprocess(self, args, working_dir, extra_envs=None):
        if isinstance(args, list):
            calls.append((args, working_dir, dict(self.envs)))
            return returncode
        return 0  # JobContext's initial MPS cleanup; no GPU or subprocess here.

    monkeypatch.setattr(JobContext, "_run_one_subprocess", fake_subprocess)
    context = JobContext(str(tmp_path / "job"), extra_envs={"FELIS_TEST_CONTEXT": "preserved"})

    def fake_mps(cmd, gpu_id):
        builds.append((cmd, gpu_id))
        return cmd

    monkeypatch.setattr(context, "build_cuda_mps_command", fake_mps)
    stage_module = importlib.import_module(f"felis.protocols.abfe_v2.stage_sys{leg}")
    monkeypatch.setattr(stage_module, "get_visible_cuda_devices", lambda: [0])
    monkeypatch.setattr(stage_module, "plot_lambda_schedule", lambda **_kwargs: None)
    monkeypatch.setattr(stage_module.Chem, "SDMolSupplier", lambda *_args, **_kwargs: [object()])
    monkeypatch.setattr(stage_module.Chem, "GetFormalCharge", lambda _mol: 0)
    ligand = tmp_path / "ligand.sdf"
    ligand.touch()
    schedule = [[1.0 - index / 23, index / 23, 0.0, 1.0, 0.0, 1.0, 1.0] for index in range(24)]
    configured_lambdas = tmp_path / "selected_lambdas.json"
    configured_lambdas.write_text(json.dumps({"ab": {"lam_list": schedule}}))
    prepare = Path(context.prepare_dir)
    (prepare / f"sys{leg}_ab_ligatoms.json").write_text(json.dumps({"ab": {"ligatoms": [0, 1]}}))
    (prepare / BORESCH_CFG_JSON).write_text("{}")
    acfg = ABFEInputConfig(
        tss_enable=tss_enable,
        perturb_nonbonded_backend="cupo",
        rmc_enable=rmc_enable,
        rmc_use_omm_shadow_context=rmc_enable,
        rmc_exchange_frequency=321,
        rmc_num_candidate_sites=128,
        rmc_sphere_radius_nm=0.8,
        md_integrator_dt_ps=0.004,
        md_integrator_hmr=3.0,
        md_checkpoint_interval=200,
        md_exchange_interval=25,
        md_traj_interval=50,
        md_sol_nsnapshots=7,
        md_pro_nsnapshots=11,
        omm_tmp_directory=str(tmp_path / "custom scratch"),
        wat_lam_json=str(configured_lambdas),
        pro_lam_json=str(configured_lambdas),
    )
    stage_id = ABStage(f"sys{leg}_v2")
    stage = ABStageExecutionBase.create(
        stage_id,
        acfg=acfg,
        sdf_abs=str(ligand),
        n_cuda_devices=1,
        planned_stages=[stage_id],
        job_context=context,
    )
    return stage, context, acfg, calls, builds, schedule


@pytest.mark.parametrize("leg", ["A", "B"])
@pytest.mark.parametrize("tss_enable", [0, 1])
@pytest.mark.parametrize("rmc_enable", [False, True])
def test_sampler_relocation_command_matrix(tmp_path, monkeypatch, leg, tss_enable, rmc_enable):
    stage, context, acfg, calls, builds, schedule = _make_stage(tmp_path, monkeypatch, leg, tss_enable, rmc_enable)
    done_path = Path(context.progress_dir) / f"sys{leg}_v2.done"
    if leg == "B" and tss_enable and rmc_enable:
        with pytest.raises(ValueError, match="TSS does not support RelocationMC"):
            stage.exec()
        assert not calls
        assert not builds
        assert not done_path.exists()
        assert not (Path(context.prepare_dir) / "sysB_tss_config.json").exists()
        return

    stage.exec()

    assert len(calls) == 1
    cmd, cwd, env = calls[0]
    assert cwd == context.working_dir
    assert env["FELIS_TEST_CONTEXT"] == "preserved"
    assert cmd[:3] == ["python3", "-m", f"felis.app.dyn.{'tss' if tss_enable else 'repex_v2'}"]
    assert len(builds) == (0 if tss_enable else 1)
    assert f"s:openmm.tmp_directory:{acfg.omm_tmp_directory}" in cmd
    assert "f:integrator.dt_ps:0.004" in cmd
    assert "f:integrator.hmr:3.0" in cmd
    assert "i:integrator.npt:1" in cmd
    assert "i:integrator.nstep_per_snapshot:50" in cmd
    assert f"i:integrator.nsnapshots:{7 if leg == 'A' else 11}" in cmd
    assert "i:openmm.checkpoint_interval:200" in cmd
    stem = leg.lower() if tss_enable else f"{leg.lower()}0"
    assert f"s:filename.stem:{stem}" in cmd
    assert f"s:filename.sys:prepare/sys{leg}.top" in cmd
    assert f"s:filename.crd:prepare/sys{leg}_em.pdb" in cmd
    assert f"s:filename.atom_ids:prepare/sys{leg}_atom_ids.json" in cmd
    assert "s:dir.trj:trj" in cmd
    assert (f"prepare/{BORESCH_CFG_JSON}" in cmd) == (leg == "B")
    rmc_flags = [arg for arg in cmd if ":relocation_mc." in arg]
    if leg == "B" and rmc_enable:
        assert rmc_flags == acfg.relocation_mc_tkv()
        assert cmd.index(rmc_flags[-1]) < cmd.index("--rextkv")
    else:
        assert not rmc_flags
    if not tss_enable:
        assert "i:openmm.exchange_interval:25" in cmd
        assert cmd[cmd.index("--rextkv") + 1:] == [f"i:ab.ilam:{index}" for index in range(24)]
    else:
        assert "--rextkv" not in cmd
        # Read the actual generated configs and flags through the public API.
        gk = GlobalKeys()
        for filename in cmd[cmd.index("--cfg") + 1:cmd.index("--tkv")]:
            gk.update_by_cfg(str(Path(cwd) / filename))
        for flag in cmd[cmd.index("--tkv") + 1:]:
            gk.update_by_tkv(flag)
        gk.check()
        assert gk.tss.K == 24
        assert gk.ab.lam_list == schedule
        assert gk.openmm.tmp_directory == acfg.omm_tmp_directory
        assert gk.openmm.checkpoint_interval == acfg.md_checkpoint_interval
        assert checkpoint_interval_updates(gk.openmm.checkpoint_interval, gk.integrator.nstep_per_snapshot) == 4
        assert not gk.relocation_mc.enable
        assert gk.tss.coordinate_invariant == (acfg.tss_sol_coord_invariant
                                               if leg == "A" else acfg.tss_pro_coord_invariant)
    assert json.loads(done_path.read_text()) == {"n_cuda_devices": 1}
    assert json.loads((Path(context.prepare_dir) / f"sys{leg}_lam.json").read_text()) == {"ab": {"lam_list": schedule}}


@pytest.mark.parametrize("leg", ["A", "B"])
def test_tss_failure_does_not_complete_stage(tmp_path, monkeypatch, leg):
    stage, context, _, calls, _, _ = _make_stage(tmp_path, monkeypatch, leg, 1, False, returncode=7)
    with pytest.raises(RuntimeError, match=f"sys{leg} TSS failed"):
        stage.exec()
    assert len(calls) == 1
    assert not (Path(context.progress_dir) / f"sys{leg}_v2.done").exists()


@pytest.mark.parametrize("leg", ["A", "B"])
def test_unplanned_tss_stage_does_not_run(tmp_path, monkeypatch, leg):
    stage, context, _, calls, builds, _ = _make_stage(tmp_path, monkeypatch, leg, 1, False)
    stage._planned_stages = []
    stage.exec()
    assert not calls
    assert not builds
    assert not (Path(context.progress_dir) / f"sys{leg}_v2.done").exists()


@pytest.mark.parametrize("leg", ["A", "B"])
@pytest.mark.parametrize("checkpoint_interval", [0, 201])
def test_invalid_checkpoint_conversion_rejected(tmp_path, monkeypatch, leg, checkpoint_interval):
    stage, context, acfg, calls, _, _ = _make_stage(tmp_path, monkeypatch, leg, 1, False)
    acfg.md_checkpoint_interval = checkpoint_interval
    with pytest.raises(ValueError, match="checkpoint_interval"):
        stage.exec()
    assert not calls
    assert not (Path(context.progress_dir) / f"sys{leg}_v2.done").exists()


@pytest.mark.parametrize("order", [("tss", "abfe_v2"), ("abfe_v2", "tss")])
def test_tss_handler_imports_do_not_replace_registered_stages(order):
    script = """
import importlib
import sys
from felis.protocols.abfe.config_types import ABStage, _ABStageExecutionRegistry
for package in sys.argv[1:]:
    for leg in ('A', 'B'):
        importlib.import_module(f'felis.protocols.{package}.stage_sys{leg}')
for leg in ('A', 'B'):
    cls = _ABStageExecutionRegistry[ABStage(f'sys{leg}_v2')]
    assert cls.__module__ == f'felis.protocols.abfe_v2.stage_sys{leg}'
"""
    result = subprocess.run(
        [sys.executable, "-c", script, *order],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_worker_setup_uses_configured_scratch_directory(tmp_path, monkeypatch):
    gk = GlobalKeys()
    gk.openmm.tmp_directory = str(tmp_path / "custom scratch")
    simulation = MultiProcessSimulations.__new__(MultiProcessSimulations)
    simulation.gk = gk
    simulation.tssipt = gk.tss
    simulation.gpus = [SimpleNamespace(to_dict=lambda: {"gpu_id": 0})]
    captured = {}

    def fake_pool(*, worker_configs, mp_context):
        captured["configs"] = worker_configs
        return SimpleNamespace()

    monkeypatch.setattr("felis.protocols.tss.mp_worker.MultiProcessWorkerPool", fake_pool)
    payloads = {"osys": {"system": 1}, "otop": {"topology": 1}, "initpos": [1, 2], "initpbc": [3, 4]}
    simulation._setup_workers(**payloads)

    config = captured["configs"][0]
    for name, payload in payloads.items():
        path = Path(config[name])
        assert path.parent.parent == Path(gk.openmm.tmp_directory)
        with path.open("rb") as handle:
            assert pickle.load(handle) == payload
