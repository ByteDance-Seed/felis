# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""ABFE flat input -> actual sysA/sysB --tkv forwarding, without launching MD."""
import importlib
import json
from pathlib import Path

import pytest

from felis.configs import GlobalKeys
from felis.protocols.abfe.config_types import ABFEInputConfig, ABStage, ABStageExecutionBase
from felis.tests.protocols.abfe.test_stage_sys_v2_hmr import _make_stage_context


@pytest.mark.parametrize('backend', ['omm', 'cupo'])
@pytest.mark.parametrize('dynamics', ['openmm', 'nvidia'])
def test_backend_tkv_roundtrip(backend, dynamics):
    config = ABFEInputConfig(perturb_nonbonded_backend=backend, dynamics_backend=dynamics, rmc_enable=False, rmc_use_omm_shadow_context=False)
    gk = GlobalKeys()
    for flag in config.backend_tkv():
        gk.update_by_tkv(flag)
    gk.check()
    assert gk.openmm.nonbonded_backend == 'openmm'
    assert gk.openmm.perturb_nonbonded_backend == backend
    assert gk.openmm.perturb_nonbonded_lrc is True
    assert gk.openmm.dynamics_backend == dynamics


@pytest.mark.parametrize('kwargs', [
    {'perturb_nonbonded_backend': 'native'},
    {'perturb_nonbonded_backend': 'legacy'},
    {'dynamics_backend': 'bad'},
    {'perturb_nonbonded_lrc': 'true'},
    {'rmc_use_omm_shadow_context': 1},
    {'rmc_enable': 'false'},
    {'rmc_enable': True, 'perturb_nonbonded_backend': 'cupo', 'rmc_use_omm_shadow_context': False},
    {'rmc_use_omm_shadow_context': True, 'rmc_enable': False},
    {'rmc_use_omm_shadow_context': True, 'rmc_enable': True, 'perturb_nonbonded_backend': 'omm'},
])
def test_invalid_backend_combinations_fail_before_subprocess(kwargs):
    with pytest.raises(ValueError):
        ABFEInputConfig(**kwargs).backend_tkv()


def test_old_abfe_fields_and_unknown_keys(tmp_path):
    p = tmp_path / 'input.json'
    p.write_text(json.dumps({'md_boresch_nsnapshots': 300}))
    config = ABFEInputConfig.from_file(p)
    config.check()
    assert config.md_boresch_nsnapshots == 300
    p.write_text(json.dumps({'abfe_version': 'v2'}))
    with pytest.raises(ValueError, match='Unknown key abfe_version'):
        ABFEInputConfig.from_file(p)
    p.write_text(json.dumps({'md_eq_nsnapshots': 200, 'md_boresch_nsnapshots': 300}))
    with pytest.raises(ValueError, match='Unknown key md_eq_nsnapshots'):
        ABFEInputConfig.from_file(p)
    p.write_text(json.dumps({'typo': True}))
    with pytest.raises(ValueError, match='Unknown key'):
        ABFEInputConfig.from_file(p)


@pytest.mark.parametrize('leg', ['A', 'B'])
@pytest.mark.parametrize('optimizer', [False, True])
@pytest.mark.parametrize('rmc_enabled', [False, True])
def test_real_stage_passes_flags_before_rextkv(tmp_path, monkeypatch, leg, optimizer, rmc_enabled):
    module = importlib.import_module(f'felis.protocols.abfe_v2.stage_sys{leg}')
    context, sdf, itp = _make_stage_context(tmp_path, monkeypatch)
    (Path(context.prepare_dir) / "sys_boresch_cfg.json").touch()
    schedule = [[1., 0., 0., 1., 0., 1., 0.], [0., 1., 0., 0., 1., 0., 1.]]
    monkeypatch.setattr(module, 'get_visible_cuda_devices', lambda: [0])
    monkeypatch.setattr(module, f'_select_sys{leg}_lambdas', lambda *a, **kw: schedule)
    monkeypatch.setattr(module, 'plot_lambda_schedule', lambda **kw: None)
    monkeypatch.setattr(context, 'build_cuda_mps_command', lambda cmd, **kw: cmd)
    calls = []
    class Captured(Exception):
        pass
    def capture(cmd, **kwargs):
        calls.append(cmd)
        raise Captured()
    monkeypatch.setattr(context, 'run_one_call', capture)
    kind = ABStage[f'sys{leg}_opt_lambdas_v2' if optimizer else f'sys{leg}_v2']
    acfg = ABFEInputConfig(outdir=str(tmp_path), stages=[kind.value],
                          perturb_nonbonded_backend='cupo', dynamics_backend='openmm',
                          rmc_enable=rmc_enabled, rmc_use_omm_shadow_context=rmc_enabled,
                          rmc_exchange_frequency=200, rmc_num_candidate_sites=32768)
    acfg.check()
    stage = ABStageExecutionBase.create(kind, acfg=acfg, sdf_abs=str(sdf), n_cuda_devices=1,
                                        planned_stages=[kind], job_context=context)
    with pytest.raises(Captured):
        if optimizer:
            stage._make_run_hremd_fn(tmp_path / 'opt', [0])(schedule)
        else:
            stage.exec()
    assert len(calls) == 1
    cmd = calls[0];flags = cmd[cmd.index('--tkv')+1:cmd.index('--rextkv')]
    expected_backend = 'omm' if leg == 'A' else 'cupo'
    expected_flags = acfg.backend_tkv(perturb_nonbonded_backend=expected_backend)
    for flag in expected_flags:
        assert flags.count(flag) == 1
    assert cmd[cmd.index('--rextkv')+1:] == ['i:ab.ilam:0', 'i:ab.ilam:1']
    gk = GlobalKeys()
    for flag in flags:
        gk.update_by_tkv(flag)
    gk.check()
    assert gk.openmm.perturb_nonbonded_backend == expected_backend
    assert gk.relocation_mc.enable == (leg == 'B' and rmc_enabled)
    assert gk.relocation_mc.use_omm_shadow_context == (leg == 'B' and rmc_enabled)
    if leg == 'B' and rmc_enabled:
        assert gk.relocation_mc.exchange_frequency == 200
        assert gk.relocation_mc.num_candidate_sites == 32768
    else:
        assert not any('relocation_mc' in flag for flag in flags)


@pytest.mark.parametrize("value,expected", [("true", True), ("false", False), ("1", True), ("0", False)])
def test_boolean_tkv_type(value, expected):
    gk = GlobalKeys()
    gk.update_by_tkv(f"b:openmm.perturb_nonbonded_lrc:{value}")
    assert gk.openmm.perturb_nonbonded_lrc is expected


def test_boolean_tkv_rejects_ambiguous_values():
    with pytest.raises(ValueError, match="invalid boolean"):
        GlobalKeys().update_by_tkv("b:openmm.perturb_nonbonded_lrc:maybe")


@pytest.mark.parametrize('protocol', ['long_npt', 'hremd_same_temperature'])
def test_boresch_sampling_forwards_backend_but_never_rmc(tmp_path, monkeypatch, protocol):
    from felis.tests.protocols.abfe.test_stage_boresch_v2 import _make_boresch_stage
    stage, context, calls = _make_boresch_stage(tmp_path, monkeypatch, protocol)
    stage._acfg.perturb_nonbonded_backend = 'cupo'
    stage._acfg.rmc_enable = True
    stage._acfg.rmc_use_omm_shadow_context = True
    stage.exec()
    cmd = next(x[1] for x in calls if x[0] == 'mps')
    flags = cmd[cmd.index('--tkv')+1:cmd.index('--rextkv')]
    assert 's:openmm.perturb_nonbonded_backend:cupo' in flags
    assert not any('relocation_mc' in x for x in flags)
    gk = GlobalKeys()
    for flag in flags:
        gk.update_by_tkv(flag)
    gk.check()
    assert gk.openmm.perturb_nonbonded_backend == 'cupo'
    assert not gk.relocation_mc.enable


def test_backend_tkv_override_keeps_lrc_and_dynamics_and_rejects_invalid():
    acfg = ABFEInputConfig(
        perturb_nonbonded_backend='cupo',
        perturb_nonbonded_lrc=False,
        dynamics_backend='nvidia',
        rmc_enable=False,
        rmc_use_omm_shadow_context=False,
    )
    flags = acfg.backend_tkv(perturb_nonbonded_backend='omm')
    gk = GlobalKeys()
    for flag in flags:
        gk.update_by_tkv(flag)
    gk.check()
    assert gk.openmm.perturb_nonbonded_backend == 'omm'
    assert gk.openmm.perturb_nonbonded_lrc is False
    assert gk.openmm.dynamics_backend == 'nvidia'
    with pytest.raises(ValueError, match="perturb_nonbonded_backend must be 'omm' or 'cupo'"):
        acfg.backend_tkv(perturb_nonbonded_backend='native')
