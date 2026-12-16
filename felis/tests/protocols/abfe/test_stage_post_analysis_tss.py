# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

from types import SimpleNamespace

import pytest

from felis.protocols.abfe.config_types import ABFEInputConfig
from felis.protocols.abfe.config_types import ABStage
from felis.protocols.abfe.config_types import ABStageExecutionBase


def _make_stage(tmp_path, *, tss_enable, run_one_call):
    prepare_dir = tmp_path / "prepare"
    prepare_dir.mkdir()
    analysis_dir = tmp_path / "analysis"
    trj_dir = tmp_path / "trj"
    trj_dir.mkdir()
    job_context = SimpleNamespace(
        prepare_dir=str(prepare_dir),
        analysis_dir=str(analysis_dir),
        trj_dir=str(trj_dir),
        run_one_call=run_one_call,
        write_stage_done=lambda *_args, **_kwargs: None,
    )
    stage = ABStageExecutionBase.create(
        ABStage.post_analysis_v2,
        acfg=ABFEInputConfig(tss_enable=tss_enable, md_temperature_K=310.0),
        planned_stages=[ABStage.post_analysis_v2],
        job_context=job_context,
    )
    return stage, job_context


def test_tss_post_analysis_runs_water_and_protein_stats(tmp_path, monkeypatch):
    calls = []
    completion_calls = []
    stage, job_context = _make_stage(tmp_path, tss_enable=1, run_one_call=lambda cmd: calls.append(cmd) or 0)
    job_context.write_stage_done = lambda stage: completion_calls.append(("done", stage))
    monkeypatch.setattr("felis.protocols.abfe_v2.stage_post_analysis.read_lambda_schedule", lambda _path: [[0.0]])
    monkeypatch.setattr("felis.protocols.abfe_v2.stage_post_analysis.validate_protein_lambda_schedule",
                        lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "felis.protocols.abfe_v2.stage_post_analysis.calc_restraints",
        lambda **kwargs: completion_calls.append(("restraints", kwargs)),
    )

    stage.exec()

    assert calls == [
        [
            "python3", "-m", "felis.app.stats.tss", "--trj", job_context.trj_dir, "--stem", "a", "--outdir",
            job_context.analysis_dir, "--result-json", f"{job_context.analysis_dir}/sysA_free_energy.json"
        ],
        [
            "python3", "-m", "felis.app.stats.tss", "--trj", job_context.trj_dir, "--stem", "b", "--outdir",
            job_context.analysis_dir, "--result-json", f"{job_context.analysis_dir}/sysB_free_energy.json"
        ],
    ]
    from felis.protocols.boresch.main_boresch_restraints import BORESCH_CFG_JSON

    assert completion_calls == [
        ("restraints", {
            "boresch_cfg_json": f"{job_context.prepare_dir}/{BORESCH_CFG_JSON}",
            "outdir": job_context.analysis_dir,
            "temperature_K": 310.0,
        }),
        ("done", ABStage.post_analysis_v2),
    ]


def test_tss_post_analysis_propagates_stats_failure(tmp_path, monkeypatch):
    completion_calls = []
    stage, job_context = _make_stage(tmp_path, tss_enable=1, run_one_call=lambda _cmd: 1)
    job_context.write_stage_done = lambda *_args: completion_calls.append("done")
    monkeypatch.setattr("felis.protocols.abfe_v2.stage_post_analysis.read_lambda_schedule", lambda _path: [[0.0]])
    monkeypatch.setattr("felis.protocols.abfe_v2.stage_post_analysis.validate_protein_lambda_schedule",
                        lambda *_args, **_kwargs: None)
    monkeypatch.setattr("felis.protocols.abfe_v2.stage_post_analysis.calc_restraints",
                        lambda **_kwargs: completion_calls.append("restraints"))

    with pytest.raises(RuntimeError, match="TSS a analysis failed"):
        stage.exec()
    assert not completion_calls
