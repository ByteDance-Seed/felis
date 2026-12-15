# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from felis.protocols.abfe import stage_makebox
from felis.protocols.abfe.config_types import ABStage
from felis.protocols.abfe.config_types import ABFEInputConfig


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        ("tip3p", "tip3p"),
        (" OPC3 ", "opc3"),
    ],
)
def test_abfe_input_config_normalizes_water_model(tmp_path, configured, expected):
    acfg = ABFEInputConfig(outdir=str(tmp_path), water_model=configured)

    acfg.check()

    assert acfg.water_model == expected


@pytest.mark.parametrize("water_model", ["tip4p", "", None, 3])
def test_abfe_input_config_rejects_unsupported_water_model(tmp_path, water_model):
    acfg = ABFEInputConfig(outdir=str(tmp_path), water_model=water_model)

    with pytest.raises(ValueError, match="water_model"):
        acfg.check()


def test_prepare_system_forwards_opc3_to_both_legs(tmp_path, monkeypatch):
    captured_configs = []
    captured_checks = []

    def _fake_prepare_system(config):
        captured_configs.append(config)
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "system.gro").touch()
        (output_dir / "system.top").touch()
        protein_heavy = {}
        if config.protein_structure is not None:
            protein_heavy = {"PRO": [[3, 4, 5]]}
        (output_dir / "atom_ids.json").write_text(
            json.dumps({
                "ligands": {
                    "M00": [[0, 1, 2]],
                },
                "protein_heavy": protein_heavy,
            })
        )

    def _fake_check_water_model_compatibility(top_files, bulk_water_model):
        captured_checks.append((top_files, bulk_water_model))

    monkeypatch.setattr(stage_makebox, "prepare_system_bytemol", _fake_prepare_system)
    monkeypatch.setattr(stage_makebox, "check_water_model_compatibility", _fake_check_water_model_compatibility)

    sdf = tmp_path / "ligand.sdf"
    itp = tmp_path / "ligand.itp"
    progro = tmp_path / "protein.gro"
    protop = tmp_path / "protein.top"
    for path in (sdf, itp, progro, protop):
        path.touch()

    stage_makebox.prepare_system(
        outdir=str(tmp_path / "output"),
        progro=str(progro),
        protop=str(protop),
        sdf=str(sdf),
        itp=str(itp),
        water_model="opc3",
    )

    assert len(captured_configs) == 2
    assert [config.water_model for config in captured_configs] == ["opc3", "opc3"]
    assert captured_configs[0].protein_structure is None
    assert captured_configs[1].protein_structure == str(progro)
    assert captured_checks == [([str(protop)], "opc3")]


def test_makebox_stage_forwards_configured_water_model(tmp_path, monkeypatch):
    captured_kwargs = {}

    def _fake_prepare_system(**kwargs):
        captured_kwargs.update(kwargs)

    monkeypatch.setattr(stage_makebox, "prepare_system", _fake_prepare_system)

    sdf = tmp_path / "ligand.sdf"
    itp = tmp_path / "ligand.itp"
    prepare_dir = tmp_path / "prepare"
    sdf.touch()
    itp.touch()
    prepare_dir.mkdir()

    acfg = ABFEInputConfig(
        outdir=str(tmp_path),
        sdffile=str(sdf),
        itpfile=str(itp),
        water_model="opc3",
    )
    acfg.check()
    job_context = SimpleNamespace(
        prepare_dir=prepare_dir,
        write_stage_done=lambda stage: None,
    )

    execution = stage_makebox.ABStageExecution_makebox(
        acfg,
        str(sdf),
        planned_stages=[ABStage.makebox],
        job_context=job_context,
    )
    execution.exec()

    assert captured_kwargs["water_model"] == "opc3"
