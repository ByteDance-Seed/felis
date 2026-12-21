# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""CLI regression tests for current and historical restraint table names."""

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest


NEW_NAME = "boresch_restraints_correction.tsv"
OLD_NAME = "R_fe_table.tsv"


def _write_analysis(root, ligand, tables):
    analysis = root / ligand / "analysis"
    analysis.mkdir(parents=True)
    for name, value in (("sysA", 4.184), ("sysB", 12.552)):
        (analysis / f"{name}_free_energy.json").write_text(
            json.dumps({"Delta_f": value, "dDelta_f": 0.4184}))
    for name, correction in tables.items():
        (analysis / name).write_text(f"StateA\tStateB\tMBAR\nR00\tR01\t{correction}\n")
    return analysis


def _run(root, output):
    return subprocess.run(
        [sys.executable, "-m", "felis.app.stats.dg_group_one_run", "--dir", str(root), "--outdir", str(output)],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("tables,expected", [
    ({NEW_NAME: 3.0}, 3.0),
    ({OLD_NAME: 2.0}, 2.0),
    ({NEW_NAME: 3.0, OLD_NAME: 2.0}, 3.0),
])
def test_restraint_filename_compatibility_and_precedence(tmp_path, tables, expected):
    root, output = tmp_path / "run", tmp_path / "summary"
    analysis = _write_analysis(root, "ligand", tables)
    before = {p.name: p.read_bytes() for p in analysis.iterdir()}
    result = _run(root, output)
    assert result.returncode == 0, result.stderr
    rows = pd.read_csv(output / "_abfe.tsv", sep="\t")
    assert rows["ligand"].tolist() == ["ligand"]
    assert rows.iloc[0]["restraint"] == pytest.approx(expected)
    assert rows.iloc[0]["dG(kcal/mol)"] == pytest.approx(expected - 2.0)
    assert {p.name: p.read_bytes() for p in analysis.iterdir()} == before


def test_mixed_historical_and_new_runs_do_not_drop_ligands(tmp_path):
    root, output = tmp_path / "run", tmp_path / "summary"
    _write_analysis(root, "old", {OLD_NAME: 2.0})
    _write_analysis(root, "new", {NEW_NAME: 3.0})
    result = _run(root, output)
    assert result.returncode == 0, result.stderr
    rows = pd.read_csv(output / "_abfe.tsv", sep="\t").set_index("ligand")
    assert rows["restraint"].to_dict() == {"old": 2.0, "new": 3.0}


def test_corrupt_new_table_does_not_silently_fall_back_to_old(tmp_path):
    root, output = tmp_path / "run", tmp_path / "summary"
    analysis = _write_analysis(root, "ligand", {NEW_NAME: 3.0, OLD_NAME: 2.0})
    (analysis / NEW_NAME).write_text("")
    result = _run(root, output)
    assert result.returncode != 0
    assert "EmptyDataError" in result.stderr
    assert not (output / "_abfe.tsv").exists()
