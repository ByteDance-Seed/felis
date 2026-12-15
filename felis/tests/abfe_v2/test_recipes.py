# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Regression contracts for the ABFE v2 default torsion schedules."""

import ast
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from felis.protocols.abfe_v2 import recipes
from felis.protocols.abfe_v2.lambda_config import resample_water_leg_schedule
from felis.protocols.abfe_v2.lambda_config import select_lambda_schedule
from felis.protocols.abfe_v2.lambda_schedule_optimizer import build_schedule
from felis.protocols.abfe_v2.lambda_schedule_optimizer import LambdaScheduleParams
from felis.protocols.abfe_v2.lambda_schedule_optimizer import SigmoidShape
from felis.protocols.abfe_v2.protein_lambda_rules import freeze_stage_lambda_counts

_RECIPES = [
    ("neutral_water", recipes.get_neutral_water_leg_lambdas, 24, 0),
    ("charged_water", recipes.get_charged_water_leg_lambdas, 32, 1),
    ("neutral_protein", recipes.get_neutral_protein_leg_lambdas, 80, 0),
    ("charged_protein", recipes.get_charged_protein_leg_lambdas, 96, 1),
]
_RECIPE_IDS = [entry[0] for entry in _RECIPES]
_MIN_SCALE = 1.0 / 3.0


@pytest.fixture(name="original_schedules", scope="module")
def fixture_original_schedules():
    """Immutable recipe outputs from main, not recomputed by the implementation."""
    path = Path(__file__).with_name("testdata") / "default_lambda_schedules.json"
    return json.loads(path.read_text())["schedules"]


def _assert_torsion_endpoints(schedule):
    assert schedule[0, 5] == 1.0
    assert schedule[-1, 5] == _MIN_SCALE
    assert np.all(np.diff(schedule[:, 5]) <= 0.0)


@pytest.mark.parametrize("name,recipe_fn,windows,charge", _RECIPES, ids=_RECIPE_IDS)
def test_default_torsion_tables_store_final_values_directly(name, recipe_fn, windows, charge):
    function = ast.parse(inspect.getsource(recipe_fn)).body[0]
    assignments = [
        node for node in function.body if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "torsionLambda" for target in node.targets)
    ]
    assert len(assignments) == 1
    assert isinstance(assignments[0].value, ast.List)
    tabulated = ast.literal_eval(assignments[0].value)
    assert len(tabulated) == windows
    np.testing.assert_array_equal(tabulated, np.asarray(recipe_fn())[:, 5])


@pytest.mark.parametrize("name,recipe_fn,windows,charge", _RECIPES, ids=_RECIPE_IDS)
def test_default_recipes_rescale_only_torsion_column(original_schedules, name, recipe_fn, windows, charge):
    original = np.asarray(original_schedules[name])
    schedule = np.asarray(recipe_fn())

    assert schedule.shape == original.shape == (windows, 7)
    _assert_torsion_endpoints(schedule)
    np.testing.assert_array_equal(schedule[:, 5], _MIN_SCALE + (1.0 - _MIN_SCALE) * original[:, 5])
    unchanged_columns = [0, 1, 2, 3, 4, 6]
    np.testing.assert_array_equal(schedule[:, unchanged_columns], original[:, unchanged_columns])
    if "protein" in name:
        np.testing.assert_array_equal(schedule[:, 5], _MIN_SCALE + (1.0 - _MIN_SCALE) * schedule[:, 3])


@pytest.mark.parametrize("name,recipe_fn,windows,charge", _RECIPES, ids=_RECIPE_IDS)
@pytest.mark.parametrize("path_preserving", [False, True], ids=["parametric", "path-preserving"])
def test_downstream_schedule_transforms_preserve_torsion_endpoints(name, recipe_fn, windows, charge, path_preserving):
    schedule = np.asarray(recipe_fn())
    if "water" in name:
        # Exercise actual interpolation rather than resampling an identical grid.
        indices = list(range(0, windows - 1, 2)) + [windows - 1]
        schedule = resample_water_leg_schedule(schedule[indices], charge)
        assert schedule.shape == (windows, 7)
        _assert_torsion_endpoints(schedule)

    s_grid = np.linspace(0.0, 1.0, windows)
    params = LambdaScheduleParams(
        t_split=0.45,
        charge_shape=SigmoidShape(),
        vdw_shape=SigmoidShape(),
        torsion=schedule[:, 5].copy(),
        restraint=schedule[:, 6].copy(),
        initial_s=s_grid if path_preserving else None,
        initial_schedule=schedule.copy() if path_preserving else None,
    )
    candidate = build_schedule(s_grid**1.3, params)
    _assert_torsion_endpoints(candidate)
    frozen = freeze_stage_lambda_counts(candidate, schedule)
    assert frozen.shape == (windows, 7)
    _assert_torsion_endpoints(frozen)


@pytest.mark.parametrize("name,recipe_fn,windows,charge", _RECIPES, ids=_RECIPE_IDS)
@pytest.mark.parametrize("source", ["configured", "optimized", "default"])
def test_schedule_selection_does_not_remap_user_or_optimized_tables(tmp_path, original_schedules, name, recipe_fn,
                                                                    windows, charge, source):
    configured = np.asarray(original_schedules[name]).copy()
    configured[:, 5] *= 0.7
    optimized = np.asarray(original_schedules[name]).copy()
    optimized[:, 5] *= 0.4
    configured_path = tmp_path / "configured.json"
    optimized_path = tmp_path / "optimized.json"
    configured_path.write_text(json.dumps({"ab": {"lam_list": configured.tolist()}}))
    if source != "default":
        optimized_path.write_text(json.dumps({"ab": {"lam_list": optimized.tolist()}}))

    selected = select_lambda_schedule(
        configured_path if source == "configured" else None,
        optimized_path,
        recipe_fn,
        name,
    )

    if source == "default":
        np.testing.assert_array_equal(selected, recipe_fn())
        _assert_torsion_endpoints(np.asarray(selected))
    else:
        expected = configured if source == "configured" else optimized
        np.testing.assert_array_equal(selected, expected)
        assert selected[-1][5] == 0.0
