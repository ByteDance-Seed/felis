# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import argparse

import pytest

from felis.app.abfe.__main__ import _build_parser, _parse_bool


@pytest.mark.parametrize("value", ["true", "TRUE", "1", "yes", "On", " true "])
def test_parse_bool_accepts_true_values(value):
    assert _parse_bool(value) is True


@pytest.mark.parametrize("value", ["false", "FALSE", "0", "no", "Off", " false "])
def test_parse_bool_accepts_false_values(value):
    assert _parse_bool(value) is False


def test_parse_bool_rejects_invalid_value():
    with pytest.raises(argparse.ArgumentTypeError, match="invalid boolean value: maybe"):
        _parse_bool("maybe")


def test_abfe_parser_parses_boolean_overrides():
    args = _build_parser().parse_args([
        "--rmc_enable",
        "False",
        "--rmc_orientations_enabled",
        "true",
        "--rmc_use_cavity_bias",
        "0",
        "--rmc_exclude_alchemical_water",
        "yes",
    ])

    assert args.rmc_enable is False
    assert args.rmc_orientations_enabled is True
    assert args.rmc_use_cavity_bias is False
    assert args.rmc_exclude_alchemical_water is True


def test_abfe_parser_rejects_invalid_boolean_override():
    with pytest.raises(SystemExit):
        _build_parser().parse_args(["--rmc_enable", "maybe"])
