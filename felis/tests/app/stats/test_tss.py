# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""CLI parsing and forwarding; analysis is tested in the protocol layer."""

from types import SimpleNamespace

import pytest

from felis.app.stats.tss import _build_args
from felis.app.stats.tss import mainfunc


def test_target_temperature_cli_is_optional():
    assert _build_args().parse_args([]).target_temperature_k is None
    args = _build_args().parse_args(["--target-temperature-k", "310.0"])
    assert args.target_temperature_k == 310.0


@pytest.mark.parametrize("override", [None, 310.0])
def test_cli_forwards_arguments_to_protocol(monkeypatch, capsys, override):
    calls = []

    def fake_analyze(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(summary="saved estimator summary")

    monkeypatch.setattr("felis.app.stats.tss.analyze_tss", fake_analyze)
    argv = ["--trj", "trj", "--stem", "a", "--outdir", "analysis", "--result-json", "analysis/sysA_free_energy.json"]
    if override is not None:
        argv.extend(["--target-temperature-k", str(override)])
    mainfunc(argv)
    assert calls == [(('trj', 'a', 'analysis'), {
        "target_temperature_k": override,
        "result_json": "analysis/sysA_free_energy.json",
    })]
    assert capsys.readouterr().out == "saved estimator summary\n"
