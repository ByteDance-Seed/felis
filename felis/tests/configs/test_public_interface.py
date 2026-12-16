# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Regression tests for the public configuration interface and dependencies."""

from pathlib import Path
import subprocess
import sys
import textwrap


def test_public_configs_import_is_independent():
    """Check imports in a fresh interpreter, unaffected by pytest collection."""
    script = textwrap.dedent("""
        import sys

        import felis.configs as configs
        from felis.configs import GKAB, GKIntegrator, GKTss, GlobalKeys

        gk = GlobalKeys()
        for name, value, cls in (
            ("GKAB", gk.ab, GKAB),
            ("GKIntegrator", gk.integrator, GKIntegrator),
            ("GKTss", gk.tss, GKTss),
        ):
            assert name in configs.__all__
            assert isinstance(value, cls)

        forbidden = ("felis.protocols", "felis.utils", "felis.external", "openmm")
        unexpected = [
            name for name in sys.modules
            if any(name == prefix or name.startswith(prefix + ".") for prefix in forbidden)
        ]
        assert not unexpected, unexpected
        """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[3],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
