# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Command-line entrypoint for protocol-level TSS analysis."""

import argparse

from felis.protocols.stats.tss_analysis import analyze_tss


def _build_args() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trj", type=str)
    ap.add_argument("--stem", type=str)
    ap.add_argument("--outdir", type=str)
    ap.add_argument("--result-json", type=str)
    ap.add_argument(
        "--target-temperature-k",
        type=float,
        help="Optional temperature in Kelvin; must match the temperature recorded in the TSS database",
    )
    return ap


def mainfunc(argv: list[str] = None):
    args = _build_args().parse_args(argv)
    results = analyze_tss(
        args.trj,
        args.stem,
        args.outdir,
        target_temperature_k=args.target_temperature_k,
        result_json=args.result_json,
    )
    print(results.summary)


if __name__ == "__main__":
    mainfunc()
