# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Read and analyze completed TSS databases without the simulation controller."""

from dataclasses import dataclass
import datetime
from pathlib import Path

import numpy as np

from felis.configs import dump_config
from felis.protocols.tss.run_metadata import get_target_temperature
from felis.protocols.tss.tss_db import RungStateStore

DPI = 300
MOLAR_GAS_CONSTANT_KJ_PER_MOL_K = 0.00831446261815324


@dataclass
class TSSResults:
    """Analysis-only data; no workers, OpenMM state or simulation controller."""

    completed_updates: int
    target_temperature_k: float
    summary: str
    rung_counts: dict[int, int]
    metrics: list[dict]


def _format_summary(state: dict) -> str:
    """Preserve the saved estimator summary without reconstructing a sampler."""
    parts = ["\n"]
    for index, estimator in enumerate(state["window_estimators"]):
        parts.append(f"  WindowEstimator {index}\n{estimator!r}")
    parts.append(repr(state["global_estimator"]))
    parts.append(f"  n_completed_updates: {state['n_completed_updates']}\n")
    elapsed = datetime.timedelta(seconds=round(state["warmup_adjusted_elapsed_second"], 2))
    parts.append(f"  Elapsed: {elapsed}\n")
    parts.append(repr(state["epoch"]))
    return "".join(parts)


def read_tss_results(trj: str, stem: str, *, target_temperature_k: float = None) -> TSSResults:
    """Read the committed checkpoint and its metrics using the recorded temperature.

    Only the database is required, not topology files or replica checkpoints.
    The checkpoint still contains estimator objects for their textual summaries;
    unpickling those objects does not require a simulation controller.
    """
    db_path = RungStateStore.rung_state_path(trj, stem)
    stored = RungStateStore.read_latest_tss_state(db_path)
    if stored is None:
        raise RuntimeError(f"No TSS state found in {db_path}")
    update_id, state = stored
    if state["n_completed_updates"] != update_id:
        raise RuntimeError(f"TSS state update mismatch: row={update_id}, state={state['n_completed_updates']}")
    temperature = get_target_temperature(state.get("run_metadata"), override=target_temperature_k)
    return TSSResults(
        completed_updates=update_id,
        target_temperature_k=temperature,
        summary=_format_summary(state),
        rung_counts=RungStateStore.read_rung_counts(db_path, update_id),
        metrics=RungStateStore.read_metrics(db_path, update_id),
    )


def _kbt_kj_mol(target_temperature_k: float) -> float:
    if not np.isfinite(target_temperature_k) or target_temperature_k <= 0.0:
        raise ValueError("target temperature must be a finite positive value in Kelvin")
    return MOLAR_GAS_CONSTANT_KJ_PER_MOL_K * target_temperature_k


def _plot_rung_index_distribution(count_dict, outfile):
    import matplotlib.pyplot as plt

    rungs = sorted(list(count_dict.keys()))
    counts = [count_dict[irung] for irung in rungs]

    plt.clf()
    plt.bar(rungs, counts)
    plt.xlabel("Rung Indices")
    plt.ylabel("Counts")
    plt.savefig(outfile, dpi=DPI)


def _final_reported_result(metrics: list[dict], target_temperature_k: float) -> dict[str, float]:
    final_df = None
    final_error = None
    carried_error = None
    for row in metrics:
        error = row["reported_error_kt"]
        if error is not None and np.isfinite(error):
            carried_error = error
        reported_df = row["reported_df_kt"]
        if reported_df is not None and np.isfinite(reported_df):
            final_df = reported_df
            final_error = carried_error
    if final_df is None:
        raise RuntimeError("No finite reported dF value found in the TSS database")
    if final_error is None:
        raise RuntimeError("No finite reported error value found in the TSS database")
    kbt_kj_mol = _kbt_kj_mol(target_temperature_k)
    return {
        "Delta_f": final_df * kbt_kj_mol,
        "dDelta_f": final_error * kbt_kj_mol,
    }


def _plot_dF_plot(metrics: list[dict], outfile: str, target_temperature_k: float):
    import matplotlib.pyplot as plt

    x_arr = []
    df_arr = []
    err_arr = []
    err_prev = None
    for row in metrics:
        df = row["reported_df_kt"]
        err = row["reported_error_kt"]
        if df is None or not np.isfinite(df):
            continue
        x_arr.append(row["update_id"])
        df_arr.append(df)
        if err is not None and np.isfinite(err):
            err_prev = err
        err_arr.append(np.nan if err_prev is None else err_prev)

    if not x_arr:
        raise RuntimeError("No finite reported dF values found in the TSS database")

    kbt_kcal_mol = _kbt_kj_mol(target_temperature_k) / 4.184
    df_arr = np.array(df_arr) * kbt_kcal_mol
    err_arr = np.array(err_arr) * kbt_kcal_mol

    plt.clf()
    plt.plot(x_arr, df_arr)
    plt.xlim(1, max(x_arr))
    y_end = df_arr[-1]
    plt.ylim(y_end - 4.0, y_end + 4.0)
    plt.axhline(y=y_end, color="gray", linestyle="--", linewidth=1)
    finite_error = np.isfinite(err_arr)
    if finite_error.any():
        plt.fill_between(
            np.asarray(x_arr)[finite_error],
            df_arr[finite_error] - err_arr[finite_error],
            df_arr[finite_error] + err_arr[finite_error],
            alpha=0.2,
        )
    plt.xlabel("Simulation Progress")
    plt.ylabel(r"$\Delta$F (kcal/mol)")
    plt.savefig(outfile, dpi=DPI)


def analyze_tss(
    trj: str,
    stem: str,
    outdir: str,
    *,
    target_temperature_k: float = None,
    result_json: str = None,
) -> TSSResults:
    """Write the existing TSS report files and optional ABFE result in kJ/mol."""
    results = read_tss_results(trj, stem, target_temperature_k=target_temperature_k)
    final_result = None
    if result_json is not None:
        final_result = _final_reported_result(results.metrics, results.target_temperature_k)

    outpath = Path(outdir)
    outpath.mkdir(parents=True, exist_ok=True)
    (outpath / f"{stem}.tss.txt").write_text(results.summary)
    with (outpath / f"{stem}.rung_count.json").open("w") as handle:
        dump_config(results.rung_counts, handle)
    _plot_rung_index_distribution(results.rung_counts, outpath / f"{stem}.rung_count.png")
    _plot_dF_plot(results.metrics, outpath / f"{stem}.df.png", results.target_temperature_k)
    if result_json is not None:
        result_path = Path(result_json)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        with result_path.open("w") as handle:
            dump_config(final_result, handle)
    return results
