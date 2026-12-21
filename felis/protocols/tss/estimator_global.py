# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import logging
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from .epoch import Epoch
from .estimator_helpers import logsumexp_fast as logsumexp
from .estimator_helpers import softmax
from .estimator_helpers import solve_Qp_p
from .estimator_per_window import WindowEstimator

logger = logging.getLogger(__name__)


class GlobalEstimator:

    #############
    # Interface #
    #############

    def propose_next_window(self, window_id: int, rung_id: int) -> int:
        return self._impl_propose_new_window(window_id, rung_id, require_movable=False)

    def propose_movable_window(self, window_id: int, rung_id: int) -> int:
        return self._impl_propose_new_window(window_id, rung_id, require_movable=True)

    def update_estimates_with_all_windows(self, in_warmup: bool, update_errors: bool, epoch: Epoch) -> dict:
        return self._impl_update_estimates_with_all_windows(in_warmup, update_errors, epoch)

    @property
    def global_Fk(self) -> NDArray:
        return self._global_Fk

    ##################
    # implementation #
    ##################

    def __init__(
        self,
        windows: list[list[int]],
        wink: list[list[int]],
        visit_control_eta: float,
        regularization_pi: float,
        window_estimators: list[WindowEstimator],
    ):
        self._SOLVER_ITERATIONS: int = 5000
        self._GLOBAL_SOLVER_TOLERANCE: float = 1e-5

        self._windows: list[list[int]] = windows
        self._wink: list[list[int]] = wink
        self._window_estimators: list[WindowEstimator] = window_estimators
        self._n_windows: int = len(window_estimators)
        self._n_rungs: int = len(wink)  # total number of rungs in all windows
        self._eta: float = visit_control_eta
        self._epsilon_pi: float = regularization_pi

        self.pj: NDArray = np.full(self._n_windows, 1.0 / self._n_windows, dtype=float)
        self.qk: NDArray = np.full(self._n_rungs, 1.0 / self._n_rungs, dtype=float)
        self._global_Fk: NDArray = np.zeros(self._n_rungs, dtype=float)  # F^o_k
        self._window_shifts: NDArray = np.zeros(self._n_windows, dtype=float)  # f_j
        self._expectations: NDArray = np.full(self._n_rungs, np.inf, dtype=float)  # reported F

        self._rung_errors: NDArray = np.zeros(self._n_rungs, dtype=float)
        self._pair_errors: dict[tuple[int, int], float] = {(0, self._n_rungs - 1): np.inf}  # only one pair

    def __repr__(self) -> str:

        def _str_long_list_float(floats, fmt: str, padding: int = 4) -> str:
            strs = []
            nlen = len(floats)
            nfloat = 10
            begin = 0
            while begin < nlen:
                end = min(begin + nfloat, nlen)
                s = " " * padding + " ".join(f"{f:{fmt}}" for f in floats[begin:end]) + "\n"
                strs.append(s)
                begin = end
            return "".join(strs)

        s = ""
        s = s + "  GlobalEstimator\n"
        if np.isfinite(self.global_Fk).all():
            s = s + f"    dF (visit-control): {self.global_Fk[-1]-self.global_Fk[0]:.4f}\n"
        if np.isfinite(self._expectations).all():
            s = s + f"    dF (reported): {self._expectations[-1]-self._expectations[0]:.4f}\n"
            s = s + f"    dF Error: {self._rung_errors[0]:.4f}\n"
            c = _str_long_list_float(
                [self._expectations[i + 1] - self._expectations[i] for i in range(self._n_rungs - 1)],
                fmt="10.2f",
                padding=6)
            s = s + f"    dF between rungs:\n{c}\n"
        c = _str_long_list_float(self.qk * self._n_rungs, fmt="10.4f", padding=6)
        s = s + f"    qk*{self._n_rungs}:\n{c}\n"
        c = _str_long_list_float(self._window_shifts, fmt="10.2f", padding=6)
        s = s + f"    fj (offset):\n{c}\n"
        c = _str_long_list_float(self.pj * len(self.pj), fmt="10.4f", padding=6)
        s = s + f"    pj*{len(self.pj)}:\n{c}\n"
        return s

    def _impl_propose_new_window(self, window_id: int, rung_id: int, require_movable: bool) -> int:
        default_answer = window_id
        we = self._window_estimators[window_id]
        if require_movable and not we.able_to_move:
            return default_answer
        wink = self._wink[rung_id]
        idx = wink.index(window_id)
        for i in range(idx, idx + len(wink)):
            pos = i % len(wink)
            jnew = wink[pos]
            if jnew != window_id:
                return jnew
        return default_answer

    def _compute_denom_by_window(self, gamma_by_window: list[NDArray], tilts_by_window: list[NDArray]) -> list[float]:
        return [float(np.sum(gamma_j * tilts_j)) for gamma_j, tilts_j in zip(gamma_by_window, tilts_by_window)]

    def _get_rung_window_count(self, good_windows: list[int], weights_by_window: list[NDArray],
                               use_log_gamma: bool) -> NDArray:
        predicate = lambda w: np.isfinite(w) if use_log_gamma else w > 0
        rung_window_count = np.zeros(self._n_rungs, dtype=int)
        for j in good_windows:
            for kidx, k in enumerate(self._windows[j]):
                if predicate(weights_by_window[j][kidx]):
                    rung_window_count[k] += 1
        return rung_window_count

    def _update_active_windows(self, active_rung_mask: NDArray) -> list[int]:
        # rung k is active if its gamma>0 in some window j
        # gamma>0 means log_gamma is finite
        # window j is active if (1) we[j] is initialized and (2) at least one rung in j is active
        active_window_mask1 = np.zeros(self._n_windows, dtype=bool)  # (n_windows,)
        active_window_mask2 = np.zeros(self._n_windows, dtype=bool)  # (n_windows,)
        for j, we in enumerate(self._window_estimators):
            if we.active:
                active_window_mask1[j] = True
        for k, is_active in enumerate(active_rung_mask):
            if is_active:
                for j in self._wink[k]:
                    active_window_mask2[j] = True

        return [j for j in range(self._n_windows) if active_window_mask1[j] and active_window_mask2[j]]

    def _get_Qij(self, active_windows: list[int], gamma_by_window: list[NDArray], tilts_by_window: list[NDArray],
                 denom_by_window: list[float]) -> NDArray:
        n_active_windows = len(active_windows)
        active_index = {j: idx for idx, j in enumerate(active_windows)}
        active_set = set(active_index)
        Qmatrix = np.zeros((n_active_windows, n_active_windows), dtype=float)
        for j in active_windows:
            denom_j = denom_by_window[j]
            if denom_j <= 0:
                continue
            gamma_j = gamma_by_window[j]
            o_j = tilts_by_window[j]
            for kidx, k in enumerate(self._windows[j]):
                weight = gamma_j[kidx] * o_j[kidx] / denom_j
                target_window = self.propose_next_window(j, k)
                target_window = target_window if target_window in active_set else j
                Qmatrix[active_index[target_window], active_index[j]] += weight
        return Qmatrix

    def _get_qk(self, pj: NDArray, active_windows: list[int], gamma_by_window: list[NDArray],
                tilts_by_window: list[NDArray], denom_by_window: list[float]) -> NDArray:
        qk = np.zeros(self._n_rungs, dtype=float)
        for j in active_windows:
            denom_j = denom_by_window[j]
            if denom_j <= 0:
                continue
            gamma_j = gamma_by_window[j]
            o_j = tilts_by_window[j]
            for kidx, k in enumerate(self._windows[j]):
                qk[k] += pj[j] * gamma_j[kidx] * o_j[kidx] / denom_j
        # refine qk
        if np.sum(qk) > 0:
            qk /= np.sum(qk)
        return qk

    def _refine_pj(self, qk: NDArray, active_windows: list[int], rung_window_count: NDArray) -> NDArray:
        pj = np.zeros(self._n_windows, dtype=float)
        for j in active_windows:
            for k in self._windows[j]:
                if rung_window_count[k] > 0:
                    pj[j] += qk[k] / rung_window_count[k]
        # refine again
        if np.sum(pj) > 0:
            pj /= np.sum(pj)
        return pj

    ####################################
    # global visit control free energy #
    ####################################

    def _solve_global_visit_control_fes(self, active_windows: list[int], active_rung_mask: NDArray,
                                        gamma_by_window: list[NDArray]) -> bool:

        def normalize_fj(fj: NDArray) -> NDArray:
            return fj - np.sum(self.pj * fj)

        def compute_onenorm(fi: NDArray, new_fi: NDArray) -> float:
            eta_plus_one = self._eta + 1.0
            grad = self.pj[active_windows] * -np.expm1((new_fi - fi)[active_windows] / eta_plus_one) / eta_plus_one
            return float(np.sum(np.abs(grad)))

        def compute_Fk_from_fj(fj: NDArray) -> NDArray:
            eta_plus_one = self._eta + 1.0
            global_fes = np.full(self._n_rungs, np.inf, dtype=float)
            for k in range(self._n_rungs):
                if not active_rung_mask[k]:
                    continue

                if self.qk[k] == 0:
                    continue

                terms = []
                for j in self._wink[k]:
                    if j not in active_windows:
                        continue
                    if k not in self._windows[j]:
                        continue
                    kidx = self._windows[j].index(k)
                    F_jk = self._window_estimators[j].F_all_epoch[kidx]
                    terms.append(
                        np.log(self.pj[j]) + (F_jk - fj[j]) / eta_plus_one + np.log(gamma_by_window[j][kidx]) -
                        np.log(self.qk[k]))
                if terms:
                    global_fes[k] = eta_plus_one * logsumexp(terms)
            return global_fes

        def compute_fj_from_Fk(global_fes: NDArray) -> NDArray:
            eta_plus_one = self._eta + 1.0
            fj = np.zeros(self._n_windows, dtype=float)
            for j in active_windows:
                terms = []
                for kidx, k in enumerate(self._windows[j]):
                    if active_rung_mask[k] and np.isfinite(global_fes[k]):
                        F_jk = self._window_estimators[j].F_all_epoch[kidx]
                        terms.append(np.log(gamma_by_window[j][kidx]) + (F_jk - global_fes[k]) / eta_plus_one)
                if terms:
                    fj[j] = eta_plus_one * logsumexp(terms)
            return fj

        fj = normalize_fj(self._window_shifts)
        global_fes = compute_Fk_from_fj(fj)
        onenorm_g = np.inf
        converged = False
        finite_new_fj = False
        finite_global_fes = False
        for _i in range(self._SOLVER_ITERATIONS):
            if converged:
                break
            new_fj = compute_fj_from_Fk(global_fes)
            onenorm_g = compute_onenorm(fj, new_fj)
            new_global_fes = compute_Fk_from_fj(new_fj)
            converged = onenorm_g <= self._GLOBAL_SOLVER_TOLERANCE
            finite_new_fj = np.isfinite(new_fj).all()
            finite_global_fes = np.isfinite(new_global_fes).all()
            fj = new_fj
            global_fes = new_global_fes
        logger.info("Visit Control "
                    f"Residual Converged: {converged} "
                    f"Finite fj: {finite_new_fj} "
                    f"Finite global Fk: {finite_global_fes} "
                    f"Number of Iterations: {_i} convergence: {onenorm_g:.6e} dF: {global_fes[-1]-global_fes[0]:.4f}")
        if finite_new_fj:
            self._window_shifts = fj
        if converged and finite_new_fj and finite_global_fes:
            self._global_Fk = global_fes
        return converged and finite_new_fj and finite_global_fes

    def _update_tss_weight(self, active_windows: list[int]):
        eta_over_one_plus_eta = self._eta / (1.0 + self._eta)
        eps = self._epsilon_pi
        for j in active_windows:
            we = self._window_estimators[j]
            log_gamma_j = we.log_gamma
            gamma_weights = np.exp(log_gamma_j)
            logits = log_gamma_j.copy()
            for kidx, k in enumerate(self._windows[j]):
                if np.isfinite(log_gamma_j[kidx]):
                    logits[kidx] += eta_over_one_plus_eta * (self.global_Fk[k] - we.F_all_epoch[kidx])

            infinite_logits = np.isposinf(logits)
            if infinite_logits.any():
                logits = np.where(infinite_logits, 0.0, -np.inf)

            weights = softmax(logits)
            weights = (1.0 - eps) * weights + eps * gamma_weights
            if np.isfinite(weights).all() and not np.isnan(weights).any():
                we._log_weights = np.log(weights)
            else:
                we._log_weights = we.log_gamma.copy()
                logger.error(f"Window {j} weights are not finite, using gamma")
        return

    ###############################
    # global reported free energy #
    ###############################

    def _solve_global_reported_fes(self, exclude_epoch: Optional[int] = None) -> NDArray:

        window_fes, gamma_by_window = self._window_values_for_error_estimates(exclude_epoch=exclude_epoch)
        active_windows: list[int] = [
            j for j, wfe in enumerate(window_fes) if wfe is not None and np.isfinite(wfe).all()
        ]
        if not active_windows:
            return np.full(self._n_rungs, np.inf, dtype=float)
        tilts_by_window: list[NDArray] = [np.ones_like(gamma_j) for gamma_j in gamma_by_window]
        denom_by_window: list[float] = self._compute_denom_by_window(gamma_by_window, tilts_by_window)

        pj = np.zeros_like(self.pj)
        qk = np.zeros_like(self.qk)

        Qmatrix = self._get_Qij(active_windows, gamma_by_window, tilts_by_window, denom_by_window)
        active_pj = solve_Qp_p(Qmatrix)
        for idx, j in enumerate(active_windows):
            pj[j] = active_pj[idx]
        qk = self._get_qk(pj, active_windows, gamma_by_window, tilts_by_window, denom_by_window)
        rung_window_count_reported = self._get_rung_window_count(active_windows, gamma_by_window, use_log_gamma=False)
        pj = self._refine_pj(qk, active_windows, rung_window_count_reported)

        active_rungs = [k for k in range(self._n_rungs) if qk[k] > 0]
        if not active_rungs:
            return np.full(self._n_rungs, np.inf, dtype=float)
        qk_safe = np.maximum(qk, np.finfo(float).eps)
        fe_rung = np.zeros(self._n_rungs, dtype=float)  # temporary variable
        for j in active_windows:
            winj = self._windows[j]
            for kidx, k in enumerate(winj):
                if qk[k] > 0:
                    fe_rung[k] += pj[j] * gamma_by_window[j][kidx] * window_fes[j][kidx] / qk_safe[k]

        n_active_windows = len(active_windows)
        active_index = {j: idx for idx, j in enumerate(active_windows)}
        A = np.zeros((n_active_windows + 1, n_active_windows), dtype=float)
        rhs = np.zeros(n_active_windows + 1, dtype=float)

        rung_to_local = [{k: kidx for kidx, k in enumerate(winj)} for winj in self._windows]
        for wi in active_windows:
            awi = active_index[wi]
            wini = self._windows[wi]
            for wj in active_windows:
                if wj <= wi:
                    continue
                awj = active_index[wj]
                winj = self._windows[wj]
                common_rungs = set(wini).intersection(set(winj))
                tij = 0.0
                for k in common_rungs:
                    rii = rung_to_local[wi][k]
                    rjj = rung_to_local[wj][k]
                    if qk[k] > 0:
                        tij += gamma_by_window[wi][rii] * gamma_by_window[wj][rjj] / qk_safe[k]
                A[awj, awi] += -tij * pj[wi]
                A[awi, awj] += -tij * pj[wj]

        for j in active_windows:
            aj = active_index[j]
            winj = self._windows[j]
            tij = 0.0
            for kidx, k in enumerate(winj):
                if qk[k] <= 0:
                    continue
                rhs[aj] += gamma_by_window[j][kidx] * (window_fes[j][kidx] - fe_rung[k])
                tij += pj[j] * gamma_by_window[j][kidx]**2 / qk_safe[k]
            A[aj, aj] += 1.0 - tij
            A[n_active_windows, aj] = pj[j]

        active_shifts = np.linalg.lstsq(A, rhs, rcond=None)[0]
        fe_rung_reported = np.full(self._n_rungs, np.inf, dtype=float)
        for k in active_rungs:
            fe_rung_reported[k] = 0.0
        for j in active_windows:
            winj = self._windows[j]
            shift_j = active_shifts[active_index[j]]
            for kidx, k in enumerate(winj):
                if qk[k] > 0:
                    fe_rung_reported[k] += (pj[j] * gamma_by_window[j][kidx] * (window_fes[j][kidx] - shift_j) /
                                            qk_safe[k])
        return fe_rung_reported

    def _update_errors(self, epoch: Epoch) -> None:

        def jackknife_epoch_weights() -> NDArray:
            counts = np.zeros(epoch.nepochs, dtype=float)
            for we in self._window_estimators:
                counts[:] += [de.cume_count for de in we._data_epochs]
            total = np.sum(counts)
            if total > 0:
                return counts / total
            else:
                return np.full_like(counts, 1.0 / len(counts), dtype=float)

        epoch_weights = jackknife_epoch_weights()
        positive_epochs = [(iep, weight) for iep, weight in enumerate(epoch_weights) if weight > 0.0]
        if len(positive_epochs) <= 1:
            self._rung_errors.fill(np.inf)
            for rung_pair in self._pair_errors:
                self._pair_errors[rung_pair] = np.inf
            return

        if not np.isfinite(self._expectations).all():
            self._rung_errors.fill(np.inf)
            for rung_pair in self._pair_errors:
                self._pair_errors[rung_pair] = np.inf
            return

        pairwise_delta_fe = {
            rung_pair: self._expectations[rung_pair[1]] - self._expectations[rung_pair[0]]
            for rung_pair in self._pair_errors
        }
        pair_error_sums = {rung_pair: 0.0 for rung_pair in self._pair_errors}
        rung_error_sums = np.zeros(self._n_rungs, dtype=float)
        overall_centered = self._expectations - np.mean(self._expectations)

        for iep, weight in positive_epochs:
            epoch_fes = self._solve_global_reported_fes(exclude_epoch=iep)
            if not np.isfinite(epoch_fes).all():
                self._rung_errors.fill(np.inf)
                for rung_pair in self._pair_errors:
                    self._pair_errors[rung_pair] = np.inf
                return

            factor = ((1.0 - weight)**2) / weight
            finite_epoch_fes = epoch_fes[np.isfinite(epoch_fes)]
            epoch_centered = epoch_fes - np.mean(finite_epoch_fes)
            rung_error_sums += factor * np.square(epoch_centered - overall_centered)

            for rung_pair in self._pair_errors:
                delta_fe = epoch_fes[rung_pair[1]] - epoch_fes[rung_pair[0]]
                pair_error_sums[rung_pair] += factor * np.square(pairwise_delta_fe[rung_pair] - delta_fe)

        epoch_scale = 1.0 / (len(positive_epochs) - 1)
        self._rung_errors = np.sqrt(rung_error_sums * epoch_scale)
        for rung_pair, error_sum in pair_error_sums.items():
            self._pair_errors[rung_pair] = float(np.sqrt(error_sum * epoch_scale))
        return

    def _window_values_for_error_estimates(self, exclude_epoch: Optional[int] = None):
        window_fes: list[Optional[NDArray]] = []
        gamma_by_window: list[NDArray] = []

        raw_gamma_by_window: list[NDArray] = []
        for we in self._window_estimators:
            cume_count, _, F_all_epoch, covar_Gk_sqrt = we._compute_values_from_epochs(low=0,
                                                                                       high=len(we._data_epochs),
                                                                                       exclude_epoch=exclude_epoch)
            if cume_count == 0:
                window_fes.append(None)
                raw_gamma_by_window.append(np.zeros(we._num_rungs, dtype=float))
                continue

            window_fes.append(F_all_epoch)
            raw_gamma_by_window.append(covar_Gk_sqrt)
        max_gamma = max((np.max(raw_gamma) for raw_gamma in raw_gamma_by_window), default=0.0)
        for we, raw_gamma in zip(self._window_estimators, raw_gamma_by_window):
            numer = ((1.0 - we._epsilon_gamma) * raw_gamma + we._epsilon_gamma * max_gamma) * we.rung_volumes
            denom = np.sum(numer)
            if denom > 0:
                gamma_by_window.append(numer / denom)
            else:
                nonzero_volume = we.rung_volumes > 0
                weights = np.zeros_like(we.rung_volumes, dtype=float)
                weights[nonzero_volume] = 1.0 / np.sum(nonzero_volume)
                gamma_by_window.append(weights)
        return window_fes, gamma_by_window

    def _impl_update_estimates_with_all_windows(self, in_warmup: bool, update_errors: bool, epoch: Epoch) -> dict:
        metrics = {
            "reported_df_kt": None,
            "reported_error_kt": None,
            "visit_control_df_kt": None,
        }
        initialized_covars = [we.covars_sqrt for we in self._window_estimators if we.initialized]
        if initialized_covars:
            max_G_sqrt = max(np.max(covar) for covar in initialized_covars)
        else:
            max_G_sqrt = 0.0
        for we in self._window_estimators:
            we.regularize_log_gamma(max_G_sqrt)

        rung_window_count = self._get_rung_window_count(
            [j for j, we in enumerate(self._window_estimators) if we.active],
            [we.log_gamma for we in self._window_estimators],
            use_log_gamma=True,
        )
        active_rung_mask = (rung_window_count > 0)
        active_windows: list[int] = self._update_active_windows(active_rung_mask)
        gamma_by_window: list[NDArray] = [np.exp(we.log_gamma) for we in self._window_estimators]
        tilts_by_window: list[NDArray] = [we.tilts_all_epoch for we in self._window_estimators]
        denom_by_window: list[float] = self._compute_denom_by_window(gamma_by_window, tilts_by_window)

        # update qk pj
        self.pj.fill(0.0)
        self.qk.fill(0.0)
        if not active_windows:
            for we in self._window_estimators:
                we._log_weights = we.log_gamma.copy()
            return metrics
        Qmatrix = self._get_Qij(active_windows, gamma_by_window, tilts_by_window, denom_by_window)
        active_pj = solve_Qp_p(Qmatrix)
        for idx, j in enumerate(active_windows):
            self.pj[j] = active_pj[idx]
        self.qk = self._get_qk(self.pj, active_windows, gamma_by_window, tilts_by_window, denom_by_window)
        self.pj = self._refine_pj(self.qk, active_windows, rung_window_count)
        invalid_qk = ((~np.isfinite(self.qk)) | (self.qk <= 1e-8))
        control_ready = not invalid_qk.any()
        copy_log_gamma = False
        if self._eta == 0.0:
            copy_log_gamma = True
        else:
            if in_warmup:
                copy_log_gamma = True
                logger.info("Skipping control as in warmup")
            elif not control_ready:
                copy_log_gamma = True
                logger.info("Skipping control as qk is not ready")
            else:
                converged = self._solve_global_visit_control_fes(active_windows, active_rung_mask, gamma_by_window)
                if converged:
                    metrics["visit_control_df_kt"] = float(self.global_Fk[-1] - self.global_Fk[0])
                    self._update_tss_weight(active_windows)
                    for j, we in enumerate(self._window_estimators):
                        if j not in active_windows:
                            we._log_weights = we.log_gamma.copy()
                else:
                    copy_log_gamma = True
        if copy_log_gamma:
            for we in self._window_estimators:
                we._log_weights = we.log_gamma.copy()

        # reported free energies

        self._expectations = self._solve_global_reported_fes(exclude_epoch=None)
        dF = self._expectations[-1] - self._expectations[0]
        metrics["reported_df_kt"] = float(dF)
        msg = f"dF/kT: {dF:.4f}"
        if update_errors:
            self._update_errors(epoch)
            for _, v in self._pair_errors.items():
                metrics["reported_error_kt"] = float(v)
                msg = msg + f" Error/kT: {v:.4f}"
                break
        logger.info(msg)
        return metrics
