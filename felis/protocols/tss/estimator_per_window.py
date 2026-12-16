# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

from typing import Optional

import numpy as np
from numpy.typing import NDArray

from .epoch import Epoch
from .estimator_helpers import categorical_sample
from .estimator_helpers import logsumexp
from .estimator_helpers import logsumexp_with_coeff
from .estimator_helpers import PerEpochVariables
from .estimator_helpers import PerReplicaIncrement
from .estimator_helpers import softmax
from .estimator_helpers import uniform


class WindowEstimator:

    #############
    # Interface #
    #############

    @property
    def rung_volumes(self) -> NDArray:
        return self._rung_volumes

    @property
    def log_gamma(self) -> NDArray:
        return self._log_gamma

    @property
    def log_pi(self) -> NDArray:
        return self._log_weights

    @property
    def log_weights(self) -> NDArray:
        return self._log_weights

    @property
    def F_all_epoch(self) -> NDArray:
        return self._F_all_epoch

    @property
    def tilts_all_epoch(self) -> NDArray:
        return self._tilts_all_epoch

    @property
    def covars_sqrt(self) -> NDArray:
        return self._covar_Gk_sqrt

    @property
    def initialized(self) -> bool:
        return bool(np.isfinite(self.F_all_epoch).all())

    @property
    def active(self) -> bool:
        return self.initialized and np.any(
            np.isfinite(self._log_gamma) & np.isfinite(self.tilts_all_epoch) & (self.tilts_all_epoch > 0.0))

    def clear_increment_cache(self):
        return self._impl_clear_increment_cache()

    def setup_new_epoch(self, epoch: Epoch):
        return self._impl_setup_new_epoch(epoch)

    def regularize_log_gamma(self, max_G_sqrt: float) -> None:
        return self._impl_regularize_log_gamma(max_G_sqrt)

    def propose_new_rung(self, in_warmup: bool, require_active: bool, energies: list[float]) -> Optional[int]:
        return self._impl_propose_new_rung_gibbs(in_warmup, require_active, energies)

    def add_count(self, rung: int, replica_id: int) -> None:
        return self._impl_add_count(rung, replica_id)

    def receive_energies(self, energies: list[float], e_lr: list[float], replica_id: int) -> None:
        return self._impl_receive_energies(energies, e_lr, replica_id)

    def update_local_estimates(self, t: int, epoch: Epoch) -> None:
        return self._impl_update_local_estimates(t, epoch)

    ##################
    # implementation #
    ##################

    def __init__(
        self,
        window: list[int],
        rung_volumes: list[float],
        nreplicas: int,
        regularization_gamma: float,
        coordinate_invariant: bool,
        nepochs: int,
    ):
        self._window: list[int] = [w for w in window]
        self._num_rungs: int = len(window)
        self._min_rung_index: int = min(window)
        assert self._num_rungs >= 2
        kmin, kmax = min(window), max(window) + 1
        self._rung_volumes: NDArray = np.array(rung_volumes[kmin:kmax], dtype=float)
        self._nreplicas: int = nreplicas
        self._epsilon_gamma: float = regularization_gamma
        self._coordinate_invariant: bool = coordinate_invariant

        self._log_gamma: NDArray = np.log(self._rung_volumes / np.sum(self._rung_volumes))  # log gamma
        self._log_weights: NDArray = self._log_gamma.copy()  # log pi
        self._F_all_epoch: NDArray = np.full(self._num_rungs, np.inf, dtype=float)
        self._tilts_all_epoch: NDArray = np.ones(self._num_rungs, dtype=float)
        self._covar_Gk_sqrt: NDArray = None

        self._data_incr: list[PerReplicaIncrement] = [
            PerReplicaIncrement(
                num_rungs=self._num_rungs,
                min_rung_index=self._min_rung_index,
            ) for _ir in range(nreplicas)
        ]  # current epoch (nreplicas,)
        self._data_epochs: list[PerEpochVariables] = [
            PerEpochVariables(num_rungs=self._num_rungs,) for _ie in range(nepochs)
        ]  # (nepochs,)

        self._able_to_move: bool = False

    def __repr__(self) -> str:
        s = ""
        s = s + f"    coordinate invariant: {self._coordinate_invariant}\n"
        s = s + f"    initialized: {self.initialized}\n"
        c = " ".join([f"{x}" for x in self._window])
        s = s + f"    rung indices: {c}\n"
        c = " ".join([f"{x}" for x in self.rung_volumes])
        s = s + f"    rung volume: {c}\n"
        if self.initialized:
            c = " ".join([f"{x:.4f}" for x in self.F_all_epoch])
            s = s + f"    F: {c}\n"
            c = " ".join([f"{self._F_all_epoch[i+1]-self._F_all_epoch[i]:.4f}" for i in range(self._num_rungs - 1)])
            s = s + f"    dF between Windows: {c}\n"
            c = " ".join([f"{x:.4f}" for x in self.tilts_all_epoch])
            s = s + f"    tilts: {c}\n"
        return s

    @property
    def able_to_move(self) -> bool:
        return self._able_to_move

    def _impl_clear_increment_cache(self):
        for data0 in self._data_incr:
            data0.clear()

    def _impl_setup_new_epoch(self, epoch: Epoch):
        if epoch.overflowed:
            self._data_epochs.pop(0)
            self._data_epochs.append(PerEpochVariables(self._num_rungs))

    def _compute_values_from_epochs(
        self,
        low: int,
        high: int,
        exclude_epoch: Optional[int] = None,
    ) -> tuple[int, NDArray, NDArray, NDArray]:
        epoch_indices = [idx for idx in range(low, high) if idx != exclude_epoch]

        cume_count_all_epoch: int = sum(self._data_epochs[idx].cume_count for idx in epoch_indices)
        cume_rung_count_all_epoch: int = sum(self._data_epochs[idx].cume_rung_count for idx in epoch_indices)
        if cume_rung_count_all_epoch == 0:
            tilts_all_epoch = np.ones(self._num_rungs, dtype=float)
        else:
            cume_NTilt_all_epoch: NDArray = np.sum([self._data_epochs[idx].cume_NTilt for idx in epoch_indices], axis=0)
            tilts_all_epoch = cume_NTilt_all_epoch / cume_rung_count_all_epoch

        if cume_count_all_epoch == 0:
            F_all_epoch = np.full(self._num_rungs, np.inf, dtype=float)
            covar_Gk_sqrt = np.ones(self._num_rungs, dtype=float)
        else:
            log_cume_count_all_epoch: float = np.log(cume_count_all_epoch)
            cume_log_NZ_all_epoch: NDArray = logsumexp([self._data_epochs[idx].cume_log_NZ for idx in epoch_indices],
                                                       axis=0)
            F_all_epoch = log_cume_count_all_epoch - cume_log_NZ_all_epoch
            if self._coordinate_invariant:
                expo_cume_log_NZmu1_all_epoch, sign_cume_log_NZmu1_all_epoch = logsumexp_with_coeff(
                    expoents=[self._data_epochs[idx].expo_cume_log_NZmu1 for idx in epoch_indices],
                    coefficients=[self._data_epochs[idx].sign_cume_log_NZmu1 for idx in epoch_indices],
                    axis=0,
                )
                log_cume_NZmu2_all_epoch = logsumexp([self._data_epochs[idx].cume_log_NZmu2 for idx in epoch_indices],
                                                     axis=0)
                mu1 = (np.exp(expo_cume_log_NZmu1_all_epoch + F_all_epoch - log_cume_count_all_epoch) *
                       sign_cume_log_NZmu1_all_epoch)
                mu2 = np.exp(log_cume_NZmu2_all_epoch + F_all_epoch - log_cume_count_all_epoch)
                covar_Gk = np.maximum(mu2 - mu1 * mu1, 0.0)
                covar_Gk_sqrt = np.sqrt(covar_Gk)
            else:
                covar_Gk_sqrt = np.ones(self._num_rungs, dtype=float)
        return cume_count_all_epoch, tilts_all_epoch, F_all_epoch, covar_Gk_sqrt

    def _impl_regularize_log_gamma(self, max_G_sqrt: float) -> None:
        if not self._coordinate_invariant:
            self._log_gamma = np.log(self._rung_volumes / np.sum(self._rung_volumes))
            return

        eps = self._epsilon_gamma
        numer = ((1.0 - eps) * self._covar_Gk_sqrt + eps * max_G_sqrt) * self._rung_volumes
        denom = np.sum(numer)
        if denom > 0:
            self._log_gamma = np.log(numer / denom)
        else:
            nonzero_volume = self._rung_volumes > 0
            weights = np.zeros_like(self._rung_volumes, dtype=float)
            weights[nonzero_volume] = 1.0 / np.sum(nonzero_volume)
            self._log_gamma = np.full_like(weights, -np.inf, dtype=float)
            self._log_gamma[nonzero_volume] = np.log(weights[nonzero_volume])

    def _impl_propose_new_rung_gibbs(self, in_warmup: bool, require_active: bool,
                                     energies: list[float]) -> Optional[int]:
        self._able_to_move = True  # still allow moving to new window while keeping the rung index
        if not self.initialized or (require_active and not self.active):
            self._able_to_move = False
            return None
        elif in_warmup:
            return None

        foo = self._log_weights + self._F_all_epoch - np.array(energies)
        prob = softmax(foo)
        rand = uniform(0.0, 1.0)
        newidx = categorical_sample(rand, prob)
        return self._window[newidx]

    def _impl_add_count(self, rung: int, replica_id: int) -> None:
        self._data_incr[replica_id].current_count += 1
        if self.initialized:
            rung_pos = rung - self._min_rung_index
            self._data_incr[replica_id].current_rung_count[rung_pos] += 1

    def _impl_receive_energies(self, energies: list[float], e_lr: list[float], replica_id: int) -> None:
        self._data_incr[replica_id].current_energies = np.array(energies)
        self._data_incr[replica_id].current_energies_left_right = e_lr

    def _impl_update_local_estimates(self, t: int, epoch: Epoch) -> None:
        iepoch = epoch.n(t)
        high = iepoch + 1
        low = epoch.n(epoch.alpha * t)
        de = self._data_epochs[iepoch]

        # current-epoch, all-replica

        expo = []
        coeff1 = []
        coeff2 = []
        for ir in range(self._nreplicas):
            data0 = self._data_incr[ir]
            if data0.current_count == 0:
                continue

            de.cume_count += data0.current_count
            if not (data0.current_rung_count == 0).all():
                de.cume_rung_count += 1
                de.cume_NTilt += data0.current_rung_count / np.exp(self.log_gamma)

            log_denom = 0.0
            if self.initialized:
                log_denom = logsumexp(self.log_weights + self.F_all_epoch - data0.current_energies)
            incr_log_NZ: NDArray = -data0.current_energies - log_denom
            expo.append(incr_log_NZ)
            if self._coordinate_invariant:
                deriv = data0.compute_energy_derivatives()
                deriv_sq = deriv * deriv
                coeff1.append(deriv)
                coeff2.append(deriv_sq)
        if expo:
            de.cume_log_NZ = logsumexp([de.cume_log_NZ, logsumexp(expo, axis=0)], axis=0)
            if self._coordinate_invariant:
                expo_mu1, sign_mu1 = logsumexp_with_coeff(expo, coeff1, axis=0)
                de.expo_cume_log_NZmu1, de.sign_cume_log_NZmu1 = logsumexp_with_coeff(
                    expoents=[de.expo_cume_log_NZmu1, expo_mu1],
                    coefficients=[de.sign_cume_log_NZmu1, sign_mu1],
                    axis=0)
                expo_mu2, _signmu2 = logsumexp_with_coeff(expo, coeff2, axis=0)
                de.cume_log_NZmu2 = logsumexp([de.cume_log_NZmu2, expo_mu2], axis=0)

        self.clear_increment_cache()

        # all-epoch, all-replica

        _cume_count_all_epoch, self._tilts_all_epoch, self._F_all_epoch, self._covar_Gk_sqrt = self._compute_values_from_epochs(
            low=low, high=high, exclude_epoch=None)

        return
