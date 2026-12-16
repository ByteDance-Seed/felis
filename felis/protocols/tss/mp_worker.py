# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import logging
import os
import pickle
import signal
import time
from typing import Union

from openmm import Context
from openmm import Integrator
from openmm import Platform
from openmm import State
from openmm import System
from openmm.app import Topology
import openmm.unit as unit

from .mp_replica import MultiProcessReplica
from felis.configs import GKAB
from felis.configs import GKIntegrator
from felis.configs import GKTss
from felis.configs import GlobalKeys

logger = logging.getLogger(__name__)


class MultiProcessWorker:

    def __init__(self,
                 worker_id: int,
                 gk: GlobalKeys,
                 osys: Union[System, str],
                 otop: Union[Topology, str],
                 initpos,
                 initpbc,
                 rung_states: dict = None,
                 resume_update_id: int = None):
        # import inside __init__ to speed up the import
        from felis.utils.omm.omm_integrator import get_integrator

        self.worker_id: int = worker_id

        self.tssipt: GKTss = gk.tss
        self.intgipt: GKIntegrator = gk.integrator
        self.abipt: GKAB = gk.ab
        self.kT: float = self.intgipt.targetT_K * unit.kelvin * unit.MOLAR_GAS_CONSTANT_R / unit.kilojoule_per_mole

        if isinstance(osys, str):
            with open(osys, "rb") as f:
                osys = pickle.load(f)
        if isinstance(otop, str):
            with open(otop, "rb") as f:
                otop = pickle.load(f)
        if isinstance(initpos, str):
            with open(initpos, "rb") as f:
                initpos = pickle.load(f)
        if isinstance(initpbc, str):
            with open(initpbc, "rb") as f:
                initpbc = pickle.load(f)

        self.integrator: Integrator = get_integrator(gk)

        platform: Platform = None
        platform_properties: dict = None
        if gk.openmm.platform == "CUDA":
            platform = Platform.getPlatformByName(gk.openmm.platform)
            platform_properties = {"Precision": gk.openmm.precision}
        elif gk.openmm.platform in ("CPU", "Reference"):
            platform = Platform.getPlatformByName(gk.openmm.platform)
            platform_properties = {}
        else:
            raise ValueError(f"Unsupported platform: {gk.openmm.platform}")

        self.context: Context = Context(osys, self.integrator, platform, platform_properties)
        self.context.setPeriodicBoxVectors(*initpbc)
        self.context.setPositions(initpos)
        targetT_K = gk.integrator.targetT_K
        self.context.setVelocitiesToTemperature(targetT_K)
        state_from_file: State = self.get_openmm_state()

        self.replica_list: list[MultiProcessReplica] = []
        nworkers = self.tssipt.nworkers
        nreplicas = self.tssipt.nreplicas
        assert nreplicas >= nworkers
        distribute_plan = defaultdict(list)
        for irep in range(nreplicas):
            iwork = irep % nworkers
            distribute_plan[iwork].append(irep)
        iworker_plan = distribute_plan[worker_id]
        rung_states = {} if rung_states is None else rung_states
        for irep in iworker_plan:
            replica = MultiProcessReplica(
                replica_id=irep,
                worker_id=worker_id,
                tssipt=self.tssipt,
                ommstate=state_from_file,
                dirpath=gk.dir.trj,
                stem=gk.filename.stem,
                topo=otop,
                dt_ps=self.intgipt.dt_ps,
                dcd_interval=gk.openmm.checkpoint_interval,
                resume_update_id=resume_update_id,
            )
            restored = rung_states.get(irep)
            if restored is not None:
                j, k = restored
                if not 0 <= j < self.tssipt.J:
                    raise RuntimeError(f"Invalid restored window {j} for replica {irep}")
                if not 0 <= k < self.tssipt.K:
                    raise RuntimeError(f"Invalid restored rung {k} for replica {irep}")
                if k not in self.tssipt.windows[j]:
                    raise RuntimeError(f"Restored window {j} does not contain rung {k} for replica {irep}")
                replica.j, replica.k = j, k
            self.replica_list.append(replica)
        # set initial rung index to cuda context
        self._context_parameters: dict[str, float] = self.context.getParameters()
        self.rung_index_keyword: str = "replica_id"
        assert self.rung_index_keyword in self._context_parameters.keys()
        rep0 = self.replica_list[0]
        self.context.setPeriodicBoxVectors(*rep0.omm_box)
        self.context.setPositions(rep0.omm_pos)
        self.context.setVelocities(rep0.omm_vel)
        self.set_context_rung_index(self.replica_list[0].k)

        self._init_profile: dict = None

    def get_openmm_state(self) -> State:
        return self.context.getState(positions=True, velocities=True)

    def _impl_update_openmm_context_by_replica(self, replica: MultiProcessReplica):
        self.context.setPeriodicBoxVectors(*replica.omm_box)
        self.context.setPositions(replica.omm_pos)
        self.context.setVelocities(replica.omm_vel)

    def update_openmm_context_by_replica(self, replica: MultiProcessReplica):
        if len(self.replica_list) > 1:
            self._impl_update_openmm_context_by_replica(replica)

    def _impl_update_replica_by_openmm_context(self, replica: MultiProcessReplica):
        replica.set_by_openmm_state(self.get_openmm_state())

    def update_replica_by_openmm_context(self, replica: MultiProcessReplica):
        if len(self.replica_list) > 1:
            self._impl_update_replica_by_openmm_context(replica)

    def get_context_rung_index(self) -> int:
        return int(self.context.getParameter(self.rung_index_keyword))

    def set_context_rung_index(self, rung_index: int):
        self.context.setParameter(self.rung_index_keyword, rung_index)
        if "torsionLambda" in self._context_parameters:
            self.context.setParameter("torsionLambda", self.abipt.lambda_schedules["torsionLambda"][rung_index])
        if "reslam" in self._context_parameters:
            self.context.setParameter("reslam", self.abipt.lambda_schedules["reslam"][rung_index])

    def get_energy(self, rung_index: int) -> float:
        self.set_context_rung_index(rung_index)
        ommstate: State = self.context.getState(energy=True)
        potential_energy = ommstate.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        pv_term = 0.0
        if self.intgipt.npt:
            volume = ommstate.getPeriodicBoxVolume()  # nm^3
            pressure = self.intgipt.targetP_bar * unit.bar  # bar
            pv_term = pressure * volume * unit.AVOGADRO_CONSTANT_NA
            pv_term = pv_term.value_in_unit(unit.kilojoule_per_mole)
        return potential_energy + pv_term


_worker: MultiProcessWorker = None


def mp_worker_init(cfg: dict):
    global _worker  # pylint: disable=global-statement

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    init_perf = time.perf_counter()
    os.environ["CUDA_VISIBLE_DEVICES"] = cfg["CUDA_VISIBLE_DEVICES"]
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = cfg["CUDA_MPS_PIPE_DIRECTORY"]
    os.environ["CUDA_MPS_LOG_DIRECTORY"] = cfg["CUDA_MPS_LOG_DIRECTORY"]
    _worker = MultiProcessWorker(
        worker_id=cfg["worker_id"],
        gk=cfg["gk"],
        osys=cfg["osys"],
        otop=cfg["otop"],
        initpos=cfg["initpos"],
        initpbc=cfg["initpbc"],
        rung_states=cfg.get("rung_states"),
        resume_update_id=cfg.get("resume_update_id"),
    )
    init_perf = time.perf_counter() - init_perf
    _worker._init_profile = {
        "pid": os.getpid(),
        "worker_id": cfg["worker_id"],
        "initializer_seconds": init_perf,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "mps_pipe": os.environ.get("CUDA_MPS_PIPE_DIRECTORY"),
    }


def mp_worker_warmup() -> dict:
    return _worker._init_profile


@dataclass
class InterProcessResult_1:
    replica_id: int = None
    k: int = None
    j: int = None
    e_window: list[float] = None
    e_lr: list[float] = None


def mp_worker_run(steps: int, i_estimate: int, update_estimators: bool, write_output: bool, update_id: int):
    results = []
    for replica in _worker.replica_list:
        _worker.update_openmm_context_by_replica(replica)
        _worker.set_context_rung_index(replica.k)
        _worker.integrator.step(steps)

        rr = InterProcessResult_1()
        rr.replica_id = replica.replica_id
        rr.k = replica.k
        rr.j = replica.j

        j7 = replica.j
        k7list = _worker.tssipt.windows[j7]
        rr.e_window = []
        for k7a in k7list:
            rr.e_window.append(_worker.get_energy(k7a) / _worker.kT)

        rr.e_lr = [None, None]
        k7left, k7right = min(k7list) - 1, max(k7list) + 1
        if update_estimators:
            if k7left >= 0:
                rr.e_lr[0] = _worker.get_energy(k7left) / _worker.kT
            if k7right < _worker.tssipt.K:
                rr.e_lr[1] = _worker.get_energy(k7right) / _worker.kT

        results.append(rr)

        _worker.update_replica_by_openmm_context(replica)
        if write_output:
            if len(_worker.replica_list) > 1:
                replica.write_omm_state(update_id)
            else:
                replica.write_omm_state(update_id, _worker.get_openmm_state())

    return results


def mp_worker_set_new_rung_window(new_rung_window_results: dict[int, InterProcessResult_1], update_rung: bool,
                                  update_window: bool):
    for replica in _worker.replica_list:
        new_params = new_rung_window_results[replica.replica_id]
        if update_rung and new_params.k is not None:
            replica.k = new_params.k
        if update_window and new_params.j is not None:
            replica.j = new_params.j


class MultiProcessWorkerPool:

    def __init__(self, worker_configs: list[dict], mp_context):
        self.executors = [
            ProcessPoolExecutor(max_workers=1,
                                mp_context=mp_context,
                                initializer=mp_worker_init,
                                initargs=(worker_config,)) for worker_config in worker_configs
        ]

    def shutdown(self):
        for executor in self.executors:
            executor.shutdown(wait=True, cancel_futures=True)

    def terminate(self):
        processes = []
        for executor in self.executors:
            if executor._processes is not None:
                processes.extend(executor._processes.values())
        for process in processes:
            if process.is_alive():
                process.terminate()
        for executor in self.executors:
            executor.shutdown(wait=True, cancel_futures=True)

    def exec_warmup(self):
        warmup_start = time.perf_counter()
        futures = [executor.submit(mp_worker_warmup) for executor in self.executors]
        for future in futures:
            res = future.result()
            s = "Worker Initialization Profile\n\n"
            for k, v in res.items():
                if isinstance(v, float):
                    s = s + f"  {k}: {v:.4f}\n"
                else:
                    s = s + f"  {k}: {v}\n"
            logger.info(s)
        warmup_seconds = time.perf_counter() - warmup_start
        logger.info(f"Warmup time (s): {warmup_seconds:.4f}\n")

    def submit_run(self, *, steps: int, i_estimate: int, update_estimators: bool, write_output: bool, update_id: int):
        return [
            executor.submit(
                mp_worker_run,
                steps=steps,
                i_estimate=i_estimate,
                update_estimators=update_estimators,
                write_output=write_output,
                update_id=update_id,
            ) for executor in self.executors
        ]

    def submit_set_new_rung_window(
        self,
        *,
        new_rung_window_results: dict[int, InterProcessResult_1],
        update_rung: bool,
        update_window: bool,
    ):
        return [
            executor.submit(
                mp_worker_set_new_rung_window,
                new_rung_window_results=new_rung_window_results,
                update_rung=update_rung,
                update_window=update_window,
            ) for executor in self.executors
        ]
