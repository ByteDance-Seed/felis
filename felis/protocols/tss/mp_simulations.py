# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

from copy import deepcopy
import datetime
import logging
import multiprocessing as mp
from pathlib import Path
import pickle
import tempfile
import time
from typing import TYPE_CHECKING

from .checkpointing import checkpoint_interval_updates
from .epoch import Epoch
from .estimator import GlobalEstimator
from .estimator import WindowEstimator
from .mp_gpu import CudaMpsHandle
from .run_metadata import build_run_metadata
from .run_metadata import validate_resume_metadata
from .tss_db import RungStateStore
from felis.configs import GKTss
from felis.configs import GlobalKeys
from felis.utils.cuda_tools import get_visible_cuda_devices

if TYPE_CHECKING:
    from .mp_worker import InterProcessResult_1
    from .mp_worker import MultiProcessWorkerPool

logger = logging.getLogger(__name__)


class MultiProcessSimulations:

    def __init__(self,
                 gk: GlobalKeys = None,
                 n_completed_updates: int = None,
                 elapsed_second: float = None,
                 epoch: Epoch = None,
                 window_estimators: list[WindowEstimator] = None,
                 global_estimator: GlobalEstimator = None,
                 run_metadata: dict = None):

        # always initialize from global keys
        self.gk: GlobalKeys = None
        self.tssipt: GKTss = None
        self.gpus: list[CudaMpsHandle] = []
        self.worker_pool: "MultiProcessWorkerPool" = None
        self.run_metadata = deepcopy(run_metadata)
        if gk is not None:
            self.run_metadata = build_run_metadata(gk)
            self.init_by_gk(gk)

        # subject to recovering from checkpoint
        self.n_completed_updates: int = n_completed_updates
        self.warmup_adjusted_elapsed_second: float = elapsed_second
        self.epoch: Epoch = epoch
        self.window_estimators: list[WindowEstimator] = window_estimators
        self.global_estimator: GlobalEstimator = global_estimator
        self._init_none_estimators()

    def __repr__(self) -> str:
        s = "\n"
        for idx, we in enumerate(self.window_estimators):
            s = s + f"  WindowEstimator {idx}\n"
            s = s + we.__repr__()
        s = s + self.global_estimator.__repr__()
        s = s + f"  n_completed_updates: {self.n_completed_updates}\n"
        c0 = str(datetime.timedelta(seconds=round(self.warmup_adjusted_elapsed_second, 2)))
        s = s + f"  Elapsed: {c0}\n"
        s = s + self.epoch.__repr__()
        return s

    def init_by_gk(self, gk: GlobalKeys, rung_states=None, resume_update_id: int = None):
        from felis.utils.omm.omm_system import get_initial_pos_pbc
        from felis.utils.omm.omm_system import get_system_topology

        self.gk = gk
        self.tssipt = gk.tss
        osys, otop = get_system_topology(gk,
                                         enable_perturb_nonbonded=True,
                                         customLambdaSchedules=gk.ab.lambda_schedules)
        initpos, initpbc = get_initial_pos_pbc(gk)
        self._setup_ngpus()
        self._setup_workers(
            osys,
            otop,
            initpos,
            initpbc,
            rung_states=rung_states,
            resume_update_id=resume_update_id,
        )

    def _init_none_estimators(self):
        if self.n_completed_updates is not None and self.warmup_adjusted_elapsed_second is not None and self.epoch is not None and self.window_estimators is not None and self.global_estimator is not None:
            return

        self.n_completed_updates = 0
        self.warmup_adjusted_elapsed_second = 0.0
        self.epoch = Epoch(nepochs=self.tssipt.nepochs, forget_ratio=self.tssipt.forget_ratio_alpha, t_base=0)
        self.window_estimators = [
            WindowEstimator(
                window=w,
                rung_volumes=self.tssipt.rung_volumes,
                nreplicas=self.tssipt.nreplicas,
                regularization_gamma=self.tssipt.regularization_gamma,
                coordinate_invariant=bool(self.tssipt.coordinate_invariant),
                nepochs=self.epoch.nepochs,
            ) for w in self.tssipt.windows
        ]
        self.global_estimator = GlobalEstimator(
            windows=self.tssipt.windows,
            wink=self.tssipt.wink,
            visit_control_eta=self.tssipt.visit_control_eta,
            regularization_pi=self.tssipt.regularization_pi,
            window_estimators=self.window_estimators,
        )

    @classmethod
    def _require_replica_checkpoints(cls, gk: GlobalKeys, update_id: int) -> None:
        from .mp_replica import MultiProcessReplica

        missing = [
            str(MultiProcessReplica.checkpoint_path(gk.dir.trj, gk.filename.stem, replica_id, update_id))
            for replica_id in range(gk.tss.nreplicas)
            if not MultiProcessReplica.checkpoint_path(gk.dir.trj, gk.filename.stem, replica_id, update_id).is_file()
        ]
        if missing:
            raise RuntimeError(f"Missing replica checkpoint files required for TSS resume: {missing}")

    @classmethod
    def from_global_keys(cls, gk: GlobalKeys):
        checkpoint_interval_updates(gk.openmm.checkpoint_interval, gk.integrator.nstep_per_snapshot)
        from .mp_replica import MultiProcessReplica

        db_path = RungStateStore.rung_state_path(gk.dir.trj, gk.filename.stem)
        if not gk.openmm.resume:
            existing = MultiProcessReplica.existing_state_files(gk.dir.trj, gk.filename.stem)
            # Refuse even empty/corrupt databases and leftover SQLite sidecars;
            # never open a writer or silently truncate outputs in fresh-run mode.
            for suffix in ("", "-wal", "-shm", "-journal"):
                path = Path(f"{db_path}{suffix}")
                if path.exists():
                    existing.append(path)
            if existing:
                raise RuntimeError(f"TSS openmm.resume=False but output already exists: {existing}. "
                                   "Use a fresh output directory or filename.stem, or enable resume.")
        store = RungStateStore(db_path)
        try:
            stored = store.load_latest_tss_state()
            if stored is not None:
                update_id, state = stored
                if state["n_completed_updates"] != update_id:
                    raise RuntimeError(f"TSS state update mismatch: row={update_id}, "
                                       f"state={state['n_completed_updates']}")
                metadata = validate_resume_metadata(state.get("run_metadata"), gk, update_id)
                rung_states = store.load_update(update_id, gk.tss.nreplicas)
                cls._require_replica_checkpoints(gk, update_id)
                obj = cls.from_state(state)
                obj.run_metadata = metadata
                store.delete_after(update_id)
                obj.init_by_gk(gk, rung_states=rung_states, resume_update_id=update_id)
                return obj
            if store.has_rung_states():
                raise RuntimeError(
                    f"Rung states exist in {db_path}, but no TSS state is available; use a fresh output directory")
            existing_state_files = MultiProcessReplica.existing_state_files(gk.dir.trj, gk.filename.stem)
            if existing_state_files:
                raise RuntimeError(
                    f"Replica checkpoint or trajectory files exist without TSS state: {existing_state_files}")
            store.reset()
        finally:
            store.close()

        logger.info("Creating new simulation instance")
        return cls(gk)

    @classmethod
    def from_state(cls, state: dict):
        obj = cls.__new__(cls)
        obj.__setstate__(state)
        return obj

    @property
    def ngpus(self):
        return len(self.gpus)

    def _setup_ngpus(self):
        avail_gpus = get_visible_cuda_devices()
        navail = len(avail_gpus)
        if navail == 0:
            raise ValueError("No visible GPU found")
        for gpu_id in avail_gpus:
            self.gpus.append(CudaMpsHandle(gpu_id=gpu_id))

    def _setup_workers(self, osys, otop, initpos, initpbc, rung_states=None, resume_update_id: int = None):
        from .mp_worker import MultiProcessWorkerPool

        tmp_root = Path(self.gk.openmm.tmp_directory)
        tmp_root.mkdir(parents=True, exist_ok=True)
        tmp_path = Path(tempfile.mkdtemp(prefix="felis-tss", dir=tmp_root))
        pkl_sys = tmp_path / "setup_sys.pkl"
        pkl_top = tmp_path / "setup_top.pkl"
        pkl_initpos = tmp_path / "setup_initpos.pkl"
        pkl_initpbc = tmp_path / "setup_initpbc.pkl"
        with open(pkl_sys, "wb") as fpklsys:
            pickle.dump(osys, fpklsys)
        with open(pkl_top, "wb") as fpkltop:
            pickle.dump(otop, fpkltop)
        with open(pkl_initpos, "wb") as fpklinitpos:
            pickle.dump(initpos, fpklinitpos)
        with open(pkl_initpbc, "wb") as fpklinitpbc:
            pickle.dump(initpbc, fpklinitpbc)
        logger.info(f"Writing pickle files for worker setup to {tmp_path}")
        nworkers = self.tssipt.nworkers
        rung_states = {} if rung_states is None else rung_states
        mp_context = mp.get_context("spawn")
        worker_configs = []
        for iwork in range(nworkers):
            igpu = iwork % self.ngpus
            task = self.gpus[igpu].to_dict()
            task["worker_id"] = iwork
            task["gk"] = self.gk
            task["osys"] = str(pkl_sys)
            task["otop"] = str(pkl_top)
            task["initpos"] = str(pkl_initpos)
            task["initpbc"] = str(pkl_initpbc)
            task["resume_update_id"] = resume_update_id
            task["rung_states"] = {
                replica_id: state for replica_id, state in rung_states.items() if replica_id % nworkers == iwork
            }
            worker_configs.append(task)
            logger.info(f"GPU={igpu} Worker={iwork}")
        self.worker_pool = MultiProcessWorkerPool(
            worker_configs=worker_configs,
            mp_context=mp_context,
        )

    def __getstate__(self):
        return {
            "n_completed_updates": self.n_completed_updates,
            "warmup_adjusted_elapsed_second": self.warmup_adjusted_elapsed_second,
            "epoch": self.epoch,
            "window_estimators": self.window_estimators,
            "global_estimator": self.global_estimator,
            "run_metadata": deepcopy(self.run_metadata),
        }

    def __setstate__(self, state):
        self.__init__(
            None,
            state["n_completed_updates"],
            state["warmup_adjusted_elapsed_second"],
            state["epoch"],
            state["window_estimators"],
            state["global_estimator"],
            state.get("run_metadata"),
        )

    def run(self):
        from .mp_replica import MultiProcessReplica

        store = RungStateStore(RungStateStore.rung_state_path(self.gk.dir.trj, self.gk.filename.stem))
        interrupted = False
        try:
            n_rung_updates: int = self.gk.integrator.nsnapshots
            steps: int = self.gk.integrator.nstep_per_snapshot
            checkpoint_updates = checkpoint_interval_updates(self.gk.openmm.checkpoint_interval, steps)

            # An extension must not restart or lengthen the original warmup.
            warmup_updates = self.run_metadata["warmup_updates"]

            self.worker_pool.exec_warmup()
            logger.info(f"Number of previously completed updates: {self.n_completed_updates}")
            logger.info(f"Number of total updates: {n_rung_updates}")
            n_start = self.n_completed_updates
            previous_total_seconds: float = self.warmup_adjusted_elapsed_second
            for i_update in range(n_start, n_rung_updates):
                in_warmup = i_update < warmup_updates
                n_update = i_update + 1
                timer_start = time.perf_counter()
                is_last_update: bool = n_update == n_rung_updates
                write_pkl: bool = (n_update % checkpoint_updates == 0) or is_last_update
                write_trj: bool = write_pkl
                update_estimators: bool = True
                metrics = {
                    "reported_df_kt": None,
                    "reported_error_kt": None,
                    "visit_control_df_kt": None,
                }
                i_estimate: int = i_update
                update_errors: bool = False
                if update_estimators:
                    if self.epoch.need_update(i_estimate):
                        self.epoch.update_tau(i_estimate)
                        for we in self.window_estimators:
                            we.setup_new_epoch(self.epoch)
                    update_errors = self.epoch.need_update(i_estimate + 1)

                futures = self.worker_pool.submit_run(
                    steps=steps,
                    i_estimate=i_estimate,
                    update_estimators=update_estimators,
                    write_output=write_trj,
                    update_id=n_update,
                )
                result_dict_by_replica: dict[int, InterProcessResult_1] = dict()
                for future in futures:
                    result_list: list[InterProcessResult_1] = future.result()
                    for rr in result_list:
                        result_dict_by_replica[rr.replica_id] = rr
                timer_run = time.perf_counter()

                # propose new rung based on the information from previous steps
                new_rung_results = self.propose_new_rung_for_all_replicas(in_warmup, result_dict_by_replica)
                # set new rung
                futures = self.worker_pool.submit_set_new_rung_window(
                    new_rung_window_results=new_rung_results,
                    update_rung=(True and not in_warmup),
                    update_window=False,
                )
                for future in futures:
                    _res = future.result()
                timer_new_rung = time.perf_counter()

                timer_perwindow = time.perf_counter()
                timer_global = time.perf_counter()
                timer_new_window = time.perf_counter()
                if update_estimators:
                    # update window estimators
                    for replica_id in result_dict_by_replica.keys():
                        # energies, new rung, old window
                        rold = result_dict_by_replica[replica_id]
                        rnew = new_rung_results[replica_id]
                        we: WindowEstimator = self.window_estimators[rold.j]
                        we.add_count(rnew.k, replica_id)
                        we.receive_energies(rold.e_window, rold.e_lr, replica_id)
                    for we in self.window_estimators:
                        we.update_local_estimates(i_estimate, self.epoch)
                    timer_perwindow = time.perf_counter()
                    # update global estimator
                    metrics = self.global_estimator.update_estimates_with_all_windows(in_warmup=in_warmup,
                                                                                      update_errors=update_errors,
                                                                                      epoch=self.epoch)
                    timer_global = time.perf_counter()

                    # propose new window
                    new_window_results = self.propose_new_window_for_all_replicas(new_rung_results)
                    # set new window
                    futures = self.worker_pool.submit_set_new_rung_window(
                        new_rung_window_results=new_window_results,
                        update_rung=False,
                        update_window=True,
                    )
                    for future in futures:
                        _res = future.result()
                    timer_new_window = time.perf_counter()

                store.append_update(
                    n_update,
                    {
                        replica_id: (result.j, result.k) for replica_id, result in new_window_results.items()
                    },
                    self.tssipt.nreplicas,
                )
                store.append_metrics(n_update, metrics)
                self.n_completed_updates = n_update
                if write_pkl:
                    logger.info(f"Saving the state at {n_update}")
                    store.flush(n_update, self.__getstate__())
                    MultiProcessReplica.delete_checkpoint_generations_except(
                        self.gk.dir.trj,
                        self.gk.filename.stem,
                        n_update,
                    )
                timer_pickle = time.perf_counter()
                logger.info("Profiling:\n"
                            f"  Run(s):           {timer_run - timer_start:.4f}"
                            f"  NewRung(s):       {timer_new_rung - timer_run:.4f}"
                            f"  PerWindow(s):     {timer_perwindow - timer_new_rung:.4f}\n"
                            f"  Global(s):        {timer_global - timer_perwindow:.4f}"
                            f"  NewWindow(s):     {timer_new_window - timer_global:.4f}"
                            f"  Pickling(s):      {timer_pickle - timer_new_window:.4f}")

                seconds_elapsed = time.perf_counter() - timer_start
                if i_update == n_start:
                    self.warmup_adjusted_elapsed_second = previous_total_seconds + seconds_elapsed
                else:
                    m_update = n_update - n_start
                    scale1 = float(m_update) / (m_update - 1)
                    scale2 = (1.0 / (m_update - 1))**2
                    scale3 = 1 - scale2
                    self.warmup_adjusted_elapsed_second = scale1 * seconds_elapsed + scale2 * previous_total_seconds + scale3 * self.warmup_adjusted_elapsed_second

                projected_total_seconds = self.warmup_adjusted_elapsed_second * float(
                    n_rung_updates) / self.n_completed_updates
                total_simulation_ps = n_rung_updates * steps * self.gk.integrator.dt_ps
                projected_ns_day = 24 * 3.6 * total_simulation_ps / projected_total_seconds

                if i_update == n_start:
                    progress_msg = (f"Progress: {self.n_completed_updates}/{n_rung_updates} "
                                    f"FirstUpdate(s): {seconds_elapsed:.4f}")
                    logger.info(progress_msg)
                else:
                    c0 = str(datetime.timedelta(seconds=round(self.warmup_adjusted_elapsed_second, 2)))
                    c1 = str(datetime.timedelta(seconds=round(projected_total_seconds, 2)))
                    progress_msg = (f"Progress: {self.n_completed_updates}/{n_rung_updates} "
                                    f"Current(s): {seconds_elapsed:.4f} "
                                    f"Elapsed: {c0} "
                                    f"Est.Total: {c1} "
                                    f"Est.WallClockSpeed(ns/day): {projected_ns_day:.4f}")
                    logger.info(progress_msg)

                    ngpus = len(self.gpus)
                    gpu_thruput = self.tssipt.nreplicas * projected_ns_day / (24 * ngpus)
                    progress_msg = (f"Progress: {self.n_completed_updates}/{n_rung_updates} "
                                    f"nreplicas: {self.tssipt.nreplicas} ngpus: {ngpus} "
                                    f"Throughput([replica*ns]/[GPU*h]): {gpu_thruput:.4f}")
                    logger.info(progress_msg)
                logger.info("----------------------------------------")
        except KeyboardInterrupt:
            interrupted = True
            logger.warning("Keyboard interrupt: terminating TSS workers")
            self.worker_pool.terminate()
            raise
        finally:
            store.close()
            if not interrupted:
                self.worker_pool.shutdown()

    def propose_new_rung_for_all_replicas(
        self,
        in_warmup: bool,
        result_dict_by_replica: dict[int, "InterProcessResult_1"],
    ) -> dict[int, "InterProcessResult_1"]:
        from .mp_worker import InterProcessResult_1

        require_active: bool = self.tssipt.visit_control_eta != 0.0
        new_rung_results: dict[int, InterProcessResult_1] = dict()
        for replica_id, rr in result_dict_by_replica.items():
            kold = rr.k
            jold = rr.j
            we: WindowEstimator = self.window_estimators[jold]
            knew = we.propose_new_rung(in_warmup, require_active, rr.e_window)
            if knew is None:
                knew = kold
            new_rung_results[replica_id] = InterProcessResult_1(k=knew, j=jold)
        return new_rung_results

    def propose_new_window_for_all_replicas(
        self,
        new_rung_results: dict[int, "InterProcessResult_1"],
    ) -> dict[int, "InterProcessResult_1"]:
        from .mp_worker import InterProcessResult_1

        new_window_results: dict[int, InterProcessResult_1] = dict()
        for replica_id, rr in new_rung_results.items():
            knew = rr.k
            jold = rr.j
            jnew = self.global_estimator.propose_movable_window(jold, knew)
            new_window_results[replica_id] = InterProcessResult_1(k=knew, j=jnew)
        return new_window_results
