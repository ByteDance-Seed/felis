# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

import os
from pathlib import Path
import tempfile

import numpy as np
from openmm import State
from openmm.app import DCDFile
from openmm.app import Topology

from felis.configs import GKTss


class MultiProcessReplica:

    @classmethod
    def checkpoint_path(cls, dirpath: str, stem: str, replica_id: int, update_id: int) -> Path:
        return Path(dirpath) / f"{stem}.replicackp.{replica_id:03d}.{update_id:09d}.npz"

    @classmethod
    def trajectory_path(cls, dirpath: str, stem: str, replica_id: int) -> Path:
        return Path(dirpath) / f"{stem}.trj.{replica_id:03d}.dcd"

    @classmethod
    def existing_state_files(cls, dirpath: str, stem: str) -> list[Path]:
        directory = Path(dirpath)
        if not directory.is_dir():
            return []
        prefixes_and_suffixes = (
            (f"{stem}.replicackp.", ".npz"),
            (f"{stem}.trj.", ".dcd"),
        )
        return [
            path for path in directory.iterdir() if any(
                path.name.startswith(prefix) and path.name.endswith(suffix) for prefix, suffix in prefixes_and_suffixes)
        ]

    @classmethod
    def delete_checkpoint_generations_except(cls, dirpath: str, stem: str, update_id: int) -> None:
        directory = Path(dirpath)
        if not directory.is_dir():
            return
        current_suffix = f".{update_id:09d}.npz"
        for path in directory.glob(f"{stem}.replicackp.*.npz"):
            if not path.name.endswith(current_suffix):
                path.unlink()

    @classmethod
    def deserialize(cls, name: str, expected_update_id: int):
        with np.load(name, allow_pickle=False) as data:
            if "update_id" not in data:
                raise RuntimeError(f"Replica checkpoint has no update_id: {name}")
            checkpoint_update_id = int(data["update_id"])
            if checkpoint_update_id != expected_update_id:
                raise RuntimeError(f"Replica checkpoint update mismatch at {name}: expected={expected_update_id}, "
                                   f"actual={checkpoint_update_id}")
            return data["box"], data["pos"], data["vel"]

    @classmethod
    def serialize(cls, name: str, update_id: int, box, pos, vel):
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f"{path.name}.",
            suffix=".tmp",
            dir=path.parent,
        )
        tmp_path = Path(tmp_name)

        try:
            with os.fdopen(fd, "wb") as f:
                np.savez(f, update_id=update_id, box=box, pos=pos, vel=vel)
                f.flush()
                os.fsync(f.fileno())
            # atomic rename
            os.replace(tmp_path, path)
            # make the directory entry durable after a machine crash
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except BaseException:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
            raise

    def __init__(
        self,
        replica_id: int,
        worker_id: int,
        *,
        tssipt: GKTss,
        ommstate: State,
        dirpath: str,
        stem: str,
        topo: Topology,
        dt_ps: float,
        dcd_interval: int,
        resume_update_id: int = None,
    ):
        """
        ommstate: State
            This OpenMM State may be superseded by the checkpoint file.
        """

        self.replica_id: int = replica_id
        self.worker_id: int = worker_id

        self.k: int = replica_id % tssipt.K  # rung_id
        self.j: int = tssipt.wink[self.k][0]  # window_id

        _dirpath: Path = Path(dirpath)
        _dirpath.mkdir(parents=True, exist_ok=True)

        self._dirpath = _dirpath
        self._stem = stem
        self.omm_box, self.omm_pos, self.omm_vel = None, None, None
        if resume_update_id is not None:
            checkpoint = self.checkpoint_path(_dirpath, stem, self.replica_id, resume_update_id)
            self.omm_box, self.omm_pos, self.omm_vel = self.deserialize(checkpoint, resume_update_id)
        else:
            self.omm_box = ommstate.getPeriodicBoxVectors(asNumpy=True)
            self.omm_pos = ommstate.getPositions(asNumpy=True)
            self.omm_vel = ommstate.getVelocities(asNumpy=True)

        self._dcdfile: DCDFile = None
        path_dcd = self.trajectory_path(_dirpath, stem, self.replica_id)
        if path_dcd.is_file() and path_dcd.stat().st_size > 0:
            self._dcdfile: DCDFile = DCDFile(open(path_dcd, "r+b"), topo, dt_ps, interval=dcd_interval, append=True)
        else:
            self._dcdfile: DCDFile = DCDFile(open(path_dcd, "wb"), topo, dt_ps, interval=dcd_interval, append=False)

    def set_by_openmm_state(self, ommstate: State):
        self.omm_box = ommstate.getPeriodicBoxVectors(asNumpy=True)
        self.omm_pos = ommstate.getPositions(asNumpy=True)
        self.omm_vel = ommstate.getVelocities(asNumpy=True)

    def write_omm_state(self, update_id: int, ommstate: State = None):
        if ommstate is None:
            box, pos, vel = self.omm_box, self.omm_pos, self.omm_vel
        else:
            box, pos, vel = ommstate.getPeriodicBoxVectors(asNumpy=True), ommstate.getPositions(
                asNumpy=True), ommstate.getVelocities(asNumpy=True)

        checkpoint = self.checkpoint_path(self._dirpath, self._stem, self.replica_id, update_id)
        self.serialize(checkpoint, update_id, box, pos, vel)

        self._dcdfile.writeModel(
            positions=pos,
            periodicBoxVectors=box,
        )
