# Copyright (c) 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: CC-BY-NC-4.0

from pathlib import Path
import pickle
import sqlite3
import struct
from typing import Mapping


class RungStateStore:

    def __init__(self, path: Path, *, reset: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._pending_rows: list[tuple[int, int, int, int]] = []
        self._pending_metrics: list[tuple[int, bytes | None, bytes | None, bytes | None]] = []
        self._create_schema()
        if reset:
            self.reset()

    def _create_schema(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS rung_states (
                update_id INTEGER NOT NULL,
                replica_id INTEGER NOT NULL,
                window_id INTEGER NOT NULL,
                rung_id INTEGER NOT NULL,
                PRIMARY KEY (update_id, replica_id)
            ) WITHOUT ROWID
            """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS tss_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                update_id INTEGER NOT NULL,
                state_blob BLOB NOT NULL
            )
            """)
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS tss_metrics (
                update_id INTEGER PRIMARY KEY,
                reported_df_kt BLOB,
                reported_error_kt BLOB,
                visit_control_df_kt BLOB
            )
            """)
        self._conn.commit()

    def reset(self) -> None:
        self._pending_rows.clear()
        self._pending_metrics.clear()
        with self._conn:
            self._conn.execute("DELETE FROM rung_states")
            self._conn.execute("DELETE FROM tss_state")
            self._conn.execute("DELETE FROM tss_metrics")

    @classmethod
    def _encode_metric(cls, value):
        if value is None:
            return None
        return sqlite3.Binary(struct.pack("!d", float(value)))

    @classmethod
    def _decode_metric(cls, value):
        if value is None:
            return None
        return struct.unpack("!d", value)[0]

    def append_update(self, update_id: int, states: Mapping[int, tuple[int, int]], nreplicas: int) -> None:
        if update_id <= 0:
            raise ValueError("update_id must be positive")
        expected_replicas = set(range(nreplicas))
        actual_replicas = set(states)
        if actual_replicas != expected_replicas:
            missing = sorted(expected_replicas - actual_replicas)
            unexpected = sorted(actual_replicas - expected_replicas)
            raise RuntimeError(f"Incomplete rung state update {update_id}: missing={missing}, unexpected={unexpected}")
        self._pending_rows.extend(
            (update_id, replica_id, states[replica_id][0], states[replica_id][1]) for replica_id in range(nreplicas))

    def append_metrics(self, update_id: int, metrics: Mapping[str, float | None]) -> None:
        self._pending_metrics.append((
            update_id,
            self._encode_metric(metrics.get("reported_df_kt")),
            self._encode_metric(metrics.get("reported_error_kt")),
            self._encode_metric(metrics.get("visit_control_df_kt")),
        ))

    def flush(self, update_id: int = None, tss_state: dict = None) -> None:
        if tss_state is not None and update_id is None:
            raise ValueError("update_id is required with tss_state")
        if not self._pending_rows and not self._pending_metrics and tss_state is None:
            return
        state_blob = None
        if tss_state is not None:
            state_blob = pickle.dumps(tss_state, protocol=pickle.HIGHEST_PROTOCOL)
        with self._conn:
            if self._pending_rows:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO rung_states (
                        update_id, replica_id, window_id, rung_id
                    ) VALUES (?, ?, ?, ?)
                    """,
                    self._pending_rows,
                )
            if self._pending_metrics:
                self._conn.executemany(
                    """
                    INSERT OR REPLACE INTO tss_metrics (
                        update_id, reported_df_kt, reported_error_kt, visit_control_df_kt
                    ) VALUES (?, ?, ?, ?)
                    """,
                    self._pending_metrics,
                )
            if state_blob is not None:
                self._conn.execute(
                    "INSERT OR REPLACE INTO tss_state (id, update_id, state_blob) VALUES (1, ?, ?)",
                    (update_id, sqlite3.Binary(state_blob)),
                )
        self._pending_rows.clear()
        self._pending_metrics.clear()

    def delete_after(self, update_id: int) -> None:
        self._pending_rows.clear()
        self._pending_metrics.clear()
        with self._conn:
            self._conn.execute("DELETE FROM rung_states WHERE update_id > ?", (update_id,))
            self._conn.execute("DELETE FROM tss_state WHERE update_id > ?", (update_id,))
            self._conn.execute("DELETE FROM tss_metrics WHERE update_id > ?", (update_id,))

    def load_latest_tss_state(self) -> tuple[int, dict] | None:
        return self._load_tss_state(self._conn)

    @staticmethod
    def _load_tss_state(conn) -> tuple[int, dict] | None:
        row = conn.execute("SELECT update_id, state_blob FROM tss_state WHERE id = 1").fetchone()
        if row is None:
            return None
        update_id, state_blob = row
        return update_id, pickle.loads(state_blob)

    @classmethod
    def read_latest_tss_state(cls, path: Path) -> tuple[int, dict] | None:
        """Read a checkpoint without creating or modifying the input database."""
        conn = cls._connect_readonly(path)
        try:
            return cls._load_tss_state(conn)
        finally:
            conn.close()

    @staticmethod
    def _connect_readonly(path: Path):
        path = Path(path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)

    def has_rung_states(self) -> bool:
        return self._conn.execute("SELECT 1 FROM rung_states LIMIT 1").fetchone() is not None

    def load_update(self, update_id: int, nreplicas: int) -> dict[int, tuple[int, int]]:
        rows = self._conn.execute(
            """
            SELECT replica_id, window_id, rung_id
            FROM rung_states
            WHERE update_id = ?
            ORDER BY replica_id
            """,
            (update_id,),
        ).fetchall()
        replica_ids = [row[0] for row in rows]
        expected_ids = list(range(nreplicas))
        if replica_ids != expected_ids:
            raise RuntimeError(
                f"Incomplete rung state at update {update_id}: expected={expected_ids}, actual={replica_ids}")
        return {replica_id: (window_id, rung_id) for replica_id, window_id, rung_id in rows}

    @classmethod
    def read_metrics(cls, path: Path, completed_updates: int) -> list[dict]:
        conn = cls._connect_readonly(path)
        try:
            rows = conn.execute(
                """
                SELECT update_id, reported_df_kt, reported_error_kt, visit_control_df_kt
                FROM tss_metrics
                WHERE update_id <= ?
                ORDER BY update_id
                """,
                (completed_updates,),
            ).fetchall()
        finally:
            conn.close()
        return [{
            "update_id": update_id,
            "reported_df_kt": cls._decode_metric(reported_df),
            "reported_error_kt": cls._decode_metric(reported_error),
            "visit_control_df_kt": cls._decode_metric(visit_control_df),
        } for update_id, reported_df, reported_error, visit_control_df in rows]

    def close(self, *, flush: bool = False) -> None:
        if flush:
            self.flush()
        else:
            self._pending_rows.clear()
            self._pending_metrics.clear()
        self._conn.close()

    @classmethod
    def rung_state_path(cls, trj: str, stem: str) -> Path:
        return Path(trj) / f"{stem}.rung.sqlite"

    @classmethod
    def read_rung_counts(cls, path: Path, completed_updates: int) -> dict[int, int]:
        conn = cls._connect_readonly(path)
        try:
            rows = conn.execute(
                """
                SELECT rung_id, COUNT(*)
                FROM rung_states
                WHERE update_id <= ?
                GROUP BY rung_id
                ORDER BY rung_id
                """,
                (completed_updates,),
            ).fetchall()
        finally:
            conn.close()
        return dict(rows)
