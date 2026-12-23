"""SQLite storage layer for VisionGuard (zero extra dependencies)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class VisionGuardDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                PRAGMA journal_mode=WAL;

                CREATE TABLE IF NOT EXISTS inspections (
                    inspection_id TEXT PRIMARY KEY,
                    product_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL,
                    is_defective INTEGER NOT NULL,
                    anomaly_score REAL NOT NULL,
                    threshold REAL NOT NULL,
                    uncertain_low REAL NOT NULL,
                    uncertain_high REAL NOT NULL,
                    confidence REAL NOT NULL,
                    inference_ms REAL NOT NULL,
                    total_latency_ms REAL NOT NULL,
                    source TEXT NOT NULL,
                    model_runtime TEXT NOT NULL,
                    image_filename TEXT NOT NULL,
                    original_url TEXT NOT NULL,
                    heatmap_url TEXT NOT NULL,
                    label_hint TEXT
                );

                CREATE TABLE IF NOT EXISTS devices (
                    device_id TEXT PRIMARY KEY,
                    device_name TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    status TEXT NOT NULL,
                    hardware_info TEXT
                );

                CREATE TABLE IF NOT EXISTS device_metrics (
                    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    device_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    cpu_percent REAL NOT NULL,
                    memory_percent REAL NOT NULL,
                    memory_used_mb REAL NOT NULL,
                    temperature_c REAL,
                    fps REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_inspections_ts
                    ON inspections (timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_metrics_ts
                    ON device_metrics (timestamp DESC);
                """
            )

    def next_inspection_id(self) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM inspections").fetchone()
            seq = int(row["cnt"]) + 1
            while True:
                candidate = f"VG-{seq:06d}"
                exists = conn.execute(
                    "SELECT 1 FROM inspections WHERE inspection_id = ?", (candidate,)
                ).fetchone()
                if not exists:
                    return candidate
                seq += 1

    def insert_inspection(self, record: dict[str, Any]) -> dict[str, Any]:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO inspections (
                    inspection_id, product_id, device_id, timestamp, status,
                    is_defective, anomaly_score, threshold, uncertain_low,
                    uncertain_high, confidence, inference_ms, total_latency_ms,
                    source, model_runtime, image_filename, original_url,
                    heatmap_url, label_hint
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["inspection_id"],
                    record["product_id"],
                    record["device_id"],
                    record["timestamp"],
                    record["status"],
                    int(record["is_defective"]),
                    float(record["anomaly_score"]),
                    float(record["threshold"]),
                    float(record["uncertain_low"]),
                    float(record["uncertain_high"]),
                    float(record["confidence"]),
                    float(record["inference_ms"]),
                    float(record["total_latency_ms"]),
                    record["source"],
                    record["model_runtime"],
                    record["image_filename"],
                    record["original_url"],
                    record["heatmap_url"],
                    record.get("label_hint"),
                ),
            )
        return record

    def _row_to_inspection(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["is_defective"] = bool(d["is_defective"])
        return d

    def list_inspections(
        self, status: Optional[str] = None, limit: int = 50, offset: int = 0
    ) -> tuple[list[dict[str, Any]], int]:
        limit = max(1, min(limit, 200))
        offset = max(0, offset)
        with self._connect() as conn:
            if status and status.upper() in {"PASS", "DEFECT", "UNCERTAIN"}:
                st = status.upper()
                total = int(
                    conn.execute(
                        "SELECT COUNT(*) AS cnt FROM inspections WHERE status = ?",
                        (st,),
                    ).fetchone()["cnt"]
                )
                rows = conn.execute(
                    """
                    SELECT * FROM inspections
                    WHERE status = ?
                    ORDER BY timestamp DESC, inspection_id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (st, limit, offset),
                ).fetchall()
            else:
                total = int(
                    conn.execute("SELECT COUNT(*) AS cnt FROM inspections").fetchone()[
                        "cnt"
                    ]
                )
                rows = conn.execute(
                    """
                    SELECT * FROM inspections
                    ORDER BY timestamp DESC, inspection_id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()
        return [self._row_to_inspection(r) for r in rows], total

    def get_inspection(self, inspection_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM inspections WHERE inspection_id = ?", (inspection_id,)
            ).fetchone()
        return self._row_to_inspection(row) if row else None

    def get_analytics(self) -> dict[str, Any]:
        with self._connect() as conn:
            summary = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN status = 'PASS' THEN 1 ELSE 0 END) AS pass_count,
                    SUM(CASE WHEN status = 'DEFECT' THEN 1 ELSE 0 END) AS defect_count,
                    SUM(CASE WHEN status = 'UNCERTAIN' THEN 1 ELSE 0 END) AS uncertain_count,
                    AVG(inference_ms) AS avg_inference_ms,
                    AVG(total_latency_ms) AS avg_total_latency_ms,
                    AVG(anomaly_score) AS avg_score
                FROM inspections
                """
            ).fetchone()

            recent_rows = conn.execute(
                """
                SELECT inspection_id, timestamp, status, anomaly_score, threshold, inference_ms, source
                FROM inspections
                ORDER BY timestamp DESC, inspection_id DESC
                LIMIT 30
                """
            ).fetchall()

            source_rows = conn.execute(
                """
                SELECT source, COUNT(*) AS count
                FROM inspections
                GROUP BY source
                """
            ).fetchall()

        total = int(summary["total"] or 0)
        pass_count = int(summary["pass_count"] or 0)
        defect_count = int(summary["defect_count"] or 0)
        uncertain_count = int(summary["uncertain_count"] or 0)

        return {
            "total": total,
            "pass_count": pass_count,
            "defect_count": defect_count,
            "uncertain_count": uncertain_count,
            "pass_rate": round((pass_count / total) * 100.0, 2) if total else 0.0,
            "defect_rate": round((defect_count / total) * 100.0, 2) if total else 0.0,
            "avg_inference_ms": round(float(summary["avg_inference_ms"] or 0.0), 2),
            "avg_total_latency_ms": round(
                float(summary["avg_total_latency_ms"] or 0.0), 2
            ),
            "avg_score": round(float(summary["avg_score"] or 0.0), 4),
            "by_source": {r["source"]: int(r["count"]) for r in source_rows},
            "recent_trend": [dict(r) for r in reversed(recent_rows)],
        }

    def upsert_device(
        self,
        device_id: str,
        device_name: str,
        status: str = "online",
        hardware_info: Optional[str] = None,
        last_seen: Optional[str] = None,
    ) -> None:
        ts = last_seen or utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO devices (device_id, device_name, last_seen, status, hardware_info)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(device_id) DO UPDATE SET
                    device_name = excluded.device_name,
                    last_seen = excluded.last_seen,
                    status = excluded.status,
                    hardware_info = COALESCE(excluded.hardware_info, devices.hardware_info)
                """,
                (device_id, device_name, ts, status, hardware_info),
            )

    def insert_metric(
        self,
        device_id: str,
        timestamp: str,
        cpu_percent: float,
        memory_percent: float,
        memory_used_mb: float,
        temperature_c: Optional[float],
        fps: float,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO device_metrics (
                    device_id, timestamp, cpu_percent, memory_percent,
                    memory_used_mb, temperature_c, fps
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    device_id,
                    timestamp,
                    float(cpu_percent),
                    float(memory_percent),
                    float(memory_used_mb),
                    float(temperature_c) if temperature_c is not None else None,
                    float(fps),
                ),
            )
            metric_id = int(cur.lastrowid)
        return {
            "metric_id": metric_id,
            "device_id": device_id,
            "timestamp": timestamp,
            "cpu_percent": float(cpu_percent),
            "memory_percent": float(memory_percent),
            "memory_used_mb": float(memory_used_mb),
            "temperature_c": float(temperature_c) if temperature_c is not None else None,
            "fps": float(fps),
        }

    def list_metrics(self, limit: int = 40) -> list[dict[str, Any]]:
        limit = max(1, min(limit, 200))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM device_metrics
                ORDER BY timestamp DESC, metric_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def list_devices(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM devices ORDER BY last_seen DESC"
            ).fetchall()
        return [dict(r) for r in rows]
