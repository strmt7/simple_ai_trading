"""Append-only raw observation and source grading store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence, cast

from .json_contract import decode_strict_json, unique_json_object
from .market_data import parse_market_amount, parse_market_integer

_UNATTRIBUTED_RAW_SOURCE = "unattributed_raw_payload"
_DEFAULT_MAX_PAYLOAD_BYTES = 64 * 1024
_MAX_FUTURE_TIMESTAMP_SKEW_MS = 5 * 60_000
_OUTCOME_KINDS = ("external_signal_outcome", "signal_outcome", "source_outcome")


@dataclass(frozen=True)
class RawObservation:
    """Retained raw observation with its original clock and bounded payload view."""

    id: int
    observed_at_ms: int
    kind: str
    source: str
    symbol: str
    horizon: str
    score: float | None
    confidence: float | None
    payload: dict[str, object] | list[object]

    def asdict(self) -> dict[str, object]:
        """Serialize the retained observation or receipt.

        Returns:
            A fresh dictionary containing the recorded fields.
        """
        return asdict(self)


@dataclass(frozen=True)
class SourceGrade:
    """Committed source and horizon grade receipt with its evidence window."""

    id: int
    created_at_ms: int
    source: str
    horizon: str
    window_start_ms: int
    window_end_ms: int
    grade: int
    sample_count: int
    model: str
    reason: str
    evidence: dict[str, object]

    def asdict(self) -> dict[str, object]:
        """Serialize the retained observation or receipt.

        Returns:
            A fresh dictionary containing the recorded fields.
        """
        return asdict(self)


@dataclass(frozen=True)
class SourceGradeDraft:
    """A validated source/horizon result awaiting atomic store publication."""

    source: str
    horizon: str
    window_start_ms: int
    window_end_ms: int
    grade: int
    sample_count: int
    model: str
    reason: str
    evidence: Mapping[str, object]


def _source_grade_from_row(row: sqlite3.Row) -> SourceGrade:
    """Decode the exact retained grade receipt without coercing invalid values.

    Args:
        row: Selected persisted grade columns.

    Returns:
        Validated grade receipt and original finite JSON evidence.

    Raises:
        ValueError: Persisted clocks, grade, count or evidence are invalid.
    """
    identity = parse_market_integer(row["id"], field="source grade ID")
    created = parse_market_integer(row["created_at_ms"], field="source grade creation")
    start = parse_market_integer(row["window_start_ms"], field="grade window start")
    end = parse_market_integer(row["window_end_ms"], field="grade window end")
    grade = parse_market_integer(row["grade"], field="source grade")
    count = parse_market_integer(row["sample_count"], field="grade sample count")
    if (
        identity <= 0
        or created < 0
        or not 0 <= start <= end
        or not 0 <= grade <= 10
        or count < 0
    ):
        raise ValueError(
            "persisted source grade has invalid identity, window, grade or count"
        )
    try:
        evidence = decode_strict_json(str(row["evidence_json"]))
        if not isinstance(evidence, dict):
            raise ValueError("grade evidence must be an object")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("persisted source grade evidence is invalid") from exc
    return SourceGrade(
        id=identity,
        created_at_ms=created,
        source=str(row["source"]),
        horizon=str(row["horizon"]),
        window_start_ms=start,
        window_end_ms=end,
        grade=grade,
        sample_count=count,
        model=str(row["model"]),
        reason=str(row["reason"]),
        evidence=evidence,
    )


def _source_observation_clock(value: object, fallback: int) -> int:
    """Choose an exact source clock or retain the report arrival clock."""
    if value is None:
        return fallback
    try:
        clock = parse_market_integer(value, field="source observation clock")
    except (TypeError, ValueError, OverflowError):
        return fallback
    return clock if clock > 0 else fallback


def _raw_metric(value: object) -> float | None:
    """Extract a numeric raw field without altering the retained payload."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return None


class TradingTelemetryStore:
    """SQLite WAL store for replayable provider/model observations."""

    def __init__(
        self,
        path: str | Path = "data/trading_telemetry.sqlite",
        *,
        max_payload_bytes: int = _DEFAULT_MAX_PAYLOAD_BYTES,
    ) -> None:
        self.path = Path(path)
        self.max_payload_bytes = max(256, int(max_payload_bytes))
        self._conn: sqlite3.Connection | None = None

    def connect(self) -> sqlite3.Connection:
        """Open or reuse this store's owned SQLite connection.

        Returns:
            The initialized WAL connection; close it through this store.

        Raises:
            OSError: The local storage directory is unavailable.
            sqlite3.Error: Connection or schema initialization failed.
        """
        if self._conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path)
            self._conn = connection
            try:
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA journal_mode=WAL")
                connection.execute("PRAGMA synchronous=NORMAL")
                self._init_schema()
            except BaseException as exc:
                self._conn = None
                try:
                    connection.close()
                except sqlite3.Error as close_error:
                    exc.add_note(
                        f"Could not close failed telemetry connection: {close_error}"
                    )
                raise
        return self._conn

    def close(self) -> None:
        """Close the owned connection; a subsequent connect opens it again."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "TradingTelemetryStore":
        self.connect()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    def _init_schema(self) -> None:
        conn = self.connect()
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS raw_observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                observed_at_ms INTEGER NOT NULL,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                symbol TEXT NOT NULL,
                horizon TEXT NOT NULL,
                score REAL,
                confidence REAL,
                payload_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                UNIQUE(kind, source, observed_at_ms, payload_hash)
            );
            CREATE INDEX IF NOT EXISTS idx_raw_observations_lookup
                ON raw_observations(kind, source, observed_at_ms);
            CREATE INDEX IF NOT EXISTS idx_raw_observations_symbol
                ON raw_observations(symbol, horizon, observed_at_ms);
            CREATE TABLE IF NOT EXISTS raw_payload_blobs (
                payload_hash TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                payload_bytes INTEGER NOT NULL,
                created_at_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS source_grades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at_ms INTEGER NOT NULL,
                source TEXT NOT NULL,
                horizon TEXT NOT NULL,
                window_start_ms INTEGER NOT NULL,
                window_end_ms INTEGER NOT NULL,
                grade INTEGER NOT NULL,
                sample_count INTEGER NOT NULL,
                model TEXT NOT NULL,
                reason TEXT NOT NULL,
                evidence_json TEXT NOT NULL,
                UNIQUE(source, horizon, window_start_ms, window_end_ms, model)
            );
            CREATE INDEX IF NOT EXISTS idx_source_grades_lookup
                ON source_grades(source, horizon, window_end_ms);
            """
        )
        conn.commit()
        try:
            columns = {
                str(row["name"])
                for row in conn.execute(
                    "PRAGMA table_info(raw_payload_blobs)"
                ).fetchall()
            }
            if columns and "payload_bytes" not in columns:
                conn.execute(
                    "ALTER TABLE raw_payload_blobs ADD COLUMN payload_bytes INTEGER NOT NULL DEFAULT 0"
                )
                conn.commit()
        except sqlite3.Error:  # pragma: no cover - legacy migration best effort
            conn.rollback()

    @staticmethod
    def _payload_json(payload: Mapping[str, object] | Sequence[object]) -> str:
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)

    def _bounded_payload_json(
        self, payload: Mapping[str, object] | Sequence[object]
    ) -> tuple[str, str]:
        payload_json = self._payload_json(payload)
        payload_size = len(payload_json.encode("utf-8"))
        payload_hash = hashlib.sha256(payload_json.encode("utf-8")).hexdigest()
        blob_path = self._blob_path(payload_hash)
        try:
            blob_path.parent.mkdir(parents=True, exist_ok=True)
            if not blob_path.exists():
                blob_path.write_text(payload_json, encoding="utf-8")
        except OSError:  # pragma: no cover - blob files are a replay enhancement, not a trading blocker
            pass
        try:
            self.connect().execute(
                """
                INSERT OR IGNORE INTO raw_payload_blobs (
                    payload_hash, payload_json, payload_bytes, created_at_ms
                )
                VALUES (?, ?, ?, ?)
                """,
                (payload_hash, payload_json, payload_size, self._now_ms()),
            )
            self.connect().commit()
        except (
            sqlite3.Error
        ):  # pragma: no cover - telemetry blobs must never block observations
            self.connect().rollback()
        if payload_size <= self.max_payload_bytes:
            return payload_json, payload_hash
        base_payload: dict[str, object] = {
            "payload_truncated": True,
            "payload_bytes": payload_size,
            "payload_sha256": payload_hash,
            "payload_preview": "",
        }
        base_json = self._payload_json(base_payload)
        preview_budget = max(
            0, self.max_payload_bytes - len(base_json.encode("utf-8")) - 16
        )
        preview = payload_json[:preview_budget]
        bounded_payload = {**base_payload, "payload_preview": preview}
        bounded_json = self._payload_json(bounded_payload)
        while len(bounded_json.encode("utf-8")) > self.max_payload_bytes and preview:
            preview = preview[: max(0, len(preview) - 128)]
            bounded_payload["payload_preview"] = preview
            bounded_json = self._payload_json(bounded_payload)
        return bounded_json, payload_hash

    def load_payload_blob(
        self, payload_hash: str
    ) -> Mapping[str, object] | Sequence[object] | None:
        """Read a previously retained full raw payload by its stored identity.

        Args:
            payload_hash: Recorded raw payload identity.

        Returns:
            The decoded retained payload from SQLite or its file mirror,
            or None when neither selected representation can be decoded.
        """
        row = (
            self.connect()
            .execute(
                "SELECT payload_json FROM raw_payload_blobs WHERE payload_hash = ?",
                (str(payload_hash),),
            )
            .fetchone()
        )
        if row is None:
            blob_path = self._blob_path(str(payload_hash))
            if blob_path.exists():
                try:
                    return cast(
                        Mapping[str, object] | Sequence[object],
                        json.loads(blob_path.read_text(encoding="utf-8")),
                    )
                except (OSError, json.JSONDecodeError):
                    return None
            return None
        try:
            return cast(
                Mapping[str, object] | Sequence[object],
                json.loads(str(row["payload_json"])),
            )
        except json.JSONDecodeError:
            return None

    def _blob_path(self, payload_hash: str) -> Path:
        safe_hash = "".join(
            ch for ch in str(payload_hash).lower() if ch in "0123456789abcdef"
        )
        if len(safe_hash) < 8:
            safe_hash = hashlib.sha256(str(payload_hash).encode("utf-8")).hexdigest()
        return (
            self.path.parent
            / f"{self.path.stem}_raw_payloads"
            / safe_hash[:2]
            / f"{safe_hash}.json"
        )

    def record_observation(
        self,
        *,
        kind: str,
        source: str,
        payload: Mapping[str, object] | Sequence[object],
        observed_at_ms: int | None = None,
        symbol: str = "BTCUSDC",
        horizon: str = "",
        score: float | None = None,
        confidence: float | None = None,
    ) -> int:
        """Retain one raw observation with an exact UTC collection clock.

        Args:
            kind: Observation category used for subsequent selection.
            source: Original provider or producer identity.
            payload: Raw object or sequence; large values retain a bounded preview.
            observed_at_ms: Exact nonnegative UTC milliseconds, or current time.
            symbol: Asset symbol associated with the observation.
            horizon: Optional observation horizon.
            score: Optional original derived score.
            confidence: Optional original derived confidence.

        Returns:
            Inserted or previously retained observation identity, or zero if
            the existing identity could not be read back.

        Raises:
            ValueError: The explicit observation clock is invalid.
            sqlite3.Error: The raw observation cannot be retained.
        """
        observed = parse_market_integer(
            self._now_ms() if observed_at_ms is None else observed_at_ms,
            field="observation clock",
        )
        if observed < 0:
            raise ValueError("observation clock must be nonnegative")
        payload_json, payload_hash = self._bounded_payload_json(payload)
        created = self._now_ms()
        cursor = self.connect().execute(
            """
            INSERT OR IGNORE INTO raw_observations (
                observed_at_ms, kind, source, symbol, horizon, score, confidence,
                payload_hash, payload_json, created_at_ms
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                observed,
                str(kind),
                str(source),
                str(symbol or "BTCUSDC").upper(),
                str(horizon or ""),
                score,
                confidence,
                payload_hash,
                payload_json,
                created,
            ),
        )
        self.connect().commit()
        if cursor.rowcount > 0 and cursor.lastrowid:
            return int(cast(int, cursor.lastrowid))
        row = (
            self.connect()
            .execute(
                """
            SELECT id FROM raw_observations
            WHERE kind = ? AND source = ? AND observed_at_ms = ? AND payload_hash = ?
            """,
                (str(kind), str(source), observed, payload_hash),
            )
            .fetchone()
        )
        return int(row["id"]) if row is not None else 0

    def record_signal_report(
        self, report: object, *, raw_payloads: Sequence[object] = ()
    ) -> int:
        """Retain component observations and separately supplied raw payloads.

        Args:
            report: Source report with a collection clock and component sequence.
            raw_payloads: Optional provider payloads including original metadata.

        Returns:
            Number of observations resolved to retained identities, including
            duplicates that already existed. Unusable source clocks fall back
            to the report collection clock without modifying the raw payload.
        """
        raw_clock = getattr(report, "known_at_ms", None)
        report_clock = parse_market_integer(
            self._now_ms() if raw_clock is None else raw_clock,
            field="signal report clock",
        )
        if report_clock < 0:
            raise ValueError("signal report clock must be nonnegative")
        if report_clock == 0:
            report_clock = self._now_ms()
        inserted = 0
        components = getattr(report, "components", [])
        for component in components:
            payload = (
                component.asdict() if hasattr(component, "asdict") else dict(component)
            )
            inserted += (
                1
                if self.record_observation(
                    kind="external_signal_component",
                    source=str(payload.get("provider") or "unknown"),
                    payload=payload,
                    observed_at_ms=_source_observation_clock(
                        payload.get("known_at_ms"), report_clock
                    ),
                    symbol=str(payload.get("source_symbol") or "BTCUSDC"),
                    horizon=str(payload.get("horizon") or ""),
                    score=_raw_metric(payload.get("score")),
                    confidence=_raw_metric(payload.get("urgency")),
                )
                else 0
            )
        for payload in raw_payloads:
            raw_horizon = ""
            raw_score: float | None = None
            raw_confidence: float | None = None
            observed_at_ms = report_clock
            if isinstance(payload, Mapping):
                source = str(
                    payload.get("provider")
                    or payload.get("source")
                    or _UNATTRIBUTED_RAW_SOURCE
                )
                record_payload: Mapping[str, object] | Sequence[object] = payload
                raw_horizon = str(payload.get("horizon") or "")
                observed_value = payload.get("known_at_ms") or payload.get(
                    "observed_at_ms"
                )
                observed_at_ms = _source_observation_clock(observed_value, report_clock)
                raw_score = _raw_metric(payload.get("score"))
                confidence_value = (
                    payload.get("urgency")
                    if payload.get("urgency") is not None
                    else payload.get("confidence")
                )
                raw_confidence = _raw_metric(confidence_value)
            elif isinstance(payload, Sequence) and not isinstance(
                payload, (str, bytes, bytearray)
            ):
                source = _UNATTRIBUTED_RAW_SOURCE
                record_payload = payload
            else:
                source = _UNATTRIBUTED_RAW_SOURCE
                record_payload = {"value": str(payload)}
            inserted += (
                1
                if self.record_observation(
                    kind="raw_provider_payload",
                    source=source,
                    payload=record_payload,
                    observed_at_ms=observed_at_ms,
                    horizon=raw_horizon,
                    score=raw_score,
                    confidence=raw_confidence,
                )
                else 0
            )
        return inserted

    def recent_observations(
        self,
        *,
        since_ms: int,
        limit: int = 500,
        kind: str | None = None,
    ) -> list[RawObservation]:
        """Read newest raw observations within the selected UTC interval.

        Args:
            since_ms: Inclusive exact nonnegative UTC lower bound.
            limit: Maximum returned rows; zero returns no rows without opening storage.
            kind: Optional exact observation category.

        Returns:
            Raw observations in descending observed clock and identity order.
        """
        since_ms = parse_market_integer(since_ms, field="observation lower bound")
        limit = parse_market_integer(limit, field="observation limit")
        if since_ms < 0 or limit < 0:
            raise ValueError("observation bounds must be nonnegative")
        if limit == 0:
            return []
        params: list[object] = [since_ms]
        query = """
            SELECT id, observed_at_ms, kind, source, symbol, horizon, score, confidence, payload_json
            FROM raw_observations
            WHERE observed_at_ms >= ?
            """
        if kind:
            query += " AND kind = ?"
            params.append(str(kind))
        query += " ORDER BY observed_at_ms DESC, id DESC LIMIT ?"
        params.append(limit)
        rows = self.connect().execute(query, params).fetchall()
        return [
            RawObservation(
                id=int(row["id"]),
                observed_at_ms=int(row["observed_at_ms"]),
                kind=str(row["kind"]),
                source=str(row["source"]),
                symbol=str(row["symbol"]),
                horizon=str(row["horizon"]),
                score=None if row["score"] is None else float(row["score"]),
                confidence=None
                if row["confidence"] is None
                else float(row["confidence"]),
                payload=cast(
                    dict[str, object] | list[object],
                    json.loads(str(row["payload_json"])),
                ),
            )
            for row in rows
        ]

    def prune_raw_observations(
        self,
        *,
        before_ms: int | None = None,
        keep_latest: int | None = None,
    ) -> int:
        """Apply explicitly supplied retention bounds in one transaction.

        Args:
            before_ms: Optional exact nonnegative UTC cutoff; older rows are removed.
            keep_latest: Optional exact nonnegative newest-row count.

        Returns:
            Number of removed observation rows. No bounds perform no mutation.

        Raises:
            ValueError: A retention bound is invalid or negative.
            RuntimeError: The caller owns an unrelated transaction.
            sqlite3.Error: Retention changes could not be committed.
        """
        cutoff = (
            None
            if before_ms is None
            else parse_market_integer(before_ms, field="retention cutoff")
        )
        keep = (
            None
            if keep_latest is None
            else parse_market_integer(keep_latest, field="retention count")
        )
        if (cutoff is not None and cutoff < 0) or (keep is not None and keep < 0):
            raise ValueError("retention bounds must be nonnegative")
        if cutoff is None and keep is None:
            return 0
        conn = self.connect()
        if conn.in_transaction:
            raise RuntimeError("raw retention cannot commit a caller-owned transaction")
        deleted = 0
        with conn:
            if cutoff is not None:
                cursor = conn.execute(
                    "DELETE FROM raw_observations WHERE observed_at_ms < ?",
                    (cutoff,),
                )
                deleted += max(0, int(cursor.rowcount))
            if keep is not None:
                cursor = conn.execute(
                    """
                    DELETE FROM raw_observations
                    WHERE id NOT IN (
                        SELECT id FROM raw_observations
                        ORDER BY observed_at_ms DESC, id DESC
                        LIMIT ?
                    )
                    """,
                    (keep,),
                )
                deleted += max(0, int(cursor.rowcount))
        return deleted

    def source_rollups(
        self, *, since_ms: int, until_ms: int
    ) -> list[dict[str, object]]:
        """Read source aggregates and measured outcomes from one SQLite snapshot.

        Args:
            since_ms: Inclusive nonnegative UTC window start in milliseconds.
            until_ms: Inclusive UTC window end in milliseconds.

        Returns:
            Source/horizon rollups with exact counts and finite directional
            accuracy when a valid measured outcome exists.

        Raises:
            ValueError: The window or a derived aggregate is not representable.
            sqlite3.Error: The selected telemetry snapshot cannot be read.
        """
        since_ms = parse_market_integer(since_ms, field="source rollup start")
        until_ms = parse_market_integer(until_ms, field="source rollup end")
        if not 0 <= since_ms <= until_ms:
            raise ValueError("source rollup window must be nonnegative and ordered")
        conn = self.connect()
        owned_snapshot = not conn.in_transaction
        if owned_snapshot:
            conn.execute("BEGIN")
        try:
            outcome_placeholders = ",".join("?" for _kind in _OUTCOME_KINDS)
            rows = conn.execute(
                f"""
                SELECT source, COALESCE(NULLIF(horizon, ''), 'medium') AS horizon, COUNT(*) AS sample_count,
                       AVG(COALESCE(score, 0.0)) AS avg_score,
                       AVG(ABS(COALESCE(score, 0.0))) AS avg_abs_score,
                       AVG(COALESCE(confidence, 0.0)) AS avg_confidence,
                       SUM(CASE WHEN kind = 'raw_provider_payload' THEN 1 ELSE 0 END) AS raw_records,
                       SUM(CASE WHEN kind = 'external_signal_component' THEN 1 ELSE 0 END) AS component_records
                FROM raw_observations
                WHERE observed_at_ms >= ? AND observed_at_ms <= ?
                  AND source <> ?
                  AND source NOT GLOB 'raw_[0-9]*'
                  AND kind NOT IN ({outcome_placeholders})
                GROUP BY source, COALESCE(NULLIF(horizon, ''), 'medium')
                ORDER BY sample_count DESC, source ASC
                """,
                (since_ms, until_ms, _UNATTRIBUTED_RAW_SOURCE, *_OUTCOME_KINDS),
            ).fetchall()
            outcome_rows = conn.execute(
                f"""
                SELECT source, horizon, score, payload_json
                FROM raw_observations
                WHERE observed_at_ms >= ? AND observed_at_ms <= ?
                  AND source <> ?
                  AND source NOT GLOB 'raw_[0-9]*'
                  AND kind IN ({outcome_placeholders})
                """,
                (since_ms, until_ms, _UNATTRIBUTED_RAW_SOURCE, *_OUTCOME_KINDS),
            ).fetchall()
        finally:
            if owned_snapshot:
                conn.rollback()
        outcomes: dict[tuple[str, str], dict[str, int]] = {}
        for row in outcome_rows:
            key = (str(row["source"]), str(row["horizon"] or "medium"))
            payload: object
            try:
                payload = json.loads(
                    str(row["payload_json"]), object_pairs_hook=unique_json_object
                )
            except (ValueError, RecursionError):
                payload = {}
            correct: bool | None = None
            if isinstance(payload, Mapping):
                flags = [
                    payload[field]
                    for field in ("direction_correct", "correct", "hit")
                    if isinstance(payload.get(field), bool)
                ]
                if flags:
                    if any(flag != flags[0] for flag in flags):
                        continue
                    correct = bool(flags[0])
                else:
                    prediction = payload.get(
                        "prediction_score", payload.get("score", row["score"])
                    )
                    realized = payload.get(
                        "realized_return", payload.get("future_return")
                    )
                    try:
                        prediction_value = parse_market_amount(prediction)
                        realized_value = parse_market_amount(realized)
                        if prediction_value != 0.0 and realized_value != 0.0:
                            correct = (prediction_value > 0.0) == (realized_value > 0.0)
                    except ValueError:
                        correct = None
            if correct is None:
                continue
            bucket = outcomes.setdefault(key, {"total": 0, "hits": 0})
            bucket["total"] += 1
            bucket["hits"] += int(correct)
        rollups: list[dict[str, object]] = []
        for row in rows:
            source = str(row["source"])
            horizon = str(row["horizon"] or "medium")
            outcome = outcomes.get((source, horizon), {"total": 0, "hits": 0})
            total = outcome["total"]
            rollups.append(
                {
                    "source": source,
                    "horizon": horizon,
                    "sample_count": int(row["sample_count"]),
                    "avg_score": parse_market_amount(row["avg_score"] or 0.0),
                    "avg_abs_score": parse_market_amount(row["avg_abs_score"] or 0.0),
                    "avg_confidence": parse_market_amount(row["avg_confidence"] or 0.0),
                    "raw_records": int(row["raw_records"] or 0),
                    "component_records": int(row["component_records"] or 0),
                    "outcome_records": total,
                    "directional_accuracy": outcome["hits"] / total if total else None,
                }
            )
        return rollups

    def record_source_grade(
        self,
        *,
        source: str,
        horizon: str,
        window_start_ms: int,
        window_end_ms: int,
        grade: int,
        sample_count: int,
        model: str,
        reason: str,
        evidence: Mapping[str, object],
    ) -> SourceGrade:
        """Publish one source grade using the atomic batch contract.

        Args:
            source: Measured source identity.
            horizon: Observation horizon; an empty label defaults to medium.
            window_start_ms: Inclusive UTC observation window start.
            window_end_ms: Inclusive UTC observation window end.
            grade: Exact integer from zero through ten.
            sample_count: Exact nonnegative observation count.
            model: Grading method or model identity.
            reason: Bounded diagnostic explanation.
            evidence: Original finite rollup evidence.

        Returns:
            The committed source grade receipt.
        """
        return self.record_source_grades(
            [
                SourceGradeDraft(
                    source,
                    horizon,
                    window_start_ms,
                    window_end_ms,
                    grade,
                    sample_count,
                    model,
                    reason,
                    evidence,
                )
            ]
        )[0]

    def record_source_grades(
        self, drafts: Sequence[SourceGradeDraft]
    ) -> list[SourceGrade]:
        """Validate and publish every source/horizon result in one transaction.

        Args:
            drafts: Complete run of source grade evidence in selected order.

        Returns:
            Committed receipts in input order. An empty run writes nothing.

        Raises:
            ValueError: Any grade, count, clock or JSON observation is invalid.
            TypeError: Evidence cannot be encoded as JSON.
            sqlite3.Error: The batch cannot be committed.
            RuntimeError: The caller already owns an unrelated transaction.
        """
        if not drafts:
            return []
        created_at_ms = self._now_ms()
        prepared = []
        identities: set[tuple[str, str, int, int, str]] = set()
        for draft in drafts:
            start = parse_market_integer(
                draft.window_start_ms, field="grade window start"
            )
            end = parse_market_integer(draft.window_end_ms, field="grade window end")
            grade = parse_market_integer(draft.grade, field="source grade")
            count = parse_market_integer(draft.sample_count, field="grade sample count")
            if not 0 <= start <= end or not 0 <= grade <= 10 or count < 0:
                raise ValueError(
                    "source grade has invalid window, grade or sample count"
                )
            source = str(draft.source)
            horizon = str(draft.horizon or "medium")
            model = str(draft.model)
            identity = (source, horizon, start, end, model)
            if identity in identities:
                raise ValueError(
                    "source grade batch contains a duplicate receipt identity"
                )
            identities.add(identity)
            encoded = json.dumps(
                dict(draft.evidence),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            evidence = cast(dict[str, object], json.loads(encoded))
            prepared.append(
                (
                    source,
                    horizon,
                    start,
                    end,
                    grade,
                    count,
                    model,
                    str(draft.reason)[:240],
                    evidence,
                    encoded,
                )
            )
        conn = self.connect()
        if conn.in_transaction:
            raise RuntimeError("source grade publication requires an idle connection")
        results: list[SourceGrade] = []
        with conn:
            for (
                source,
                horizon,
                start,
                end,
                grade,
                count,
                model,
                reason,
                evidence,
                encoded,
            ) in prepared:
                cursor = conn.execute(
                    """
                    INSERT OR REPLACE INTO source_grades (
                        created_at_ms, source, horizon, window_start_ms, window_end_ms,
                        grade, sample_count, model, reason, evidence_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        created_at_ms,
                        source,
                        horizon,
                        start,
                        end,
                        grade,
                        count,
                        model,
                        reason,
                        encoded,
                    ),
                )
                results.append(
                    SourceGrade(
                        id=int(cast(int, cursor.lastrowid)),
                        created_at_ms=created_at_ms,
                        source=source,
                        horizon=horizon,
                        window_start_ms=start,
                        window_end_ms=end,
                        grade=grade,
                        sample_count=count,
                        model=model,
                        reason=reason,
                        evidence=evidence,
                    )
                )
        return results

    def recent_grades(self, *, limit: int = 50) -> list[SourceGrade]:
        """Read recent committed grade receipts.

        Args:
            limit: Maximum number of newest receipts to inspect.

        Returns:
            Validated receipts in descending creation and identity order.
        """
        limit = parse_market_integer(limit, field="recent grade limit")
        if limit < 0:
            raise ValueError("recent grade limit must be nonnegative")
        if limit == 0:
            return []
        rows = (
            self.connect()
            .execute(
                """
            SELECT id, created_at_ms, source, horizon, window_start_ms, window_end_ms,
                   grade, sample_count, model, reason, evidence_json
            FROM source_grades
            ORDER BY created_at_ms DESC, id DESC
            LIMIT ?
            """,
                (limit,),
            )
            .fetchall()
        )
        return [_source_grade_from_row(row) for row in rows]

    def latest_source_grades(
        self,
        *,
        max_age_ms: int | None = None,
        now_ms: int | None = None,
    ) -> dict[tuple[str, str], SourceGrade]:
        """Read one newest validated receipt for each source and horizon.

        Args:
            max_age_ms: Optional exact nonnegative receipt/window age allowance.
            now_ms: Optional reference UTC clock in milliseconds.

        Returns:
            Latest retained grades keyed by source and horizon. When a selected
            receipt is malformed, fail rather than substituting an older grade.

        Raises:
            ValueError: The supplied clocks or a selected grade are invalid.
        """
        params: list[object] = []
        clauses: list[str] = []
        if max_age_ms is not None or now_ms is not None:
            reference_ms = parse_market_integer(
                self._now_ms() if now_ms is None else now_ms,
                field="grade reference time",
            )
            if reference_ms < 0:
                raise ValueError("grade reference time must be nonnegative")
            upper_ms = min((1 << 63) - 1, reference_ms + _MAX_FUTURE_TIMESTAMP_SKEW_MS)
            clauses.extend(["created_at_ms <= ?", "window_end_ms <= ?"])
            params.extend([upper_ms, upper_ms])
            if max_age_ms is not None:
                age = parse_market_integer(max_age_ms, field="grade maximum age")
                if age < 0:
                    raise ValueError("grade maximum age must be nonnegative")
                lower_ms = max(0, reference_ms - age)
                clauses.extend(["created_at_ms >= ?", "window_end_ms >= ?"])
                params.extend([lower_ms, lower_ms])
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        rows = (
            self.connect()
            .execute(
                f"""
            WITH ranked AS (
                SELECT id, ROW_NUMBER() OVER (
                           PARTITION BY source, horizon
                           ORDER BY created_at_ms DESC, window_end_ms DESC, id DESC
                       ) AS receipt_rank
                FROM source_grades
                {where}
            )
            SELECT grade_row.id, grade_row.created_at_ms, grade_row.source,
                   grade_row.horizon, grade_row.window_start_ms, grade_row.window_end_ms,
                   grade_row.grade, grade_row.sample_count, grade_row.model,
                   grade_row.reason, grade_row.evidence_json
            FROM ranked
            JOIN source_grades AS grade_row ON grade_row.id = ranked.id
            WHERE ranked.receipt_rank = 1
            ORDER BY grade_row.created_at_ms DESC, grade_row.window_end_ms DESC,
                     grade_row.id DESC
            """,
                params,
            )
            .fetchall()
        )
        latest: dict[tuple[str, str], SourceGrade] = {}
        for row in rows:
            receipt = _source_grade_from_row(row)
            latest[(receipt.source, receipt.horizon)] = receipt
        return latest
