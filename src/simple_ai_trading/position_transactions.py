"""Recoverable paired JSON replacements, serialized by the existing intent DB.

The committed redo record is authoritative during interruption. Participating
recovery finishes that record before exposing either file. Read-only
diagnostics report pending recovery and leave the projections untouched.
External edits, missing enrolled files and unexpected bytes fail closed; they
are not an invitation to restore an arbitrary snapshot. This is crash recovery,
not protection against coordinated filesystem/database rollback or power loss.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .binance_open_intents import BinanceOpenIntentJournal
from .storage import write_bytes_atomic

_FILES = ("open_positions.json", "ledger.json")
_COLUMNS = (
    "id",
    "state",
    "before_open",
    "before_closed",
    "after_open",
    "after_closed",
    "digest",
)


POSITION_RECOVERY_PENDING_MESSAGE = "Position recovery is pending."


class PositionRecoveryPending(ValueError):
    """A committed position replacement still needs publication."""


def _digest(bodies: tuple[bytes | None, ...]) -> str:
    digest = hashlib.sha256()
    for body in bodies:
        digest.update(
            b"-1:" if body is None else str(len(body)).encode("ascii") + b":" + body
        )
    return digest.hexdigest()


def _read(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _snapshot(root: Path) -> tuple[bytes | None, bytes | None]:
    return _read(root / _FILES[0]), _read(root / _FILES[1])


def _recover(
    connection: sqlite3.Connection, root: Path, *, recover_prepared: bool = True
) -> tuple[bytes | None, bytes | None]:
    """Return the exact pair validated or published for this journal revision."""
    columns = tuple(
        row[1] for row in connection.execute("PRAGMA table_info(position_replacement)")
    )
    if not columns:
        if connection.execute("PRAGMA user_version").fetchone()[0] in {3, 4}:
            raise ValueError("enrolled position transaction record is missing")
        return _snapshot(root)
    if columns != _COLUMNS:
        raise ValueError("position transaction schema is not recognized")
    rows = connection.execute("SELECT * FROM position_replacement LIMIT 2").fetchall()
    if len(rows) != 1:
        raise ValueError("position transaction record is missing or ambiguous")
    identity, state, *bodies, digest = rows[0]
    if (
        identity != 1
        or state not in {"PREPARED", "APPLIED"}
        or any(body is not None and not isinstance(body, bytes) for body in bodies)
    ):
        raise ValueError("position transaction record is invalid")
    if digest != _digest(tuple(bodies)):
        raise ValueError("position transaction checksum differs")
    if state == "PREPARED" and not recover_prepared:
        raise PositionRecoveryPending("position transaction is pending recovery")
    before_open, before_closed, after_open, after_closed = bodies
    before = before_open, before_closed
    after = after_open, after_closed
    current = _snapshot(root)
    if state == "APPLIED":
        if current != after:
            raise ValueError("position ledger differs from committed transaction")
        return current
    # Admit BOTH files before touching either. Never overwrite unknown bytes.
    if any(now not in (old, new) for now, old, new in zip(current, before, after)):
        raise ValueError("interrupted position transaction has conflicting files")
    if any(new is None and old is not None for old, new in zip(before, after)):
        raise ValueError("position transaction cannot delete a retained ledger")
    for name, now, new in zip(_FILES, current, after):
        if now != new:
            if new is None:
                raise ValueError("position transaction cannot remove a ledger")
            write_bytes_atomic(root / name, new)
    connection.execute("UPDATE position_replacement SET state='APPLIED' WHERE id=1")
    return after


@dataclass(frozen=True)
class PositionTransaction:
    root: Path
    connection: sqlite3.Connection | None
    before: tuple[bytes | None, bytes | None]

    @property
    def snapshot_sha256(self) -> str:
        """Identify the exact open and closed projection in this transaction.

        Returns:
            SHA-256 of the paired file bytes and their presence in the snapshot.
        """
        return _digest(self.before)

    def read(self, path: Path) -> bytes | None:
        """Return one file from the already verified position snapshot.

        Args:
            path: Open projection or closed ledger path in the original profile.

        Returns:
            Exact projected bytes, or None for a file absent in the snapshot.

        Raises:
            ValueError: The path is outside the enrolled ledger pair.
        """
        for index, name in enumerate(_FILES):
            if path.resolve() == (self.root / name).resolve():
                return self.before[index]
        raise ValueError("position transaction path is outside its ledger pair")

    def _record(self, after: tuple[bytes | None, ...], *, state: str) -> None:
        connection = self.connection
        if connection is None or not connection.in_transaction:
            raise ValueError("position enrollment requires an active writer")
        if _snapshot(self.root) != self.before:
            raise ValueError("position files changed during the transaction")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS position_replacement ("
            "id INTEGER PRIMARY KEY CHECK(id=1), state TEXT NOT NULL "
            "CHECK(state IN ('PREPARED', 'APPLIED')), before_open BLOB, "
            "before_closed BLOB, after_open BLOB, after_closed BLOB, digest TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO position_replacement VALUES (1, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET state=excluded.state, "
            "before_open=excluded.before_open, before_closed=excluded.before_closed, "
            "after_open=excluded.after_open, after_closed=excluded.after_closed, "
            "digest=excluded.digest",
            (state, *self.before, *after, _digest((*self.before, *after))),
        )

    def enroll_unchanged(self) -> None:
        """Bind the current projection pair to the caller's active transaction.

        Returns:
            None. The enrollment commits or rolls back with the caller's
            credential scope and opening intent.

        Raises:
            ValueError: The writer is inactive or the projection bytes changed.
            sqlite3.Error: The enrollment row could not be saved.
        """
        self._record(self.before, state="APPLIED")

    def replace(self, replacements: dict[str, bytes]) -> None:
        """Commit the complete replacement pair before publishing either file.

        Args:
            replacements: Exact JSON bytes keyed by open or closed projection
                basename. An omitted file retains its verified snapshot bytes.

        Returns:
            None after publishing the committed pair. An interruption after
            the commit leaves the durable replacement available for recovery.

        Raises:
            ValueError: The writer, replacement or retained projection is invalid.
            OSError: An interrupted replacement could not be published.
            sqlite3.Error: The replacement record could not be saved or recovered.
        """
        if (
            self.connection is None
            or not replacements
            or any(
                name not in _FILES or not isinstance(body, bytes)
                for name, body in replacements.items()
            )
        ):
            raise ValueError("position transaction replacements are invalid")
        connection = self.connection
        after = tuple(
            replacements.get(name, old) for name, old in zip(_FILES, self.before)
        )
        self._record(after, state="PREPARED")
        connection.commit()
        # A competing participant may finish this redo first, then transact its
        # own change. Recover the CURRENT row, never replay our stale snapshot.
        connection.execute("BEGIN IMMEDIATE")
        _recover(connection, self.root)


@contextmanager
def position_transaction(
    journal: BinanceOpenIntentJournal,
    *,
    write: bool = False,
    create: bool = True,
    recover_prepared: bool = True,
    reserve_writer: bool = False,
    before_recovery: Callable[[sqlite3.Connection], None] | None = None,
) -> Iterator[PositionTransaction]:
    """Fence position readers and writers for one verified projection pair.

    Args:
        journal: Opening intent journal for the original position profile.
        write: Admit an exclusive paired writer.
        create: Permit an absent journal to be created for a writer.
        recover_prepared: Replay a valid committed replacement before
            exposing the pair. An inspector supplies False.
        reserve_writer: Reserve an existing journal's writer slot while
            deriving and saving feedback. This preserves the selected generation
            without permitting pending position publication or journal creation.
        before_recovery: Optional check over the exact SQLite connection
            before an existing replacement can be replayed.

    Yields:
        The transaction and its exact open and closed projection bytes.

    Raises:
        PositionRecoveryPending: A committed replacement needs replay
            while recovery is disabled.
        ValueError: Storage, enrollment or projection bytes are invalid.
    """
    root = Path(journal.path).resolve().parent
    if not write and not Path(journal.path).exists():
        before = _snapshot(root)
        # A first writer may have enrolled the pair while we read the files.
        if not Path(journal.path).exists():
            yield PositionTransaction(root, None, before)
            return
    try:
        needs_writer = write or recover_prepared or reserve_writer
        with closing(
            journal._connect(create=write and create, write=needs_writer)
        ) as connection:
            try:
                if not needs_writer:
                    connection.execute("BEGIN")
                if before_recovery is not None:
                    before_recovery(connection)
                snapshot = _recover(connection, root, recover_prepared=recover_prepared)
                yield PositionTransaction(root, connection, snapshot)
                connection.commit()
            except BaseException:
                connection.rollback()
                raise
    except (sqlite3.Error, OSError):
        raise ValueError("position transaction storage is unavailable") from None
