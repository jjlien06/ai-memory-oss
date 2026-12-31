"""Private, bounded history of managed Markdown edits. Snapshots precede the edit they describe."""

from __future__ import annotations

import hashlib
import sqlite3
import uuid
import zlib
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from ai_memory.config import StoreConfig, atomic_write, file_lock, redact
from ai_memory.indexer import drop_memory_file, index_markdown_file, open_db, open_ro

MAX_VERSIONS = 30


def _database(cfg: StoreConfig) -> Path:
    path = cfg.state_dir / "history.sqlite3"
    if cfg.state_dir.is_symlink() or path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("History requires a private, unlinked .state directory and database.")
    return path


def _writer(cfg: StoreConfig) -> sqlite3.Connection:
    path = _database(cfg)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=0o600, exist_ok=False)
    db = sqlite3.connect(path)
    db.execute("PRAGMA secure_delete=ON")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS versions (
            seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, target TEXT NOT NULL,
            action TEXT NOT NULL, timestamp TEXT NOT NULL, preview TEXT NOT NULL,
            prior BLOB, prior_version TEXT NOT NULL, next_version TEXT NOT NULL,
            undoable INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS versions_by_file ON versions(target, seq DESC);
    """)
    return db


def _file(cfg: StoreConfig, target: str) -> Path:
    path = cfg.root / target
    if target != "core.md" and (
        target != f"topics/{path.name}" or path.suffix != ".md" or path.name.startswith(".") or "\\" in target
    ):
        raise ValueError("Choose core.md or a Markdown file directly under topics/.")
    if path.parent.is_symlink() or path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError(f"History requires a regular, unlinked file at {target}.")
    return path


def _read(path: Path) -> str | None:
    try:
        return path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        return None


def _version(text: str | None) -> str:
    return "missing" if text is None else hashlib.sha256(text.encode()).hexdigest()


def _decode(prior: bytes | None) -> str | None:
    try:
        return zlib.decompress(prior).decode() if prior is not None else None
    except (zlib.error, UnicodeError, TypeError) as exc:
        raise ValueError("Damaged history entry. File unchanged.") from exc


def _preview(before: str | None, after: str | None) -> str:
    """Describe the changed lines without diffing two potentially large documents quadratically."""
    old, new = (redact(text).splitlines() for text in (before, after))
    start = 0
    while start < min(len(old), len(new)) and old[start] == new[start]:
        start += 1
    while min(len(old), len(new)) > start and old[-1] == new[-1]:
        old.pop()
        new.pop()

    def excerpt(lines: list[str]) -> str:
        text = next((s.strip() for s in lines[start:] if s.strip() and not s.startswith("## ")), "")
        if not text and start < len(lines):
            text = lines[start].strip()
        return " ".join(text.removeprefix("- ").split())[:100]

    left, right = excerpt(old), excerpt(new)
    if left and right:
        return f"{left} → {right}"
    if right or left:
        return f"+ {right}" if right else f"− {left}"
    return "File created" if before is None else "Formatting changed"


def _write(db: sqlite3.Connection, path: Path, target: str, before: str | None, after: str | None, action: str) -> None:
    if before == after:
        return
    if target == "core.md" and after is None:
        raise ValueError("Cannot remove core.md through history.")
    db.execute(
        """INSERT INTO versions(id, target, action, timestamp, preview, prior, prior_version, next_version, undoable)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            uuid.uuid4().hex[:12], target, action, datetime.now(timezone.utc).isoformat(), _preview(before, after),
            zlib.compress(before.encode(), level=1) if before is not None else None,
            _version(before), _version(after), int(action != "undo"),
        ),
    )
    db.execute(
        """DELETE FROM versions WHERE target=? AND seq NOT IN
           (SELECT seq FROM versions WHERE target=? ORDER BY seq DESC LIMIT ?)""",
        (target, target, MAX_VERSIONS),
    )
    if path.is_symlink() or path.parent.is_symlink() or _read(path) != before:
        raise ValueError(f"{target} changed during the edit. Refresh and retry.")
    if after is None:
        path.unlink()
    else:
        atomic_write(path, after)


def write_version(
    cfg: StoreConfig, path: Path, text: str, *, action: str, expected: str | None = None
) -> None:
    """Replace a document and record the previous bytes. Caller holds writer.lock and refreshes search."""
    target = path.relative_to(cfg.root).as_posix()
    before = _read(_file(cfg, target))
    if expected is not None and (before or "") != expected:
        raise ValueError(f"{target} changed during the edit. Refresh and retry.")
    if before != text:
        with closing(_writer(cfg)) as db, db:
            _write(db, path, target, before, text, action)


def _latest(db: sqlite3.Connection, target: str) -> str | None:
    row = db.execute("SELECT next_version FROM versions WHERE target=? ORDER BY seq DESC LIMIT 1", (target,)).fetchone()
    return row[0] if row else None


def list_history(cfg: StoreConfig, *, target: str | None = None, limit: int = 20) -> list[dict]:
    """Return only summaries and a conflict token, never the raw snapshot."""
    if target is not None:
        _file(cfg, target)
    database = _database(cfg)
    if not database.exists():
        return []
    result = []
    states: dict[str, tuple[str, bool]] = {}
    with closing(open_ro(database)) as db:
        db.row_factory = sqlite3.Row
        query = "SELECT id, target, action, timestamp, preview, prior_version FROM versions"
        if target is not None:
            query += " WHERE target=?"
        rows = db.execute(query + " ORDER BY seq DESC LIMIT ?", (target, limit) if target is not None else (limit,))
        for row in rows:
            item = dict(row)
            name = item["target"]
            if name not in states:
                current = _version(_read(_file(cfg, name)))
                states[name] = current, current == _latest(db, name)
            current, clean = states[name]
            previous = item.pop("prior_version")
            reason = ""
            if not clean:
                reason = "file changed outside history"
            elif current == previous:
                reason = "already current"
            result.append({**item, "version": current, "can_restore": not reason, "reason": reason})
    return result


def format_history(cfg: StoreConfig, *, target: str | None = None, limit: int = 20) -> str:
    entries = list_history(cfg, target=target, limit=limit)
    if not entries:
        return "No saved versions yet. History starts with your first edit."
    lines = []
    for entry in entries:
        stamp = datetime.fromisoformat(entry["timestamp"]).astimezone().strftime("%Y-%m-%d %H:%M")
        status = "" if entry["can_restore"] else f" · {entry['reason']}"
        lines.append(f"{entry['id']}  {stamp}  {entry['target']}  {entry['action']}{status}\n    {entry['preview']}")
    return "\n".join(lines)


def restore(
    cfg: StoreConfig, snapshot_id: str | None = None, *, target: str | None = None, version: str | None = None
) -> str:
    """Walk backward one edit, or restore exactly the version before a specified edit."""
    if target is not None:
        _file(cfg, target)
    if not _database(cfg).exists():
        raise ValueError("No saved versions yet.")
    with file_lock(cfg.state_dir / "writer.lock"), closing(_writer(cfg)) as db, db:
        where = "undoable=1" if snapshot_id is None else "id=?"
        params = [] if snapshot_id is None else [snapshot_id]
        if target is not None:
            where += " AND target=?"
            params.append(target)
        row = db.execute(
            f"SELECT id, target, prior, prior_version, next_version FROM versions WHERE {where} ORDER BY seq DESC LIMIT 1",
            params,
        ).fetchone()
        if not row:
            raise ValueError("No matching version to restore. Check ai-memory history.")
        key, target, prior, prior_version, next_version = row
        path = _file(cfg, target)
        current = _read(path)
        token = _version(current)
        if token != _latest(db, target) or (version is not None and token != version):
            raise ValueError(f"{target} changed on disk. Review the current file before restoring.")
        if snapshot_id is None and token != next_version:
            raise ValueError(f"Undo would overwrite an intervening edit to {target}. Review ai-memory history first.")
        restored = _decode(prior)
        if _version(restored) != prior_version:
            raise ValueError("Damaged history entry. File unchanged.")
        if current == restored:
            return f"{target} is already at that version."
        try:
            with file_lock(cfg.index_dir / "index.lock", blocking=False), closing(open_db(cfg)) as search, search:
                if snapshot_id is None:
                    db.execute("UPDATE versions SET undoable=0 WHERE id=?", (key,))
                _write(db, path, target, current, restored, "undo" if snapshot_id is None else "restore")
                db.commit()  # A subsequent index error must not discard the recovery snapshot.
                if restored is None:
                    drop_memory_file(search, cfg, path)
                    search.execute("DELETE FROM cursor WHERE key=?", ("md:" + str(path),))
                else:
                    index_markdown_file(search, cfg, path)
        except BlockingIOError as exc:
            raise ValueError("Index busy. Retry after indexing finishes.") from exc
    return f"Restored {target} to its state before {key} and refreshed local search."


def matching_history(cfg: StoreConfig, phrase: str) -> list[str]:
    """Find versions retaining a forgotten phrase, including text in change previews."""
    needle = phrase.strip().casefold()
    if not needle:
        raise ValueError("Supply a nonempty phrase.")
    database = _database(cfg)
    if not database.exists():
        return []
    with closing(open_ro(database)) as db:
        return [
            key for key, preview, prior in db.execute("SELECT id, preview, prior FROM versions ORDER BY seq")
            if needle in preview.casefold() or needle in (_decode(prior) or "").casefold()
        ]


def purge_matching_history(cfg: StoreConfig, phrase: str) -> int:
    """Delete only matching versions after confirmation. Caller holds writer.lock."""
    matches = matching_history(cfg, phrase)
    if matches:
        with closing(_writer(cfg)) as db, db:
            db.executemany("DELETE FROM versions WHERE id=?", ((key,) for key in matches))
    return len(matches)
