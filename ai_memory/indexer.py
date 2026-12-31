"""Incremental SQLite FTS5 (+ optional Ollama vector & QMD) indexer across local AI assistants."""

from __future__ import annotations

import errno
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import stat
import struct
import subprocess
import time
from contextlib import closing, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

from ai_memory.config import StoreConfig, file_lock
from ai_memory.llm import embed_texts

MAX_PIECE = 1200
MAX_PIECES = 4
MIN_CHARS = 40
SENTENCE_BREAK = re.compile(r"(?<=[.!?。])\s")

STRIP_PATTERNS = [
    re.compile(p, re.S)
    for p in (
        r"<system-reminder>.*?</system-reminder>",
        r"<relevant-memories>.*?</relevant-memories>",
        r"<user-persona>.*?</user-persona>",
        r"<scene-navigation>.*?</scene-navigation>",
        r"<memory-tools-guide>.*?</memory-tools-guide>",
        r"<!-- AI-MEMORY:BEGIN.*?<!-- AI-MEMORY:END -->",
        r"<environment_context>.*?</environment_context>",
        r"<skill_content.*?</skill_content>",
        r"Time sampled while preparing[^\n]*\n?",
        r"Browser time zone for this request[^\n]*\n?",
        r"Elapsed since the preceding[^\n]*\n?",
        r"\[tool-(?:call|result)[^\]]*\][^\n]*",
        r"\A---\n.*?\n---\n",
    )
]


def clean_text(text: str | None) -> str:
    if not text:
        return ""
    for pat in STRIP_PATTERNS:
        text = pat.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_pieces(text: str, *, limit: int | None = MAX_PIECES) -> list[str]:
    """Keep sentence spacing intact. Chats are bounded, Markdown can span any number of pieces."""
    pieces: list[str] = []
    start = 0
    while start < len(text) and (limit is None or len(pieces) < limit):
        end = start + MAX_PIECE
        if end < len(text):
            # Favor complete paragraphs and sentences without producing tiny pieces.
            low = start + MAX_PIECE // 2
            boundary = text.rfind("\n\n", low, end + 1)
            if boundary == -1:
                for match in SENTENCE_BREAK.finditer(text, low, end + 1):
                    boundary = match.start()
            if boundary == -1:
                boundary = max(text.rfind(c, start + 1, end + 1) for c in " \n\t")
            if boundary != -1:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
    return pieces


def format_iso(ts: object) -> str:
    try:
        if isinstance(ts, (int, float)):
            val = ts / 1000.0 if ts > 1e11 else float(ts)
            return datetime.fromtimestamp(val, timezone.utc).strftime("%Y-%m-%d %H:%M")
        return str(ts or "")[:16].replace("T", " ")
    except Exception:
        return ""


class _IndexConnection(sqlite3.Connection):
    forgotten: set[str]


def passage_hash(text: str) -> str:
    return hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()


def forgotten_path(cfg: StoreConfig) -> Path:
    path = cfg.state_dir / "forgotten.sha256"
    if path.is_symlink() or cfg.state_dir.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("The local forget list must be a regular file in .state.")
    return path


def open_db(cfg: StoreConfig, *, timeout: float = 5.0) -> _IndexConnection:
    # Load once per index writer, including after a rebuild of the SQLite DB.
    # An empty set avoids both hashing and extra SQL on ordinary installs.
    path = forgotten_path(cfg)
    forgotten = set(path.read_text(encoding="ascii").splitlines()) if path.exists() else set()
    if any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in forgotten):
        raise ValueError("Invalid .state/forgotten.sha256. Repair the forget list before reindexing.")
    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(cfg.db_path), factory=_IndexConnection, timeout=timeout)
    try:
        db.forgotten = forgotten
        _initialize_db(db)
    except BaseException:
        db.close()
        raise
    return db


def _initialize_db(db: sqlite3.Connection) -> None:
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS chunks(
            id INTEGER PRIMARY KEY,
            ref TEXT UNIQUE,
            source TEXT,
            origin TEXT,
            ts TEXT,
            title TEXT,
            text TEXT,
            session TEXT,
            turn INTEGER,
            author TEXT NOT NULL DEFAULT 'unknown',
            imported INTEGER NOT NULL DEFAULT 0
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(
            text, title, content='chunks', content_rowid='id', tokenize='porter unicode61'
        );
        CREATE TABLE IF NOT EXISTS emb(id INTEGER PRIMARY KEY, v BLOB);
        CREATE TABLE IF NOT EXISTS cursor(key TEXT PRIMARY KEY, val TEXT);
        CREATE TABLE IF NOT EXISTS qmd_dirty(id INTEGER PRIMARY KEY);
        """
    )
    with db:
        db.execute("BEGIN IMMEDIATE")
        cols = {r[1] for r in db.execute("PRAGMA table_info(chunks)")}
        for name, decl in (
            ("session", "TEXT"),
            ("turn", "INTEGER"),
            ("author", "TEXT NOT NULL DEFAULT 'unknown'"),
            ("imported", "INTEGER NOT NULL DEFAULT 0"),
        ):
            if name not in cols:
                db.execute(f"ALTER TABLE chunks ADD COLUMN {name} {decl}")
        db.execute("CREATE INDEX IF NOT EXISTS conversation ON chunks(source,session,turn)")
        db.execute("CREATE INDEX IF NOT EXISTS memory_origin ON chunks(origin) WHERE source='memory'")
        highest = db.execute("SELECT coalesce(max(id), 0) FROM chunks").fetchone()[0]
        if highest > int(cur_get(db, "chunk_id") or -1):
            cur_set(db, "chunk_id", highest)


def open_ro(path: Path, *, timeout: float = 30.0) -> sqlite3.Connection:
    uri = f"{path.as_uri()}?mode=ro"
    # SQLite normally creates WAL sidecars even when a connection is read-only.
    # A standalone snapshot in a read-only directory cannot create those files.
    if path.name == "recall.db" and not os.access(path.parent, os.W_OK):
        if not any(path.with_name(path.name + s).exists() for s in ("-wal", "-journal")):
            uri += "&immutable=1"
    return sqlite3.connect(uri, uri=True, timeout=timeout)


def cur_get(db: sqlite3.Connection, key: str, default: object = None):
    row = db.execute("SELECT val FROM cursor WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def cur_set(db: sqlite3.Connection, key: str, val: object) -> None:
    db.execute("INSERT OR REPLACE INTO cursor VALUES(?,?)", (key, str(val)))


def store_chunk(
    db: sqlite3.Connection,
    ref: str,
    source: str,
    origin: str,
    ts: str,
    title: str,
    text: str,
    session: str | None = None,
    turn: int | None = None,
    author: str = "unknown",
    *,
    imported: bool = False,
) -> int:
    """Insert a chunk with monotonic ID; reject conflicting imported refs."""
    if author not in ("human", "assistant", "unknown", "automated"):
        raise ValueError(f"invalid message author: {author!r}")
    if isinstance(db, _IndexConnection) and db.forgotten and passage_hash(text) in db.forgotten:
        return 0
    old = db.execute("SELECT id, author, text FROM chunks WHERE ref=?", (ref,)).fetchone()
    if old:
        cid, prior, previous = old
        if previous != text:
            if imported:
                raise ValueError(f"imported ref conflicts with existing content: {ref}")
            return 0
        if (prior == "unknown" and author != "unknown") or (
            not imported and prior != "automated" and author == "automated"
        ):
            db.execute(
                "UPDATE chunks SET session=?, turn=?, author=?, origin=?, imported=? WHERE id=?",
                (session, turn, author, origin, int(imported), cid),
            )
            db.execute("INSERT OR IGNORE INTO qmd_dirty VALUES(?)", (cid,))
        return 0
    if author == "automated":
        return 0
    c = db.execute(
        """INSERT INTO chunks(id, ref, source, origin, ts, title, text, session, turn, author, imported)
           SELECT CAST(val AS INTEGER) + 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ? FROM cursor WHERE key='chunk_id'""",
        (ref, source, origin, ts, title, text, session, turn, author, int(imported)),
    )
    cur_set(db, "chunk_id", c.lastrowid)
    db.execute("INSERT INTO fts(rowid, text, title) VALUES(?,?,?)", (c.lastrowid, text, title))
    db.execute("INSERT OR IGNORE INTO qmd_dirty VALUES(?)", (c.lastrowid,))
    return 1


def add_message(
    db: sqlite3.Connection,
    ref: str,
    source: str,
    origin: str,
    ts: str,
    title: str,
    text: str,
    session: str | None = None,
    turn: int | None = None,
    author: str | None = None,
) -> int:
    if author is None:
        if title.endswith("· user"):
            author = "human"
        elif title.endswith("· assistant"):
            author = "assistant"
        else:
            author = "unknown"
    cleaned = clean_text(text)
    if source != "memory" and author != "human" and len(cleaned) < MIN_CHARS:
        return 0
    parts = split_pieces(cleaned, limit=None if source == "memory" else MAX_PIECES)
    added = 0
    for idx, piece in enumerate(parts):
        piece_ref = ref if idx == 0 else f"{ref}~{idx}"
        added += store_chunk(db, piece_ref, source, origin, ts, title, piece, session, turn, author)
    return added


def _jsonl_new_lines(db: sqlite3.Connection, path: str) -> Iterator[tuple[int, dict]]:
    key = "off:" + path
    off = int(cur_get(db, key, 0) or 0)
    size = os.path.getsize(path)
    if size < off:
        off = 0
    if size == off:
        return
    with open(path, "rb") as fh:
        fh.seek(off)
        while off < size:
            line = fh.readline()
            if not line.endswith(b"\n"):
                break
            start, off = off, fh.tell()
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict):
                yield start, event
    cur_set(db, key, off)


def _claude_project_origin(proj_dirname: str, home: Path) -> str:
    for candidate in dict.fromkeys((str(home), str(home.resolve()))):
        home_slug = candidate.replace(os.sep, "-")
        if proj_dirname.startswith(home_slug):
            tail = proj_dirname[len(home_slug) :]
            return "~" + tail.replace("-", "/") if tail else "~"
    return proj_dirname


def src_claude(db: sqlite3.Connection, cfg: StoreConfig) -> int:
    added = 0
    pattern = str(cfg.home / ".claude" / "projects" / "*" / "*.jsonl")
    for path in sorted(glob.glob(pattern)):
        proj = os.path.basename(os.path.dirname(path))
        origin = _claude_project_origin(proj, cfg.home)
        for turn, ev in _jsonl_new_lines(db, path):
            if ev.get("type") not in ("user", "assistant") or ev.get("isMeta") or not ev.get("uuid"):
                continue
            msg = ev.get("message") or {}
            content = msg.get("content")
            text = (
                content
                if isinstance(content, str)
                else "\n".join(
                    b.get("text", "") for b in (content or []) if isinstance(b, dict) and b.get("type") == "text"
                )
            )
            if text.lstrip().startswith(("<command-", "<local-command", "Caveat:")):
                continue
            meta = ev.get("origin")
            kind = (meta.get("kind") if isinstance(meta, dict) else None) or ev.get("turnOrigin")
            if (
                ev.get("isSidechain")
                or ev.get("isCompactSummary")
                or ev.get("isVisibleInTranscriptOnly")
                or kind in ("task-notification", "task_notification", "scheduled", "sdk", "subagent")
            ):
                author = "automated"
            elif ev["type"] == "assistant":
                author = "assistant"
            else:
                author = "human" if kind in ("human", None) else "unknown"
            session = ev.get("sessionId") or os.path.basename(path)
            added += add_message(
                db,
                "cc:" + str(ev["uuid"]),
                "claude",
                origin,
                format_iso(ev.get("timestamp")),
                "Claude Code · " + str(ev["type"]),
                text,
                session,
                turn,
                author,
            )
    return added


def src_codex(db: sqlite3.Connection, cfg: StoreConfig) -> int:
    added = 0
    files = sorted(
        glob.glob(str(cfg.home / ".codex" / "sessions" / "**" / "*.jsonl"), recursive=True)
        + glob.glob(str(cfg.home / ".codex" / "archived_sessions" / "*.jsonl"))
    )
    for path in files:
        key = "cxmeta:" + path
        name = os.path.basename(path)
        cwd, session, kind = json.loads(cur_get(db, key, '["", null, "unknown"]'))
        for turn, ev in _jsonl_new_lines(db, path):
            if turn == 0:
                cwd, session, kind = "", None, "unknown"
                db.execute("DELETE FROM cursor WHERE key=?", (key,))
            payload = ev.get("payload") or {}
            if ev.get("type") == "session_meta":
                cwd = cfg.tilde(payload.get("cwd") or "")
                session = payload.get("id") or payload.get("session_id") or name
                src = payload.get("source")
                if isinstance(src, dict) and "subagent" in src:
                    kind = "automated"
                elif src in ("cli", "vscode", "app-server", "desktop"):
                    kind = "human"
                else:
                    kind = "unknown"
                cur_set(db, key, json.dumps([cwd, session, kind]))
                continue
            if (
                ev.get("type") != "response_item"
                or payload.get("type") != "message"
                or payload.get("role") not in ("user", "assistant")
            ):
                continue
            text = "\n".join(b.get("text", "") for b in (payload.get("content") or []) if isinstance(b, dict))
            if text.lstrip().startswith(("<", "# AGENTS.md")):
                continue
            ref = f"cx:{name}:{ev.get('ordinal', ev.get('timestamp', turn))}"
            author = "assistant" if payload["role"] == "assistant" and kind != "automated" else kind
            added += add_message(
                db,
                ref,
                "codex",
                cwd,
                format_iso(ev.get("timestamp")),
                "Codex · " + str(payload["role"]),
                text,
                session,
                turn,
                author,
            )
    return added


def src_hermes(db: sqlite3.Connection, cfg: StoreConfig) -> int:
    added = 0
    candidates = [cfg.home / ".hermes" / "state.db"] + [
        Path(p) for p in sorted(glob.glob(str(cfg.home / ".hermes" / "profiles" / "*" / "state.db")))
    ]
    for path in candidates:
        if not path.is_file():
            continue
        prof = path.parent.name if path.parent.parent.name == "profiles" else "default"
        key = "hm:" + str(path)
        last = int(cur_get(db, key, 0) or 0)
        with closing(open_ro(path)) as src:
            rows = src.execute(
                """SELECT m.id, m.role, m.content, m.timestamp, s.source, m.session_id
                   FROM messages m JOIN sessions s ON s.id = m.session_id
                   WHERE m.id > ? AND m.role IN ('user', 'assistant') AND m.content IS NOT NULL
                   ORDER BY m.id""",
                (last,),
            )
            for mid, role, content, ts, source, sid in rows:
                last = mid
                if source in ("cron", "subagent"):
                    continue
                if source in ("local", "cli", "gui"):
                    author = "assistant" if role == "assistant" else "human"
                else:
                    author = "unknown"
                turn = int(ts * 1_000_000) if isinstance(ts, (float, int)) else None
                session = f"{prof}/{sid}" if sid else None
                added += add_message(
                    db,
                    f"hm:{prof}:{mid}",
                    "hermes",
                    f"profile {prof}",
                    format_iso(ts),
                    f"Hermes · {role}",
                    content,
                    session,
                    turn,
                    author,
                )
        cur_set(db, key, last)
    return added


def src_dsh(db: sqlite3.Connection, cfg: StoreConfig) -> int:
    added = 0
    lcm = cfg.home / ".dsh" / "storages" / "dsh-plugin-lcm" / "lcm.db"
    if lcm.is_file():
        last = int(cur_get(db, "dsh:lcm", 0) or 0)
        with closing(open_ro(lcm)) as src:
            rows = src.execute(
                """SELECT message_id, role, created_at, text, session_id, seq
                   FROM messages
                   WHERE created_at >= ? AND deleted_at IS NULL AND role IN ('user', 'assistant')
                   ORDER BY created_at, seq""",
                (last,),
            )
            for mid, role, ts, text, session, turn in rows:
                last = max(last, int(ts or 0))
                author = "human" if role == "user" else "assistant"
                added += add_message(
                    db,
                    f"dsh:{mid}",
                    "dsh",
                    "DSH chat",
                    format_iso(ts),
                    f"DSH · {role}",
                    text,
                    session,
                    turn,
                    author,
                )
        cur_set(db, "dsh:lcm", last)
    return added


def markdown_globs(cfg: StoreConfig) -> list[str]:
    globs = [glob.escape(str(cfg.core_path)), os.path.join(glob.escape(str(cfg.topics_dir)), "*.md")]
    if not cfg.data.get("store_only"):
        globs.extend([
            str(cfg.home / ".claude" / "projects" / "*" / "memory" / "*.md"),
            str(cfg.home / ".codex" / "memories" / "MEMORY.md"),
            str(cfg.home / ".codex" / "memories" / "memory_summary.md"),
            str(cfg.home / ".hermes" / "memories" / "*.md"),
            str(cfg.home / ".hermes" / "profiles" / "*" / "memories" / "*.md"),
            str(cfg.home / ".dsh" / "soul-md" / "memory" / "*" / "topics" / "*.md"),
            str(cfg.home / ".gemini" / "antigravity" / "brain" / "**" / "*.md"),
        ])
    for extra in cfg.data.get("extra_markdown_globs") or []:
        if isinstance(extra, str) and extra.strip():
            globs.append(str(cfg.expand_path(extra.strip())))
    return globs


def _markdown_pieces(key: str, text: str) -> dict[str, str]:
    pieces = {}
    for idx, section in enumerate(re.split(r"\n(?=#{1,3} )|\n§\n", text)):
        ref = f"{key}#{idx}"
        for part, piece in enumerate(split_pieces(clean_text(section), limit=None)):
            pieces[ref if part == 0 else f"{ref}~{part}"] = piece
    return pieces


def delete_chunk(db: sqlite3.Connection, cid: int, text: str, title: str) -> None:
    db.execute("INSERT INTO fts(fts, rowid, text, title) VALUES('delete', ?, ?, ?)", (cid, text, title))
    db.execute("DELETE FROM emb WHERE id=?", (cid,))
    db.execute("INSERT OR IGNORE INTO qmd_dirty VALUES(?)", (cid,))
    db.execute("DELETE FROM chunks WHERE id=?", (cid,))


def _replace_markdown(db: sqlite3.Connection, origin: str, ts: str, pieces: dict[str, str]) -> int:
    # Keep IDs, timestamps, and embeddings for unchanged pieces, including on a parser upgrade.
    rows = db.execute(
        "SELECT id, ref, text, title FROM chunks WHERE source='memory' AND origin=?",
        (origin,),
    ).fetchall()
    for cid, ref, text, title in rows:
        if pieces.get(ref) == text:
            del pieces[ref]
            continue
        delete_chunk(db, cid, text, title)
    return sum(
        store_chunk(db, ref, "memory", origin, ts, "Memory · " + origin, piece)
        for ref, piece in pieces.items()
    )


def drop_memory_file(db: sqlite3.Connection, cfg: StoreConfig, path: Path) -> None:
    _replace_markdown(db, cfg.tilde(path), "", {})


def _signature(cfg: StoreConfig, info: os.stat_result) -> str:
    # Read old SHA-only cursors once to recover short or previously truncated sections.
    scope = "store" if cfg.data.get("store_only") else "all"
    return f"{scope}:2:{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"


def _save_markdown(db: sqlite3.Connection, cfg: StoreConfig, path: Path, info: os.stat_result, text: str) -> int:
    key = "md:" + str(path)
    pieces = _markdown_pieces(key, text)
    added = _replace_markdown(db, cfg.tilde(path), format_iso(info.st_mtime), pieces)
    cur_set(db, key, _signature(cfg, info))
    return added


def index_markdown_file(
    db: sqlite3.Connection, cfg: StoreConfig, path: Path, *, previous: str | None = None
) -> int:
    """Refresh one note in the caller's transaction. Pass a prior signature for incremental scans."""
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or previous == _signature(cfg, info):
        return 0
    return _save_markdown(db, cfg, path, info, path.read_text(encoding="utf-8", errors="replace"))


def _note_cursors(db: sqlite3.Connection, cfg: StoreConfig) -> dict[str, str]:
    # Seek on the cursor primary key. Avoid loading transcript offsets, configured
    # external notes, or paths interpreted as patterns when a directory contains '['.
    core = "md:" + str(cfg.core_path)
    prefix = "md:" + str(cfg.topics_dir) + os.sep
    upper = prefix[:-1] + chr(ord(os.sep) + 1)
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='cursor'").fetchone():
        return {}  # Older indexes may contain only conversations.
    cursors = {}
    for key, signature in db.execute(
        "SELECT key, val FROM cursor WHERE key=? UNION ALL SELECT key, val FROM cursor WHERE key>=? AND key<?",
        (core, prefix, upper),
    ):
        name = key[len(prefix):]
        if key == core or (name.endswith(".md") and not name.startswith(".") and os.sep not in name):
            cursors[key] = signature
    return cursors


def _store_notes(cfg: StoreConfig) -> Iterator[tuple[Path, os.stat_result, int | None]]:
    """Yield direct local notes only. Keep the checked topics directory open during reads."""
    try:
        core = cfg.core_path.lstat()
    except FileNotFoundError:
        pass
    else:
        if stat.S_ISREG(core.st_mode):
            yield cfg.core_path, core, None

    try:
        directory = os.open(cfg.topics_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return  # Missing or replaced by a link. Invalidate the former contents.
        raise
    try:
        with os.scandir(directory) as entries:
            notes = (e for e in entries if e.name.endswith(".md") and not e.name.startswith("."))
            for entry in sorted(notes, key=lambda e: e.name):
                try:
                    info = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    yield cfg.topics_dir / entry.name, info, directory
    finally:
        os.close(directory)


def _note_changes(
    cfg: StoreConfig, db: sqlite3.Connection | None,
) -> Iterator[tuple[Path, os.stat_result | None, int | None]]:
    cursors = _note_cursors(db, cfg) if db is not None else {}
    with closing(_store_notes(cfg)) as files:
        for path, info, directory in files:
            if cursors.pop("md:" + str(path), None) != _signature(cfg, info):
                yield path, info, directory
    for key in cursors:
        yield Path(key[3:]), None, None


def _sync_notes(cfg: StoreConfig, db: sqlite3.Connection) -> None:
    with closing(_note_changes(cfg, db)) as changes:
        for path, info, directory in changes:
            if info is None:
                drop_memory_file(db, cfg, path)
                db.execute("DELETE FROM cursor WHERE key=?", ("md:" + str(path),))
                continue
            # Open relative to the directory descriptor so a replacement link
            # cannot redirect a read between enumeration and open.
            name = path.name if directory is not None else path
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(fd, encoding="utf-8", errors="replace") as stream:
                signature = _signature(cfg, info)
                if _signature(cfg, os.fstat(fd)) != signature:
                    raise BlockingIOError("Note changed during refresh")
                text = stream.read()
                if _signature(cfg, os.fstat(fd)) != signature:
                    raise BlockingIOError("Note changed during refresh")
            _save_markdown(db, cfg, path, info, text)


def refresh_local_notes(cfg: StoreConfig) -> str | None:
    """Return a warning if cached notes may be stale. Never start an assistant or model scan."""
    writer = cfg.state_dir / "writer.lock"
    index = cfg.index_dir / "index.lock"
    for path in (cfg.root, cfg.index_dir, cfg.state_dir, cfg.db_path, writer, index,
                 *(cfg.index_dir / ("recall.db" + suffix) for suffix in ("-shm", "-wal", "-journal"))):
        if path.is_symlink():
            raise ValueError(f"Local note refresh requires an unlinked {path.name}.")
    try:
        # In the common case only read metadata. Avoid lock files, migrations and
        # opening a writable connection when the store is already up to date.
        reader = closing(open_ro(cfg.db_path, timeout=0.05)) if cfg.db_path.exists() else nullcontext()
        with reader as db, closing(_note_changes(cfg, db)) as changes:
            if next(changes, None) is None:
                return None
        # Repeat the check under both locks in the same order as forget and undo.
        with file_lock(writer, blocking=False), file_lock(index, blocking=False):
            with closing(open_db(cfg, timeout=0.05)) as db, db:
                _sync_notes(cfg, db)
    except BlockingIOError:
        return "Local notes are busy. Cached results may be stale. Retry shortly."
    except (OSError, sqlite3.Error) as exc:
        return f"Could not refresh local notes ({exc}). Cached results may be stale. Retry with ai-memory index."
    return None


def refresh_saved_files(cfg: StoreConfig, paths: Iterable[Path]) -> None:
    """Update keyword search after a write without touching other sources or invoking a model."""
    try:
        with file_lock(cfg.index_dir / "index.lock", blocking=False), closing(open_db(cfg)) as db, db:
            for path in paths:
                index_markdown_file(db, cfg, path)
    except (OSError, sqlite3.Error) as exc:
        raise ValueError(f"Saved to disk but the index update failed ({exc}). Retry with ai-memory index.") from exc


def src_markdown(db: sqlite3.Connection, cfg: StoreConfig) -> int:
    added = 0
    remaining = dict(db.execute("SELECT key, val FROM cursor WHERE key GLOB 'md:*'"))
    seen: set[str] = set()
    for pattern in markdown_globs(cfg):
        for raw_path in sorted(glob.glob(pattern, recursive=True)):
            p = Path(raw_path)
            key = "md:" + str(p)
            if key in seen:
                continue
            seen.add(key)
            try:
                added += index_markdown_file(db, cfg, p, previous=remaining.get(key))
            except FileNotFoundError:
                continue
            remaining.pop(key, None)

    for key, signature in remaining.items():
        path = Path(key[3:])
        if cfg.data.get("store_only") and not (signature or "").startswith("store:"):
            if path != cfg.core_path and path.parent != cfg.topics_dir:
                continue  # Do not probe assistant paths after switching to store-only indexing.
        try:
            path.stat()
        except FileNotFoundError:
            drop_memory_file(db, cfg, path)
            db.execute("DELETE FROM cursor WHERE key=?", (key,))
    return added


def export_matrix(db: sqlite3.Connection, cfg: StoreConfig) -> None:
    """Export dense float16 matrix for numpy acceleration when numpy is installed."""
    try:
        import numpy as np
    except ImportError:
        return
    rows = db.execute(
        "SELECT e.id, e.v FROM emb e JOIN chunks c ON c.id = e.id WHERE c.author != 'automated' ORDER BY e.id"
    ).fetchall()
    if not rows:
        return
    dims = len(rows[0][1]) // 2
    ids = np.array([r[0] for r in rows], dtype=np.int64)
    mat = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float16).reshape(len(rows), dims)
    tmp_mat = cfg.index_dir / "emb.tmp.npy"
    tmp_ids = cfg.index_dir / "ids.tmp.npy"
    np.save(str(tmp_mat), mat)
    np.save(str(tmp_ids), ids)
    os.replace(tmp_mat, cfg.index_dir / "emb.npy")
    os.replace(tmp_ids, cfg.index_dir / "ids.npy")


def run_embeddings(db: sqlite3.Connection, cfg: StoreConfig, budget: float | None = None) -> tuple[int, int, str | None]:
    """Embed unembedded chunks via Ollama. Returns (embedded_count, remaining_count, error_or_none)."""
    model, dims = cfg.embed_model, str(cfg.embed_dims)
    if cur_get(db, "emb_model") not in (None, model) or cur_get(db, "emb_dims") not in (None, dims):
        db.execute("DELETE FROM emb")
    cur_set(db, "emb_model", model)
    cur_set(db, "emb_dims", dims)
    db.commit()

    t0 = time.monotonic()
    done = 0
    err: str | None = None
    # Walk each ID range once, even when filling a large backlog in small batches.
    upper = int(cur_get(db, "chunk_id")) + 1
    first = db.execute("SELECT length(v) / 2 FROM emb LIMIT 1").fetchone()
    width = first[0] if first else None
    while budget is None or (time.monotonic() - t0) < budget:
        rows = db.execute(
            """SELECT c.id, c.title, c.text FROM chunks c LEFT JOIN emb e ON e.id = c.id
               WHERE c.id < ? AND e.id IS NULL AND c.author != 'automated' ORDER BY c.id DESC LIMIT 64""",
            (upper,),
        ).fetchall()
        if not rows:
            break
        try:
            vecs = embed_texts(cfg, [f"{title}\n{text[:1500]}" for _, title, text in rows])
            if not isinstance(vecs, list) or len(vecs) != len(rows):
                raise ValueError(f"expected one embedding per input ({len(rows)} vectors)")
            # Some servers choose their own vector width. Require consistency across
            # the index and validate the full batch before committing any part of it.
            packed = []
            for (cid, _, _), vec in zip(rows, vecs):
                if not isinstance(vec, list) or not vec or (width is not None and len(vec) != width):
                    raise ValueError("empty or inconsistent embedding dimensions")
                width = len(vec)
                norm = math.sqrt(sum(a * a for a in vec))
                if not math.isfinite(norm) or not norm:
                    raise ValueError("embedding has a zero or non-finite norm")
                packed.append((cid, struct.pack(f"<{width}e", *(a / norm for a in vec))))
        except Exception as exc:
            err = str(exc)
            break
        with db:
            db.executemany("INSERT INTO emb VALUES(?, ?)", packed)
        upper = rows[-1][0]
        done += len(rows)

    left = db.execute(
        "SELECT count(*) FROM chunks c LEFT JOIN emb e ON e.id = c.id WHERE e.id IS NULL AND c.author != 'automated'"
    ).fetchone()[0]
    if done:
        export_matrix(db, cfg)
    return done, left, err


def qmd_refresh(db: sqlite3.Connection, cfg: StoreConfig, minutes: float = 60.0) -> str | None:
    if not cfg.enable_qmd:
        return None
    exe = shutil.which("qmd") or (
        str(cfg.home / ".local" / "bin" / "qmd") if (cfg.home / ".local" / "bin" / "qmd").exists() else None
    )
    if not exe:
        return "qmd: not installed, skipped"

    docs_dir = cfg.index_dir / "qmd-docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    exported = 0
    for cid, title, origin, ts, text in db.execute(
        """SELECT d.id, c.title, c.origin, c.ts, c.text FROM qmd_dirty d
           LEFT JOIN chunks c ON c.id = d.id AND c.author != 'automated'"""
    ):
        doc_path = docs_dir / f"c{cid}.md"
        if text is None:
            doc_path.unlink(missing_ok=True)
            continue
        tmp = doc_path.with_suffix(".tmp")
        tmp.write_text(f"# {title}\n\n{origin or ''} · {ts or ''}\n\n{text}\n", encoding="utf-8")
        tmp.replace(doc_path)
        exported += 1

    def _run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [exe, "--index", cfg.qmd_index, *args],
            capture_output=True,
            text=True,
            timeout=7200,
            check=True,
        )

    if "aim" not in _run("collection", "list").stdout:
        _run("collection", "add", str(docs_dir), "--name", "aim", "--mask", "*.md")
    _run("update")
    t0 = time.time()
    _run("embed", "--timeout", str(max(1, int(minutes))))
    with db:
        db.execute("DELETE FROM qmd_dirty")
    return f"qmd: +{exported} docs exported, embed {time.time() - t0:.0f}s"


def rebuild_source(db: sqlite3.Connection, cfg: StoreConfig, source: str) -> None:
    prefixes = {
        "claude": [f"off:{cfg.home}/.claude/"],
        "codex": [f"off:{cfg.home}/.codex/", "cxmeta:"],
        "hermes": ["hm:"],
        "dsh": ["dsh:lcm"],
        "memory": [],
    }
    if source not in prefixes:
        raise ValueError(f"unknown source for --rebuild: {source}")
    for prefix in prefixes[source]:
        db.execute("DELETE FROM cursor WHERE substr(key, 1, ?) = ?", (len(prefix), prefix))
    if source == "memory":
        db.execute("UPDATE cursor SET val = val || ':rebuild' WHERE key GLOB 'md:*'")


def import_chunks(db: sqlite3.Connection, lines: Iterable[str], *, require_provenance: bool = False) -> tuple[int, int]:
    added = 0
    total = 0
    with db:
        for line in lines:
            if not line.strip():
                continue
            r = json.loads(line)
            if require_provenance:
                role = {"human": "user", "assistant": "assistant"}.get(r.get("author"))
                if not {"turn", "session"} <= r.keys() or not role or not str(r.get("title", "")).endswith("· " + role):
                    raise ValueError("invalid provenance fields")
            total += 1
            added += store_chunk(
                db,
                r["ref"],
                r["source"],
                r.get("origin", ""),
                r.get("ts", ""),
                r.get("title", ""),
                r["text"],
                r.get("session"),
                r.get("turn"),
                r.get("author", "unknown"),
                imported=True,
            )
    return added, total


def index_stats(cfg: StoreConfig) -> list[str]:
    if not cfg.db_path.exists():
        return ["no index yet — run `ai-memory index`"]
    lines: list[str] = []
    with closing(open_ro(cfg.db_path)) as db:
        for src, count in db.execute("SELECT source, count(*) FROM chunks GROUP BY source ORDER BY 2 DESC"):
            lines.append(f"  {src:<10} {count:7d} chunks")
        total = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        embedded = db.execute("SELECT count(*) FROM emb").fetchone()[0]
        model = cur_get(db, "emb_model") or "none"
        size_mb = cfg.db_path.stat().st_size / 1e6
        lines.append(f"  total {total} chunks, {embedded} embedded ({model}), db {size_mb:.1f} MB")
    return lines


def run_index(
    cfg: StoreConfig,
    *,
    no_embed: bool = False,
    embed_seconds: float | None = None,
    rebuild: str | None = None,
    import_stream: Iterable[str] | None = None,
    provenance_v1: bool = False,
) -> tuple[int, list[str]]:
    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    try:
        lock_ctx = file_lock(cfg.index_dir / "index.lock", blocking=False)
        with lock_ctx:
            with closing(open_db(cfg)) as db:
                if import_stream is not None:
                    if not provenance_v1:
                        return 1, ["sender upgrade needed: pass --provenance-v1 with --import"]
                    added, total = import_chunks(db, import_stream, require_provenance=True)
                    lines.append(f"imported {added}/{total} v1")
                    return 0, lines

                if rebuild:
                    if cfg.data.get("store_only") and rebuild != "memory":
                        return 1, ["store_only is enabled. Only --rebuild memory is available."]
                    with db:
                        rebuild_source(db, cfg, rebuild)

                t0 = time.time()
                failed: list[str] = []
                sources = []
                if not cfg.data.get("store_only"):
                    sources = [
                        ("claude", src_claude),
                        ("codex", src_codex),
                        ("hermes", src_hermes),
                        ("dsh", src_dsh),
                    ]
                sources.append(("memory", src_markdown))
                for name, fn in sources:
                    try:
                        with db:
                            n = fn(db, cfg)
                        lines.append(f"  {name:<8} +{n}")
                    except Exception as exc:
                        failed.append(name)
                        lines.append(f"  {name:<8} error: {type(exc).__name__}: {exc}")
                lines.append(f"  scanned in {time.time() - t0:.1f}s")

                keyword_only = cfg.index_mode == "keyword"
                if keyword_only:
                    lines.append("  keyword-only mode: skipping embeddings")
                elif not no_embed:
                    done, left, err = run_embeddings(db, cfg, budget=embed_seconds)
                    if err:
                        lines.append(f"  embeddings skipped ({err}) — keyword search works")
                    else:
                        lines.append(f"  embedded {done} chunks ({left} remaining)")
                    qmsg = qmd_refresh(db, cfg, minutes=(embed_seconds or 3600) / 60.0)
                    if qmsg:
                        lines.append(f"  {qmsg}")

                if failed:
                    lines.append("failed to index: " + ", ".join(failed))
                    return 1, lines
                return 0, lines
    except BlockingIOError:
        return 1, ["index already running; retry later"]
