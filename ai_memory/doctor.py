"""Local readiness checks that do not open a user's transcripts or call services."""

from __future__ import annotations

import os
import platform
import sqlite3
from contextlib import closing

from ai_memory.config import StoreConfig
from ai_memory.indexer import open_ro
from ai_memory.publish import publish_all, render_block


def diagnose(cfg: StoreConfig, command: str) -> tuple[int, list[str]]:
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE probe USING fts5(text, tokenize='porter unicode61')")
    lines = [f"OK    Python {platform.python_version()} · SQLite {sqlite3.sqlite_version} · FTS5"]
    if not cfg.core_path.is_file():
        return 1, lines + [f"SETUP Missing {cfg.core_path}. Run `{command} setup`."]
    if not os.access(cfg.root, os.W_OK):
        return 1, lines + [f"ERROR Store is read-only at {cfg.root}. Check its permissions."]
    lines.append(f"OK    Store at {cfg.root}")
    lines.append(f"      Sources: {cfg.index_scope}")
    lines.append(f"      Search mode: {cfg.index_mode}")
    if cfg.remote.get("host"):
        lines.append("      SSH enabled. Use recall --local to search this device.")
    if cfg.db_path.is_file():
        with closing(open_ro(cfg.db_path)) as db:
            db.execute("SELECT rowid FROM fts WHERE fts MATCH 'healthcheck' LIMIT 1").fetchone()
            count = db.execute("SELECT count(*) FROM chunks").fetchone()[0]
        lines.append(f"OK    Local index · {count} chunks")
    else:
        lines.append(f"NEXT  No index yet. Run `{command} index` or save a note with remember.")
    render_block(cfg.core_path.read_text(encoding="utf-8-sig"))
    changed, preview = publish_all(cfg, check=True)
    lines.extend(preview)
    if changed:
        lines.append(f"NEXT  Inspect pending changes with `{command} publish --dry-run`.")
    return 0, lines
