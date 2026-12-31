"""Optional multi-machine SSH chunk shipping with versioned import acknowledgment."""

from __future__ import annotations

import json
import os
import re
import shlex
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from typing import Callable

from ai_memory.config import StoreConfig, atomic_write, file_lock
from ai_memory.indexer import open_ro

COLUMNS = "id,ref,source,origin,ts,title,text,session,turn,author"
ELIGIBLE = (
    "FROM chunks WHERE source IN ('claude','codex','dsh','hermes') "
    "AND imported=0 AND author IN ('human','assistant')"
)


def encode_row(row: sqlite3.Row, host_prefix: str) -> str:
    record = dict(row)
    record.pop("id", None)
    if record.get("source") == "hermes":
        for field in ("ref", "session"):
            if record.get(field):
                record[field] = f"{host_prefix}/{record[field]}"
    return json.dumps(record, ensure_ascii=False) + "\n"


def default_ssh_transport(cfg: StoreConfig, host: str, payload: str, count: int) -> tuple[bool, str]:
    remote = cfg.remote
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=15"]
    ssh_key = str(remote.get("ssh_key") or "").strip()
    if ssh_key:
        cmd += ["-i", str(cfg.expand_path(ssh_key)), "-o", "IdentitiesOnly=yes"]
    remote_bin = str(remote.get("remote_bin") or "ai-memory")
    remote_dir = str(remote.get("remote_dir") or "~/AI-Memory")
    remote_cmd = f"exec {shlex.quote(remote_bin)} --dir {shlex.quote(remote_dir)} index --import --provenance-v1"
    cmd += ["--", host, remote_cmd]
    try:
        proc = subprocess.run(cmd, input=payload, capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"not sent ({type(exc).__name__})"

    ack = re.fullmatch(r"imported (\d+)/(\d+) v1", proc.stdout.strip())
    if proc.returncode != 0 or not ack or int(ack.group(2)) != count or int(ack.group(1)) > count:
        reason = next(
            (
                s
                for s in ("timed out", "Host key verification failed", "Permission denied", "index already running")
                if s in proc.stderr
            ),
            "no valid import acknowledgment",
        )
        return False, f"{reason} (exit {proc.returncode})"
    return True, proc.stdout.strip()


def run_ship(
    cfg: StoreConfig,
    *,
    dry_run: bool = False,
    transport: Callable[[StoreConfig, str, str, int], tuple[bool, str]] | None = None,
) -> tuple[int, list[str]]:
    remote = cfg.remote
    host = str(remote.get("host") or "").strip()
    if not host:
        return 0, ["ship: no remote.host configured; skipped"]
    if not cfg.db_path.exists():
        return 1, ["ship: no local index yet — run `ai-memory index` first"]

    batch_size = int(remote.get("batch_size") or 5000)
    max_batches = int(remote.get("max_batches") or 3)
    first_ts = str(remote.get("first_ts") or "").strip()
    mark = cfg.state_dir / "shipped_id"
    send_fn = transport or default_ssh_transport
    logs: list[str] = []

    def _drain(db: sqlite3.Connection) -> int:
        db.row_factory = sqlite3.Row
        since = int(mark.read_text(encoding="utf-8").strip()) if mark.exists() else None
        where = ELIGIBLE + (" AND ts >= ?" if (since is None and first_ts) else "")
        args: list[object] = [first_ts] if (since is None and first_ts) else []
        where += " AND id > ?"
        last = since or 0
        failed = False

        for _ in range(max_batches):
            rows = db.execute(
                f"SELECT {COLUMNS} {where} ORDER BY id LIMIT ?",
                (*args, last, batch_size),
            ).fetchall()
            if not rows or dry_run:
                break
            payload = "".join(encode_row(r, cfg.host_name) for r in rows)
            ok, msg = send_fn(cfg, host, payload, len(rows))
            if not ok:
                logs.append(f"  ship: {msg}")
                failed = True
                break
            last = rows[-1]["id"]
            atomic_write(mark, str(last))
            logs.append(f"  ship: acknowledged {len(rows)} chunks (ids {rows[0]['id']}..{last})")
            if len(rows) < batch_size:
                break

        pending_count, oldest = db.execute(
            f"SELECT count(*), min(ts) {where}", (*args, last)
        ).fetchone()
        suffix = f" since {oldest}" if oldest else ""
        logs.append(f"  ship: {pending_count} pending{suffix}")
        return 1 if failed else 0

    with closing(open_ro(cfg.db_path)) as db:
        if dry_run:
            return _drain(db), logs
        cfg.state_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(cfg.state_dir / "ship.lock"):
            return _drain(db), logs
