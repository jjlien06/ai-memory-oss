"""Crash-safe diff collector for newly added lines in assistant-local memory files."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
import time
import uuid
from pathlib import Path

from ai_memory.config import (
    DEFAULT_HARVEST_SOURCES,
    PRIVATE_KEY_RE,
    PRIVATE_LIFE_RE,
    SECRET_RE,
    SENSITIVE_RE,
    StoreConfig,
    atomic_write,
    file_lock,
)

BLOCK_RE = re.compile(r"<!-- AI-MEMORY:BEGIN.*?<!-- AI-MEMORY:END -->", re.S)


def clean_for_harvest(text: str) -> str:
    stripped = BLOCK_RE.sub("", text)
    stripped = PRIVATE_KEY_RE.sub("[redacted]", stripped)
    sensitive = (SECRET_RE, SENSITIVE_RE, PRIVATE_LIFE_RE)
    return "\n".join(
        "[redacted]" if any(rx.search(line) for rx in sensitive) else line
        for line in stripped.splitlines()
    )


def _snap_path(cfg: StoreConfig, rel: str) -> Path:
    return cfg.state_dir / "snapshots" / (hashlib.sha1(rel.encode("utf-8")).hexdigest()[:16] + ".txt")


def _deliver(cfg: StoreConfig, journal: Path) -> str | None:
    """Replay or finish a committed harvest journal atomically."""
    batch = json.loads(journal.read_text(encoding="utf-8"))
    out_path: str | None = None
    if batch.get("name"):
        cfg.inbox_dir.mkdir(parents=True, exist_ok=True)
        out = cfg.inbox_dir / batch["name"]
        archived = cfg.inbox_dir / "processed" / out.name
        existing = archived if archived.exists() else out
        if existing.exists():
            if existing.read_text(encoding="utf-8") != batch["body"]:
                raise RuntimeError(f"harvest batch collision for {out.name}")
        else:
            atomic_write(out, batch["body"])
        out_path = str(out)
    for rel_name, content in (batch.get("updates") or {}).items():
        atomic_write(cfg.state_dir / rel_name, content)
    journal.unlink(missing_ok=True)
    return out_path


def run_harvest(cfg: StoreConfig, *, baseline: bool = False) -> tuple[int, str]:
    if cfg.data.get("store_only"):
        return 0, "harvest skipped (store_only is enabled)"
    snap_dir = cfg.state_dir / "snapshots"
    snap_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    with file_lock(cfg.state_dir / "writer.lock"):
        journal = cfg.state_dir / "harvest-pending.json"
        if journal.exists():
            replayed = _deliver(cfg, journal)
            if replayed:
                return 0, replayed

        updates: dict[str, str] = {}
        sections: list[str] = []

        for spec in DEFAULT_HARVEST_SOURCES:
            platform = spec["platform"]
            items: list[str] = []
            for pattern in spec["globs"]:
                for f in sorted(cfg.home.glob(pattern)):
                    if not f.is_file():
                        continue
                    rel = cfg.tilde(f)
                    now = clean_for_harvest(f.read_text(encoding="utf-8", errors="replace"))
                    sp = _snap_path(cfg, rel)
                    raw = sp.read_text(encoding="utf-8") if sp.exists() else None
                    if raw == now:
                        continue
                    updates[str(sp.relative_to(cfg.state_dir))] = now
                    if baseline:
                        continue
                    before = clean_for_harvest(raw) if raw is not None else ""
                    added = [
                        line[2:]
                        for line in difflib.ndiff(before.splitlines(), now.splitlines())
                        if line.startswith("+ ") and line[2:].strip()
                    ]
                    if added:
                        tag = " (new file)" if raw is None else ""
                        items.append(f"### {clean_for_harvest(rel)}{tag}\n" + "\n".join(added))
            if items:
                sections.append(f"## {platform}\n\n" + "\n\n".join(items))

        name = ""
        body = ""
        if sections:
            machine = cfg.host_name
            name = f"{time.strftime('%Y-%m-%d')}-{machine}-{uuid.uuid4().hex[:16]}.md"
            body = (
                f"# Harvest {time.strftime('%Y-%m-%d %H:%M')} on {machine} — added lines per source (unreviewed)\n\n"
                + "\n\n".join(sections)
                + "\n"
            )

        out_path: str | None = None
        if updates:
            atomic_write(journal, json.dumps({"name": name, "body": body, "updates": updates}))
            out_path = _deliver(cfg, journal)

        if out_path:
            return 0, out_path
        return 0, ("baseline snapshot taken" if baseline else "nothing new")
