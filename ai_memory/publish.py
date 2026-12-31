"""Publish core.md between managed markers in every detected assistant instruction file."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from ai_memory.config import DEFAULT_TARGETS, StoreConfig

BEGIN_PREFIX = "<!-- AI-MEMORY:BEGIN"
BEGIN_HEADER = (
    "<!-- AI-MEMORY:BEGIN — generated from core.md by ai-memory publish; edit the source, not this block -->"
)
END_MARKER = "<!-- AI-MEMORY:END -->"
BEGIN_RE = re.compile(r"<!-- AI-MEMORY:BEGIN[^\n]*-->")


@dataclass(frozen=True)
class Target:
    name: str
    path: Path
    position: str  # "top" | "bottom"


def discover_targets(cfg: StoreConfig) -> list[Target]:
    """Return configured + auto-detected assistant instruction targets whose parent directory exists."""
    seen: set[Path] = set()
    found: list[Target] = []

    raw_specs: list[dict[str, str]] = list(DEFAULT_TARGETS)
    for custom in cfg.data.get("targets") or []:
        if isinstance(custom, dict) and custom.get("path"):
            raw_specs.append(
                {
                    "name": str(custom.get("name") or Path(str(custom["path"])).name),
                    "path": str(custom["path"]),
                    "position": str(custom.get("position") or "top"),
                }
            )

    for spec in raw_specs:
        path = cfg.expand_path(spec["path"])
        pos = spec.get("position", "top")
        if pos not in ("top", "bottom"):
            pos = "top"
        if path.parent.exists() and path not in seen:
            seen.add(path)
            found.append(Target(name=spec["name"], path=path, position=pos))

    profiles_dir = cfg.home / ".hermes" / "profiles"
    if profiles_dir.is_dir():
        for soul in sorted(profiles_dir.glob("*/SOUL.md")):
            if soul not in seen:
                seen.add(soul)
                found.append(Target(name=f"Hermes:{soul.parent.name}", path=soul, position="bottom"))

    return found


def render_block(core_text: str) -> str:
    if BEGIN_PREFIX in core_text or END_MARKER in core_text:
        raise ValueError("core.md contains nested AI-MEMORY markers")
    return f"{BEGIN_HEADER}\n{core_text.strip()}\n{END_MARKER}"


def merge_managed_block(existing: str, core_text: str, position: str = "top") -> str:
    """Replace a single managed block in `existing`, preserving all user text outside it.

    Rejects partial, duplicate, reversed, or nested markers instead of silently corrupting a file.
    """
    block = render_block(core_text)
    begins = list(BEGIN_RE.finditer(existing))
    ends = list(re.finditer(re.escape(END_MARKER), existing))

    if not begins and not ends:
        if not existing.strip():
            return block + "\n"
        if position == "bottom":
            return existing.rstrip("\r\n") + "\n\n" + block + "\n"
        return block + "\n\n" + existing.lstrip("\r\n")

    if len(begins) != 1 or len(ends) != 1:
        raise ValueError("malformed AI-MEMORY marker block (expected exactly one BEGIN and one END)")
    if ends[0].start() < begins[0].end():
        raise ValueError("reversed AI-MEMORY markers (END appears before BEGIN)")

    left = existing[: begins[0].start()]
    right = existing[ends[0].end() :]
    return left + block + right


def publish_all(
    cfg: StoreConfig,
    *,
    check: bool = False,
    dry_run: bool = False,
) -> tuple[int, list[str]]:
    """Publish core.md to every discovered target.

    Returns (stale_or_updated_count, log_lines). In check mode, nonzero count indicates stale files.
    """
    if not cfg.core_path.exists():
        raise FileNotFoundError(f"missing {cfg.core_path} — run `ai-memory init` first")

    core = cfg.core_path.read_text(encoding="utf-8")
    lines: list[str] = []
    if len(core) > cfg.max_core_chars:
        lines.append(
            f"WARNING: core.md is {len(core)} chars (budget {cfg.max_core_chars}); "
            "trim it or move detail to topics/"
        )

    targets = discover_targets(cfg)
    if not targets:
        lines.append("no assistant targets detected (add custom paths under `targets` in config.json)")
        return 0, lines

    changed = 0
    for target in targets:
        old = target.path.read_text(encoding="utf-8") if target.path.exists() else ""
        new = merge_managed_block(old, core, position=target.position)
        if new == old:
            lines.append(f"  ok       {target.name:20} {cfg.tilde(target.path)}")
            continue
        changed += 1
        if check:
            lines.append(f"  STALE    {target.name:20} {cfg.tilde(target.path)}")
            continue
        if dry_run:
            lines.append(f"  would    {target.name:20} {cfg.tilde(target.path)}")
            continue

        cfg.backups_dir.mkdir(parents=True, exist_ok=True)
        try:
            rel = str(target.path.relative_to(cfg.home)).replace(os.sep, "__")
        except ValueError:
            rel = str(target.path).lstrip(os.sep).replace(os.sep, "__")
        orig = cfg.backups_dir / f"{rel}.orig"
        if target.path.exists() and not orig.exists():
            shutil.copy2(target.path, orig)

        tmp = target.path.with_name(target.path.name + ".ai-memory.tmp")
        tmp.write_text(new, encoding="utf-8")
        if target.path.exists():
            shutil.copymode(target.path, tmp)
        os.replace(tmp, target.path)
        lines.append(f"  updated  {target.name:20} {cfg.tilde(target.path)}")

    status = (
        f"out of date: {changed}"
        if check
        else (f"would update: {changed}" if dry_run else f"published ({changed} updated)")
    )
    lines.append(f"core.md: {len(core)} chars · {status}")
    return changed, lines
