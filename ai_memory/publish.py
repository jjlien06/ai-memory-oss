"""Publish core.md between managed markers in every detected assistant instruction file."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

from ai_memory.config import DEFAULT_TARGETS, StoreConfig, file_lock

BEGIN_PREFIX = "<!-- AI-MEMORY:BEGIN"
BEGIN_HEADER = (
    "<!-- AI-MEMORY:BEGIN — generated from core.md by ai-memory publish; edit the source, not this block -->"
)
END_MARKER = "<!-- AI-MEMORY:END -->"
MARKER_RE = re.compile(r"<!--\s*AI-MEMORY:", re.I)
BEGIN_RE = re.compile(r"<!-- AI-MEMORY:BEGIN\b[^\r\n]*?-->")


@dataclass(frozen=True)
class Target:
    name: str
    path: Path
    position: str  # "top" | "bottom"


def discover_targets(cfg: StoreConfig) -> list[Target]:
    """Return configured + auto-detected assistant instruction targets whose parent directory exists."""
    seen: set[Path] = set()
    found: list[Target] = []

    auto_detect = cfg.data.get("auto_detect_targets", True)
    # Explicit entries can override a built-in target's name or placement.
    for spec in cfg.data.get("targets", []):
        path = cfg.expand_path(spec["path"])
        if not path.parent.is_dir():
            raise ValueError(f"missing target directory {path.parent} — create it or update targets in config.json")
        if path not in seen:
            seen.add(path)
            found.append(Target(str(spec.get("name") or path.name), path, spec.get("position", "top")))

    if not auto_detect:
        return found
    for spec in DEFAULT_TARGETS:
        path = cfg.expand_path(spec["path"])
        if path.parent.is_dir() and path not in seen:
            seen.add(path)
            found.append(Target(spec["name"], path, spec["position"]))

    profiles_dir = cfg.home / ".hermes" / "profiles"
    if profiles_dir.is_dir():
        for soul in sorted(profiles_dir.glob("*/SOUL.md")):
            if soul not in seen:
                seen.add(soul)
                found.append(Target(name=f"Hermes:{soul.parent.name}", path=soul, position="bottom"))

    return found


def render_block(core_text: str) -> str:
    if MARKER_RE.search(core_text):
        raise ValueError("core.md contains nested AI-MEMORY markers")
    body = core_text.replace("\r\n", "\n").strip("\r\n")
    return f"{BEGIN_HEADER}\n{body}\n{END_MARKER}"


def merge_managed_block(existing: str, core_text: str, position: str = "top") -> str:
    """Replace a single managed block in `existing`, preserving all user text outside it.

    Rejects partial, duplicate, reversed, or nested markers instead of silently corrupting a file.
    """
    first_break = re.search(r"\r\n?|\n", existing)
    newline = first_break[0] if first_break else "\n"
    block = render_block(core_text).replace("\n", newline)
    markers = list(MARKER_RE.finditer(existing))
    if not markers:
        # Keep the BOM first, and never trim user-authored whitespace.
        bom = "\ufeff" if existing.startswith("\ufeff") else ""
        body = existing.removeprefix(bom)
        if not body:
            return bom + block + newline
        if position == "bottom":
            gap = newline if body.endswith(newline) else newline * 2
            return existing + gap + block + newline
        return bom + block + newline * 2 + body

    if len(markers) == 2 and existing.startswith(END_MARKER, markers[0].start()):
        raise ValueError("reversed AI-MEMORY markers (END appears before BEGIN)")
    begin = BEGIN_RE.match(existing, markers[0].start())
    end = markers[-1].start()
    if len(markers) != 2 or not begin or begin.end() > end or not existing.startswith(END_MARKER, end):
        raise ValueError("malformed AI-MEMORY markers (expected exactly one complete BEGIN and one END)")
    return existing[:begin.start()] + block + existing[end + len(END_MARKER):]


@dataclass(frozen=True)
class _Change:
    path: Path
    old: bytes | None
    new: bytes
    backup: Path | None


def _backup_path(cfg: StoreConfig, path: Path) -> Path:
    # Keep conventional names, but don't flatten a/b.md and a__b.md to the same backup.
    if path.is_relative_to(cfg.home):
        parts = path.relative_to(cfg.home).parts
        name = "__".join(parts) + ".orig"
        if len(os.fsencode(name)) <= 255 and all("__" not in p and p == p.strip("_") for p in parts):
            return cfg.backups_dir / name
    digest = hashlib.sha256(os.fsencode(path)).hexdigest()[:16]
    return cfg.backups_dir / f"target__{digest}__{path.name[:48]}.orig"


def _read_target(path: Path) -> bytes | None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(mode):
        raise ValueError(f"{path} must be a regular file")
    return path.read_bytes()


def _stage(stack: ExitStack, path: Path, data: bytes) -> Path:
    # A private sibling temp file allows atomic replacement on the same filesystem.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ai-memory-", delete=False) as fh:
        tmp = Path(fh.name)
        stack.callback(tmp.unlink, missing_ok=True)
        fh.write(data)
    return tmp


def _apply(cfg: StoreConfig, changes: list[_Change]) -> None:
    with file_lock(cfg.state_dir / "writer.lock"), ExitStack() as stack:
        backups = []
        writes = []
        for change in changes:
            tmp = _stage(stack, change.path, change.new)
            if change.old is not None:
                shutil.copymode(change.path, tmp)
                if change.backup and not change.backup.exists():
                    cfg.backups_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                    backups.append((_stage(stack, change.backup, change.old), change.backup))
            writes.append((tmp, change.path))

        # Catch concurrent edits before replacing any file. Each rename is atomic.
        for change in changes:
            if _read_target(change.path) != change.old:
                raise ValueError(f"{change.path} changed during publish — review and retry")
        for tmp, path in backups + writes:
            os.replace(tmp, path)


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

    core = cfg.core_path.read_text(encoding="utf-8-sig")
    lines: list[str] = []
    if len(core) > cfg.max_core_chars:
        lines.append(
            f"WARNING: core.md is {len(core)} chars (budget {cfg.max_core_chars}); "
            "trim it or move detail to topics/"
        )

    if cfg.data.get("auto_detect_targets", True) and cfg.data.get("target_policy_version") != 1:
        # v0.4.0 did not record declining discovery. During upgrades, keep
        # explicit destinations but never infer consent from installed apps.
        lines.append("Automatic destinations paused for this older store. Run ai-memory setup to select assistants.")
        cfg = replace(cfg, data={**cfg.data, "auto_detect_targets": False})
    targets = discover_targets(cfg)
    if not targets:
        render_block(core)  # Validate core.md even before any assistants are set up.
        lines.append("no assistant targets configured or detected (run ai-memory setup to connect assistants)")
        return 0, lines

    changes: list[_Change] = []
    protected_paths = {cfg.core_path.resolve(), cfg.config_path.resolve()}
    seen: set[Path] = set()
    for target in targets:
        label = f"{target.name:20} {cfg.tilde(target.path)}"
        if target.path.is_symlink() and not target.path.exists():
            raise ValueError(f"{target.path} is a broken symlink — repair it before publishing")
        path = target.path.resolve()
        if path in seen:
            continue
        seen.add(path)
        if path != target.path:
            label += f" → {cfg.tilde(path)}"
        if path in protected_paths:
            raise ValueError(f"{target.path} points to a store file — update targets in config.json")
        old = _read_target(path)
        try:
            before = (old or b"").decode("utf-8")
            new = merge_managed_block(before, core, position=target.position).encode("utf-8")
        except ValueError as exc:
            raise ValueError(f"{target.path}: {exc}") from exc
        if new == old:
            lines.append(f"  ok       {label}")
            continue

        backup = _backup_path(cfg, target.path) if old is not None else None
        if backup and (backup.is_symlink() or (backup.exists() and not backup.is_file())):
            raise ValueError(f"{backup} must be a regular backup file")
        changes.append(_Change(path, old, new, backup))
        if check:
            lines.append(f"  STALE    {label}")
        elif dry_run:
            action = "replace block" if BEGIN_PREFIX in before else f"insert at {target.position}"
            if old is None:
                action = "create file"
            lines.append(f"  would {action:16} {label}")
            if backup and not backup.exists():
                lines.append(f"    backup → {cfg.tilde(backup)}")
        else:
            lines.append(f"  updated  {label}")

    if changes and not (check or dry_run):
        _apply(cfg, changes)
    changed = len(changes)
    status = (
        f"out of date: {changed}"
        if check
        else (f"would update: {changed}" if dry_run else f"published ({changed} updated)")
    )
    lines.append(f"core.md: {len(core)} chars · {status}")
    return changed, lines
