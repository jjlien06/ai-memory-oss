"""Save a user-authored fact locally and make it searchable immediately."""

from __future__ import annotations

from datetime import datetime

from ai_memory.config import StoreConfig, file_lock
from ai_memory.history import write_version
from ai_memory.indexer import refresh_saved_files
from ai_memory.review import check_plain_line


def remember(cfg: StoreConfig, text: str, *, core: bool = False) -> str:
    """Only read the destination file. Indexing a note never contacts a model."""
    text = text.strip()
    check_plain_line(text)
    if not cfg.core_path.is_file():
        raise ValueError("Missing core.md. Run ai-memory init to finish setup.")
    path = cfg.core_path if core else cfg.topics_dir / "notes.md"
    if path.is_symlink() or not path.resolve().is_relative_to(cfg.root):
        raise ValueError(f"Expected a file inside the memory store at {path}")

    with file_lock(cfg.state_dir / "writer.lock"):
        current = path.read_bytes().decode("utf-8") if path.exists() else ""
        newline = "\r\n" if "\r\n" in current else "\n"
        line = f"- {text}"
        exists = line in current.splitlines()
        if not exists:
            updated = current
            if updated and not updated.endswith("\n"):
                updated += newline
            if not core:
                # Each entry has its own section so adding a note keeps old citations stable.
                updated += f"## {datetime.now():%Y-%m-%d %H:%M}{newline}"
            updated += line + newline
            if core and len(updated) > cfg.max_core_chars:
                raise ValueError("This exceeds the core.md budget. Save it without --core or trim core.md.")
            write_version(cfg, path, updated, action="remember", expected=current)

    refresh_saved_files(cfg, [path])
    action = "Already saved" if exists else "Saved"
    return f"{action} in {path.relative_to(cfg.root)} and indexed locally."
