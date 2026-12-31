"""Save a user-authored fact locally and make it searchable immediately."""

from __future__ import annotations

from datetime import datetime

from ai_memory.config import StoreConfig, file_lock
from ai_memory.history import write_version
from ai_memory.indexer import refresh_saved_files
from ai_memory.review import check_plain_line
from ai_memory.updates import duration_value, isolated_entry, replacement_index


def remember(
    cfg: StoreConfig, text: str, *, core: bool = False, replaces: str | None = None, command: str | None = None
) -> str:
    """Save or correct one note in the selected file, without scanning other sources."""
    text = text.strip()
    check_plain_line(text)
    if replaces is not None:
        check_plain_line(replaces)
    if not cfg.core_path.is_file():
        raise ValueError("Missing core.md. Run ai-memory init to finish setup.")
    path = cfg.core_path if core else cfg.topics_dir / "notes.md"
    if path.is_symlink() or not path.resolve().is_relative_to(cfg.root):
        raise ValueError(f"Expected a file inside the memory store at {path}")

    with file_lock(cfg.state_dir / "writer.lock"):
        current = path.read_bytes().decode("utf-8") if path.exists() else ""
        newline = "\r\n" if "\r\n" in current else "\n"
        line = f"- {text}"
        lines = current.removeprefix("\ufeff").splitlines()
        index = replacement_index(lines, line, core=core, replaces=replaces)
        exists = line in lines
        detail = ""
        if index is not None and replaces is None:
            previous, proposed = duration_value(lines[index]), duration_value(line)
            exists = previous == proposed
            detail = f" ({previous} → {proposed})"
        if not exists:
            stamp = f"## {datetime.now():%Y-%m-%d %H:%M}"
            if index is not None:
                # Change only the selected entry. Keep surrounding Markdown,
                # mixed line endings and unrelated citation positions intact.
                raw = current.splitlines(keepends=True)
                raw[index] = raw[index].replace(lines[index], line, 1)
                if not core and isolated_entry(lines, index):
                    raw[index - 1] = raw[index - 1].replace(lines[index - 1], stamp, 1)
                updated = "".join(raw)
            else:
                updated = current
                if updated and not updated.endswith("\n"):
                    updated += newline
                if not core:
                    updated += stamp + newline
                updated += line + newline
            if core and len(updated) > cfg.max_core_chars:
                raise ValueError("This exceeds the core.md budget. Save it without --core or trim core.md.")
            action = "update" if index is not None else "remember"
            write_version(cfg, path, updated, action=action, expected=current)

    refresh_saved_files(cfg, [path])
    target = path.relative_to(cfg.root).as_posix()
    if index is not None and not exists:
        undo = f"Run `{command} undo --target {target}` to revert." if command else "Use undo in this store to revert."
        return f"Updated one note in {target}{detail} and refreshed local search. {undo}"
    action = "Already saved" if exists else "Saved"
    return f"{action} in {target} and indexed locally."
