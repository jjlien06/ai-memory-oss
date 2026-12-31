"""Preview and confirm removal of literal matches from this device's memory store."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path

from ai_memory.config import StoreConfig, atomic_write, file_lock, redact
from ai_memory.history import matching_history, purge_matching_history
from ai_memory.indexer import delete_chunk, forgotten_path, index_markdown_file, open_db, open_ro, passage_hash
from ai_memory.recall import snippet

SCOPE = (
    "Removes whole matching lines in core.md and topics, matching local passages and matching undo records. "
    "Blocks identical passages on reindex. External logs, published files, proposals, Git, backups and other "
    "devices are unchanged. This cannot be undone."
)


class PreviewChanged(ValueError):
    """The user must review a new plan before applying it."""


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _summary(counts: dict) -> str:
    return (
        f"{_count(counts['lines'], 'note line')}, {_count(counts['chunks'], 'indexed passage')} "
        f"and {_count(counts['history'], 'undo record')}"
    )


@dataclass
class _Plan:
    edits: dict[Path, tuple[bytes, str]] = field(default_factory=dict)
    matches: dict[int, str] = field(default_factory=dict)
    files: list[dict] = field(default_factory=list)
    examples: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)

    def example(self, text: str, phrase: str) -> None:
        if len(self.examples) < 4:
            text = re.sub(r"^## \d{4}-\d{2}-\d{2} \d{2}:\d{2}\r?\n(?=- )", "", text)
            excerpt = snippet(text, [phrase], width=200)
            if excerpt and excerpt not in self.examples:
                self.examples.append(excerpt)

    def preview(self, cfg: StoreConfig, phrase: str) -> dict:
        counts = {
            "chunks": len(self.matches),
            "lines": sum(item["lines"] for item in self.files),
            "history": len(self.history),
        }
        # Bind confirmation to all matched content, including the *other* lines
        # of files that will be rewritten. Never persist the plaintext phrase.
        version = hashlib.sha256(json.dumps([str(cfg.root), phrase, sorted(self.history)]).encode())
        for path, (raw, _) in self.edits.items():
            version.update(json.dumps([str(path), hashlib.sha256(raw).hexdigest()]).encode())
        for cid, digest in self.matches.items():
            version.update(f"{cid}:{digest}".encode())
        return {
            "version": version.hexdigest()[:24], "changed": sum(counts.values()), "counts": counts,
            "files": self.files, "examples": self.examples, "scope": SCOPE,
        }


def _plan(cfg: StoreConfig, phrase: str) -> _Plan:
    result = _Plan(history=matching_history(cfg, phrase))
    if cfg.topics_dir.is_symlink() or cfg.core_path.is_symlink():
        raise ValueError("Forget requires a regular core.md and topics directory.")
    for path in [cfg.core_path, *sorted(cfg.topics_dir.glob("*.md"))]:
        if path.is_symlink() or not path.is_file():
            continue
        raw = path.read_bytes()
        lines = raw.decode("utf-8-sig").splitlines(keepends=True)
        remove = {i for i, line in enumerate(lines) if phrase in line.casefold()}
        if not remove:
            continue
        result.files.append({"path": path.relative_to(cfg.root).as_posix(), "lines": len(remove)})
        result.example(lines[min(remove)], phrase)
        if path.name == "notes.md":
            # Discard an empty, machine-generated heading only for an isolated
            # entry written by remember. Keep user headings and other entries.
            for i in tuple(remove):
                if (
                    i > 0 and lines[i].startswith("- ")
                    and re.fullmatch(r"## \d{4}-\d{2}-\d{2} \d{2}:\d{2}", lines[i - 1].rstrip())
                    and (i + 1 == len(lines) or lines[i + 1].startswith("## "))
                ):
                    remove.add(i - 1)
        updated = "".join(line for i, line in enumerate(lines) if i not in remove)
        if raw.startswith(b"\xef\xbb\xbf"):
            updated = "\ufeff" + updated
        result.edits[path] = (raw, updated)

    if cfg.db_path.exists():
        with closing(open_ro(cfg.db_path)) as db:
            # FTS stemming, stop words and relevance limits do not apply to a
            # literal forget request. Stream the entire index, including imports.
            for cid, text in db.execute("SELECT id, text FROM chunks ORDER BY id"):
                if text and phrase in text.casefold():
                    result.matches[cid] = passage_hash(text)
                    result.example(text, phrase)
    return result


def _cache_files(cfg: StoreConfig, plan: _Plan) -> list[Path]:
    if not plan.matches:
        return []
    docs = cfg.index_dir / "qmd-docs"
    if docs.is_symlink():
        raise ValueError("Cannot clear a linked QMD export directory.")
    paths = [cfg.index_dir / name for name in ("ids.npy", "emb.npy", "ids.tmp.npy", "emb.tmp.npy")]
    if docs.is_dir():
        paths.extend(docs / f"c{cid}.{ext}" for cid in plan.matches for ext in ("md", "tmp"))
    for path in paths:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError(f"Expected a regular index cache file at {path}.")
    return [path for path in paths if path.exists()]


def _apply(cfg: StoreConfig, phrase: str, plan: _Plan) -> None:
    caches = _cache_files(cfg, plan)
    for path, (raw, _) in plan.edits.items():
        if path.is_symlink() or path.read_bytes() != raw:
            raise PreviewChanged("A note changed. Preview the removal again.")

    with closing(open_db(cfg)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        for cid, digest in plan.matches.items():
            row = db.execute("SELECT text, title FROM chunks WHERE id=?", (cid,)).fetchone()
            if not row or passage_hash(row[0]) != digest:
                raise PreviewChanged("The local index changed. Preview the removal again.")
            delete_chunk(db, cid, *row)
            db.execute("DELETE FROM qmd_dirty WHERE id=?", (cid,))

        if plan.matches:
            db.forgotten.update(plan.matches.values())
            atomic_write(forgotten_path(cfg), "\n".join(sorted(db.forgotten)) + "\n")
        if plan.history:
            purge_matching_history(cfg, phrase)
        for path in caches:
            path.unlink(missing_ok=True)
        for path, (_, updated) in plan.edits.items():
            # A forget operation must not create its own recoverable snapshot.
            atomic_write(path, updated)
            index_markdown_file(db, cfg, path)


def forget(cfg: StoreConfig, phrase: str, *, confirm: str | None = None) -> dict:
    """Return a read-only preview, or apply a freshly revalidated preview token."""
    phrase = phrase.strip().casefold()
    if not phrase or len(phrase) > 512 or len(phrase.splitlines()) != 1 or "\x00" in phrase:
        raise ValueError("Enter a literal phrase on one line, up to 512 characters.")
    if any(p.is_symlink() for p in (cfg.state_dir, cfg.index_dir, cfg.db_path)):
        raise ValueError("Forget requires local, unlinked state and index files.")
    if confirm is None:
        return _plan(cfg, phrase).preview(cfg, phrase)

    with file_lock(cfg.state_dir / "writer.lock"), file_lock(cfg.index_dir / "index.lock", blocking=False):
        plan = _plan(cfg, phrase)
        preview = plan.preview(cfg, phrase)
        if not preview["changed"] or confirm != preview["version"]:
            raise PreviewChanged("The matches changed or the confirmation expired. Preview the removal again.")
        _apply(cfg, phrase, plan)
    return {"message": f"Removed {_summary(preview['counts'])}. External sources are unchanged."}


def run_forget(cfg: StoreConfig, phrase: str, *, confirm: str | None = None) -> tuple[int, list[str]]:
    try:
        result = forget(cfg, phrase, confirm=confirm)
    except (ValueError, OSError, sqlite3.Error) as exc:
        return 1, [redact(str(exc))]
    if confirm is not None:
        return 0, [result["message"]]
    if not result["changed"]:
        return 0, ["No matching local passages, note lines or undo records."]
    lines = [
        f"Preview only. Found {_summary(result['counts'])}.",
        *(f"  {item['path']} ({_count(item['lines'], 'line')})" for item in result["files"]),
        *(f"  • {example}" for example in result["examples"]),
        result["scope"],
        f"To apply these changes, repeat this command with --confirm {result['version']}",
    ]
    return 0, lines
