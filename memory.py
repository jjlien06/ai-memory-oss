"""Offline slice of a cross-assistant memory system. All state stays in memory."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher

START = "<!-- AI-MEMORY:BEGIN -->"
END = "<!-- AI-MEMORY:END -->"
STOP = {
    "the",
    "and",
    "you",
    "for",
    "from",
    "this",
    "when",
    "what",
    "where",
    "with",
    "have",
    "should",
    "which",
    "that",
}


@dataclass(frozen=True)
class Message:
    ref: str
    source: str
    text: str


@dataclass(frozen=True)
class Proposal:
    before: str
    after: str
    citations: tuple[str, ...]


class ReviewError(ValueError):
    """The proposed edit needs a new review."""


def terms(text: str) -> list[str]:
    # Never let pasted punctuation or a raw MATCH expression change query syntax.
    words = re.findall(r"[^\W_]{2,}", text.casefold())
    return list(dict.fromkeys(w for w in words if w not in STOP))


def open_index() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE chunks(id INTEGER PRIMARY KEY, ref TEXT UNIQUE, source TEXT, text TEXT);
        CREATE VIRTUAL TABLE fts USING fts5(
            text, content='chunks', content_rowid='id', tokenize='porter unicode61'
        );
        CREATE TRIGGER index_message AFTER INSERT ON chunks BEGIN
            INSERT INTO fts(rowid, text) VALUES (new.id, new.text);
        END;
    """)
    return db


def ingest(db: sqlite3.Connection, messages: Iterable[Message]) -> int:
    """A replay is harmless. Reusing a citation for different text aborts the batch."""
    added = 0
    with db:
        for msg in messages:
            existing = get_message(db, msg.ref)
            if existing:
                if existing != msg:
                    raise ValueError(f"conflicting content for {msg.ref}")
                continue
            db.execute(
                "INSERT INTO chunks(ref,source,text) VALUES (?,?,?)",
                (msg.ref, msg.source, msg.text),
            )
            added += 1
    return added


def get_message(db: sqlite3.Connection, ref: str) -> Message | None:
    row = db.execute(
        "SELECT ref, source, text FROM chunks WHERE ref=?", (ref,)
    ).fetchone()
    return Message(*row) if row else None


def recall(db: sqlite3.Connection, query: str, limit: int = 5) -> list[Message]:
    """Return BM25 hits with stable citations and collapse repeated snippets across tools."""
    words = terms(query)[:32]
    if not words or limit <= 0:
        return []
    match = " OR ".join(f'"{word}"' for word in words)
    rows = db.execute(
        """
        SELECT ref, source, chunks.text FROM fts JOIN chunks ON chunks.id = fts.rowid
        WHERE fts MATCH ? ORDER BY bm25(fts), ref
    """,
        (match,),
    )
    seen = set()
    hits = []
    for ref, source, text in rows:
        key = " ".join(text.casefold().split())
        if key not in seen:
            seen.add(key)
            hits.append(Message(ref, source, text))
            if len(hits) == limit:
                break
    return hits


def review(
    db: sqlite3.Connection, current: str, edit: Proposal, *, approved: bool = False
) -> str:
    """Validate one replacement against the current snapshot and its evidence."""
    lines = current.splitlines(keepends=True)
    indices = [i for i, line in enumerate(lines) if line.rstrip("\r\n") == edit.before]
    if len(indices) != 1 or not edit.before.strip():
        raise ReviewError("expected exactly one matching line in current memory")
    new = edit.after.strip()
    if not new or new.splitlines() != [new] or "<!--" in new:
        raise ReviewError("expected one plain line")
    if re.search(r"(?i)\b(password|api[_ -]?key|secret|token)\s*[:=]", new):
        raise ReviewError("possible credential")
    if not edit.citations:
        raise ReviewError("missing citation")
    content = {word for word in terms(new) if len(word) >= 4}
    # A related message can still cite the wrong duration, version or amount.
    numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", new))
    supported = False
    for ref in edit.citations:
        msg = get_message(db, ref)
        if not msg or len(content.intersection(terms(msg.text))) < 2:
            raise ReviewError(f"missing or weak citation {ref}")
        supported |= numbers.issubset(re.findall(r"\b\d+(?:\.\d+)?\b", msg.text))
    if not supported:
        raise ReviewError("the cited messages do not support these numbers")
    for i, line in enumerate(lines):
        # One small numerical change can be the entire point of a replacement.
        if i == indices[0]:
            continue
        similarity = SequenceMatcher(None, new.casefold(), line.strip().casefold())
        if similarity.ratio() > 0.85:
            raise ReviewError("duplicates an existing line")
    if approved is not True:
        return current
    index = indices[0]
    lines[index] = new + lines[index][len(edit.before) :]
    return "".join(lines)


def render(existing: str, memory: str) -> str:
    """Return a preview. Preserve all text outside a single managed block byte for byte."""
    if START in memory or END in memory:
        raise ValueError("nested markers")
    block = f"{START}\n{memory.rstrip()}\n{END}"
    if START not in existing and END not in existing:
        return block + "\n\n" + existing
    if existing.count(START) != 1 or existing.count(END) != 1:
        raise ValueError("malformed memory block")
    left, _, tail = existing.partition(START)
    _, marker, right = tail.partition(END)
    if not marker:
        raise ValueError("reversed memory markers")
    return left + block + right
