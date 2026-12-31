"""Citation-checked review and atomic application of memory proposals."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from ai_memory.config import SECRET_RE, SENSITIVE_RE, StoreConfig, atomic_write, file_lock
from ai_memory.history import write_version
from ai_memory.indexer import open_ro, refresh_saved_files
from ai_memory.publish import BEGIN_PREFIX, END_MARKER
from ai_memory.recall import citation

TARGET_RE = re.compile(r"^(core\.md|topics/[a-z0-9][a-z0-9-]*\.md)$")
PROPOSAL_ITEM_RE = re.compile(
    r"^(\d+)\.\s+\*\*(ADD|CHANGE|REMOVE)\*\*\s*·\s*target:\s*(\S+)\s*·\s*(.+?)\s*—\s*why:\s*(.+?)(?:\s*—\s*kind:\s*(\S+))?(?:\s*—\s*src:\s*(.+))?$"
)
STOP_WORDS = {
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


class ReviewError(ValueError):
    """Raised when a proposed edit fails safety, uniqueness, or citation verification."""


@dataclass(frozen=True)
class ProposalItem:
    number: int
    op: str  # ADD | CHANGE | REMOVE
    target: str
    old: str
    new: str
    why: str
    kind: str
    sources: tuple[str, ...]
    evidence_lines: tuple[str, ...]


def _terms(text: str) -> list[str]:
    words = re.findall(r"[^\W_]{2,}", text.casefold())
    return list(dict.fromkeys(w for w in words if w not in STOP_WORDS))


def _unquote(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return s[1:-1]
    return s


def parse_proposal_file(text: str) -> tuple[str, list[ProposalItem]]:
    """Parse a proposals/<date>.md file into (status_line, items)."""
    lines = text.splitlines()
    status = lines[0].strip() if lines else ""
    items: list[ProposalItem] = []
    i = 0
    while i < len(lines):
        m = PROPOSAL_ITEM_RE.match(lines[i].strip())
        if not m:
            i += 1
            continue
        num = int(m.group(1))
        op = m.group(2)
        target = m.group(3).strip()
        what = m.group(4).strip()
        why = m.group(5).strip()
        kind = (m.group(6) or "").strip()
        src_raw = (m.group(7) or "").strip()
        sources = tuple(s.strip() for s in src_raw.split(",") if s.strip())

        if op == "ADD":
            old, new = "", _unquote(what)
        elif op == "REMOVE":
            old, new = _unquote(what), ""
        else:
            if " → " in what:
                left, right = what.split(" → ", 1)
            elif " -> " in what:
                left, right = what.split(" -> ", 1)
            else:
                left, right = what, ""
            old, new = _unquote(left), _unquote(right)

        ev: list[str] = []
        i += 1
        while i < len(lines) and lines[i].lstrip().startswith(">"):
            ev.append(lines[i].lstrip()[1:].strip())
            i += 1

        items.append(
            ProposalItem(
                number=num,
                op=op,
                target=target,
                old=old,
                new=new,
                why=why,
                kind=kind,
                sources=sources,
                evidence_lines=tuple(ev),
            )
        )
    return status, items


def check_plain_line(text: str) -> None:
    stripped = text.strip()
    if not stripped or stripped.splitlines() != [stripped]:
        raise ReviewError("expected one plain single-line entry")
    if BEGIN_PREFIX in stripped or END_MARKER in stripped or "<!--" in stripped:
        raise ReviewError("HTML/memory markers are not allowed inside a memory line")
    if (
        SECRET_RE.search(stripped)
        or SENSITIVE_RE.search(stripped)
        or re.search(r"(?i)\b(?:api[_ -]?key|secret|token)\s*[:=]|BEGIN [^\n]*PRIVATE KEY", stripped)
    ):
        raise ReviewError("possible credential or sensitive data detected")


def _lookup_evidence(db: sqlite3.Connection | None, cite: str) -> str | None:
    if db is None:
        return None
    m = re.fullmatch(r"#?(\d+)(?:@([0-9a-f]{16}))?", cite.strip())
    if not m:
        row = db.execute("SELECT text FROM chunks WHERE ref = ?", (cite.strip(),)).fetchone()
        return row[0] if row else None
    if len(m.group(1)) > 19 or int(m.group(1)) > 2**63 - 1:
        return None
    cid = int(m.group(1))
    row = db.execute("SELECT source, origin, ts, title, text FROM chunks WHERE id = ?", (cid,)).fetchone()
    if not row:
        return None
    if m.group(2) and citation(cid, row) != f"#{cite.lstrip('#')}":
        return None
    return str(row[4])


def validate_and_apply_edit(
    current: str,
    *,
    op: str,
    old: str = "",
    new: str = "",
    evidence_texts: list[str] | None = None,
    require_evidence: bool = True,
    approved: bool = False,
) -> str:
    """Validate an ADD / CHANGE / REMOVE against `current` and return the updated content."""
    if op not in ("ADD", "CHANGE", "REMOVE"):
        raise ReviewError(f"unsupported op: {op}")

    lines = current.splitlines(keepends=True)
    eol = "\r\n" if "\r\n" in current else "\n"

    match_idx: int | None = None
    if op in ("CHANGE", "REMOVE"):
        if not old.strip():
            raise ReviewError("old line is required for CHANGE/REMOVE")
        matches = [i for i, line in enumerate(lines) if line.rstrip("\r\n") == old]
        if len(matches) != 1:
            raise ReviewError(f"expected exactly one matching line in target (found {len(matches)})")
        match_idx = matches[0]

    if op in ("ADD", "CHANGE"):
        check_plain_line(new)
        new_clean = new.strip()
        for i, line in enumerate(lines):
            if i == match_idx:
                continue
            sim = SequenceMatcher(None, new_clean.casefold(), line.strip().casefold()).ratio()
            if sim > 0.85:
                raise ReviewError("duplicates an existing line in target")

    if require_evidence:
        ev = [e for e in (evidence_texts or []) if e and e.strip()]
        if not ev:
            raise ReviewError("missing valid evidence citation")
        subject = new.strip() if op in ("ADD", "CHANGE") else old.strip()
        content = {w for w in _terms(subject) if len(w) >= 4}
        if content:
            if not all(len(content.intersection(_terms(e))) >= min(2, len(content)) for e in ev):
                raise ReviewError("cited evidence does not share enough content words with edit")
        if op in ("ADD", "CHANGE"):
            nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", new))
            if nums and not any(nums.issubset(re.findall(r"\b\d+(?:\.\d+)?\b", e)) for e in ev):
                raise ReviewError("cited evidence does not support the numbers in the proposed line")

    if approved is not True:
        return current

    if op == "CHANGE":
        assert match_idx is not None
        suffix = lines[match_idx][len(old) :]
        lines[match_idx] = new.strip() + suffix
        return "".join(lines)

    if op == "REMOVE":
        assert match_idx is not None
        del lines[match_idx]
        return "".join(lines)

    # ADD
    if not lines:
        return new.strip() + "\n"
    if not lines[-1].endswith(("\n", "\r\n")):
        lines[-1] += eol
    lines.append(new.strip() + eol)
    return "".join(lines)


def newest_pending_proposal(cfg: StoreConfig) -> Path | None:
    if not cfg.proposals_dir.is_dir():
        return None
    for path in sorted(cfg.proposals_dir.glob("*.md"), reverse=True):
        if path.is_symlink() or not path.is_file():
            continue
        if path.read_text(encoding="utf-8").startswith("status: pending"):
            return path
    return None


def apply_direct_edit(
    cfg: StoreConfig,
    *,
    target: str,
    op: str,
    old: str = "",
    new: str = "",
    cites: list[str] | None = None,
    approved: bool = False,
) -> tuple[int, str]:
    target = target.strip()
    if not TARGET_RE.match(target):
        return 1, f"invalid target {target!r} (must be core.md or topics/<name>.md)"
    target_path = cfg.root / target
    if target_path.is_symlink() or not target_path.resolve().is_relative_to(cfg.root):
        return 1, f"unexpected target path: {target}"
    current = target_path.read_bytes().decode("utf-8") if target_path.exists() else ""

    evidence_texts: list[str] = []
    if cites:
        if not cfg.db_path.exists():
            return 1, "no index found to verify citations — run `ai-memory index` first"
        with closing(open_ro(cfg.db_path)) as db:
            for ref in cites:
                text = _lookup_evidence(db, ref)
                if not text:
                    return 1, f"missing or invalid citation: {ref}"
                evidence_texts.append(text)

    try:
        updated = validate_and_apply_edit(
            current,
            op=op,
            old=old,
            new=new,
            evidence_texts=evidence_texts,
            require_evidence=True,
            approved=approved,
        )
    except ReviewError as exc:
        return 1, f"review blocked: {exc}"

    if approved is not True:
        return 0, f"validation passed (dry run, pass --approve true to write {target})"

    with file_lock(cfg.state_dir / "writer.lock"):
        latest = target_path.read_bytes().decode("utf-8") if target_path.exists() else ""
        if current != latest:
            return 1, f"{target} changed during review. Check the latest version and retry."
        write_version(cfg, target_path, updated, action="review", expected=current)
    refresh_saved_files(cfg, [target_path])
    return 0, f"applied {op} to {target}"


def apply_proposal_items(
    cfg: StoreConfig,
    proposal_path: Path,
    *,
    approve_nums: set[int] | None = None,
    approve_all: bool = False,
    mark_done: bool = False,
) -> tuple[int, list[str]]:
    text = proposal_path.read_text(encoding="utf-8")
    status, items = parse_proposal_file(text)
    lines: list[str] = [f"{proposal_path.name} ({status}) · {len(items)} item(s)"]

    if not items and not (approve_nums or approve_all or mark_done):
        return 0, lines

    if not approve_all and not approve_nums and not mark_done:
        for it in items:
            what = it.new if it.op == "ADD" else (f"{it.old} -> {it.new}" if it.op == "CHANGE" else it.old)
            lines.append(f"  {it.number}. [{it.op}] {it.target}: {what}")
            if it.why:
                lines.append(f"     why: {it.why}")
            for ev in it.evidence_lines[:2]:
                lines.append(f"     > {ev}")
        lines.append("Run with --approve 1,2 (or --all) to apply selected items, plus --mark-done to close the file.")
        return 0, lines

    if status != "status: pending" or proposal_path.is_symlink():
        return 1, lines + ["  BLOCKED expected a pending proposal file"]
    numbers = {it.number for it in items}
    if not items or len(numbers) != len(items):
        return 1, lines + ["  BLOCKED missing or duplicate proposal numbers"]
    missing = (approve_nums or set()) - numbers
    if missing:
        return 1, lines + [f"  BLOCKED unknown proposal numbers: {sorted(missing)}"]
    selected = [it for it in items if approve_all or (approve_nums and it.number in approve_nums)]
    updates: dict[Path, str] = {}
    originals: dict[Path, str] = {}
    errors: list[str] = []

    with file_lock(cfg.state_dir / "writer.lock"):
        if proposal_path.read_text(encoding="utf-8") != text:
            return 1, lines + ["  BLOCKED proposals changed during review. Review the latest version."]
        for it in selected:
            target_path = cfg.root / it.target
            if (
                not TARGET_RE.fullmatch(it.target)
                or target_path.is_symlink()
                or not target_path.resolve().is_relative_to(cfg.root)
            ):
                errors.append(f"#{it.number}: invalid target {it.target}")
                continue
            current = updates.get(target_path)
            if current is None:
                current = target_path.read_bytes().decode("utf-8") if target_path.exists() else ""
                originals[target_path] = current
            try:
                updates[target_path] = validate_and_apply_edit(
                    current,
                    op=it.op,
                    old=it.old,
                    new=it.new,
                    evidence_texts=list(it.evidence_lines),
                    approved=True,
                )
            except ReviewError as exc:
                errors.append(f"#{it.number} ({it.target}): {exc}")
                continue
        if errors:
            return 1, lines + [f"  BLOCKED {err}" for err in errors]
        for path, updated in updates.items():
            write_version(cfg, path, updated, action="review", expected=originals[path])
        for it in selected:
            lines.append(f"  applied #{it.number} ({it.op} {it.target})")

        if mark_done:
            raw_lines = text.splitlines(keepends=True)
            applied = [it.number for it in selected]
            note = f"applied: {','.join('#' + str(n) for n in applied)}" if applied else "no items applied"
            if raw_lines and raw_lines[0].startswith("status:"):
                raw_lines[0] = f"status: done ({note})\n"
            else:
                raw_lines.insert(0, f"status: done ({note})\n")
            atomic_write(proposal_path, "".join(raw_lines))
            lines.append(f"  marked {proposal_path.name} done")

    if updates:
        refresh_saved_files(cfg, updates)
    return 0, lines
