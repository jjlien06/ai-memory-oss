"""Local-LLM memory distillation: extract atomic facts, propose durable edits, audit, and induce patterns.

Never mutates core.md or topics/*.md directly — only writes numbered proposals into proposals/<date>.md
for explicit human approval via `ai-memory review`.
"""

from __future__ import annotations

import datetime
import difflib
import os
import re
import sqlite3
import subprocess
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from ai_memory.config import (
    PRIVATE_LIFE_RE,
    SECRET_RE,
    SENSITIVE_RE,
    StoreConfig,
    atomic_write,
    file_lock,
    redact,
)
from ai_memory.indexer import open_ro
from ai_memory.llm import complete, llm_available

KINDS = ["IDENTITY", "ATTRIBUTE", "RELATIONSHIP", "INSTRUCTION", "EVENT"]
DURABLE = KINDS[:4]
TARGET_RE = re.compile(r"^(core\.md|topics/[a-z0-9][a-z0-9-]*\.md)$")
INBOX_FILE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-(?:facts-)?[a-z0-9][a-z0-9-]*\.md$")
FACT_RE = re.compile(r"^- \[(\w+)\] (.+?) — ev: (\d{4}-\d{2}-\d{2}) (\S+) (#\d+(?:,#\d+)*)")
AUTOMATED_START = ("[genui-action]", "Call mcp__", "<system-reminder>", "<task-notification>", "[dsh-ui reply]")

BASE_STOP = set(
    "this that with from have will what when they them their there about into only also more than been were your "
    "just like does done each other some such then very over under after before onto every main uses used using user".split()
)


def _today() -> str:
    return datetime.date.today().isoformat()


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _similar(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    return bool(na) and bool(nb) and (na == nb or difflib.SequenceMatcher(None, na, nb).ratio() > 0.85)


def _words(s: str, extra_stop: set[str] | None = None) -> set[str]:
    stop = BASE_STOP | (extra_stop or set())
    return {
        t
        for w in re.findall(r"[a-z0-9][a-z0-9.+#-]{3,}", s.lower())
        for t in (w.rstrip(".-"),)
        if len(t) >= 4 and t not in stop
    }


def _user_stop(cfg: StoreConfig) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", cfg.user_name.lower()) if len(w) >= 3}


def _relevant(line: str, evidence_texts: list[str], extra_stop: set[str], need: int = 2) -> bool:
    w = _words(line, extra_stop)
    if not w:
        return False
    req = min(need, len(w))
    return any(len(w & _words(e, extra_stop)) >= req for e in evidence_texts)


def _memory_files(cfg: StoreConfig) -> dict[str, str]:
    files = {"core.md": _read(cfg.core_path)}
    if cfg.topics_dir.is_dir():
        for p in sorted(cfg.topics_dir.glob("*.md")):
            files["topics/" + p.name] = _read(p)
    return files


def _numbered(text: str, prefix: str = "") -> str:
    return "\n".join(f"{prefix}{i}: {line}" for i, line in enumerate(text.splitlines(), 1))


def _esc(text: str) -> str:
    return re.sub(r"<(?=/?message\b)", "&lt;", text, flags=re.I)


def _durability_rules(user_name: str) -> str:
    return f"""DURABILITY TEST (decides what may enter long-term memory):
- IDENTITY: who/what {user_name} is (name, roles, aliases, accounts).
- ATTRIBUTE: a stable property that will still be true in months: ongoing roles, projects, machines/environments,
  tools, standing preferences stated explicitly.
- RELATIONSHIP: a durable link to another person, org, or system.
- INSTRUCTION: a standing rule for AI assistants explicitly stated by {user_name} (do/don't). Never infer an
  instruction from one-time task requests.
- EVENT: anything one-off, transient, or task-specific (a bug fixed, a command run, a meeting today). EVENTs never
  become memory lines on their own.
- One fact per line, no semicolon dumps, resolve pronouns by referring to "{user_name}".
- Never anything secret or sensitive: passwords, keys, tokens, account numbers, SSN/passport, health, or private
  personal life (dating/romance, therapy/medication)."""


EXTRACT_PROMPT = """Analyze the messages below and extract **explicit atomic facts** about the human user ({user_name}).

RULES:
- Each message is wrapped as <message idx="N" peer="..." target="true|false" time="...">. target="true" marks messages
  the human user wrote; target="false" marks the AI assistant's preceding turn.
- Extract facts ONLY from target="true" messages. Use target="false" messages only to interpret them; never derive a
  fact from what the assistant said or reported.
- When the user explicitly accepts a proposal ("yes", "do option 2"), the details of that proposal count as stated.
  A bare acknowledgement ("ok", "thanks") does not.
- Machine-generated text, pasted logs, or pasted third-party emails yield few or no facts. Return [] when none apply.
- Each fact states one independent fact in plain English; resolve pronouns and relative dates using `time`.
- `sources`: idx values supporting the fact. `kind`: classify with the durability test below.

{rules}

<messages>
{messages}
</messages>"""

FACT_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "fact": {"type": "string"},
                    "kind": {"type": "string", "enum": KINDS},
                    "sources": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["fact", "kind", "sources"],
            },
        }
    },
    "required": ["facts"],
}

ITEM_SCHEMA_PROPS = {
    "op": {"type": "string", "enum": ["ADD", "CHANGE", "REMOVE"]},
    "target": {"type": "string"},
    "old": {"type": "string"},
    "new": {"type": "string"},
    "kind": {"type": "string", "enum": DURABLE + ["PATTERN", "CLEANUP"]},
    "why": {"type": "string"},
    "sources": {"type": "array", "items": {"type": "string"}},
}


def _items_schema(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    props = dict(ITEM_SCHEMA_PROPS)
    props.update(extra or {})
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {"type": "object", "properties": props, "required": list(props.keys())},
            }
        },
        "required": ["items"],
    }


def _expect_list(res: Any, key: str) -> list[Any]:
    if not isinstance(res, dict) or not isinstance(res.get(key), list):
        raise ValueError(f"missing {key} array in model response")
    return res[key]


@contextmanager
def _writer_lock(cfg: StoreConfig, dry_run: bool):
    if dry_run:
        yield
        return
    with file_lock(cfg.state_dir / "writer.lock"):
        yield


def _extraction_inputs(db: sqlite3.Connection, cursor: int, from_date: str) -> tuple[list[dict[str, Any]], int]:
    db.execute("BEGIN")
    last_id = db.execute("SELECT max(id) FROM chunks").fetchone()[0] or cursor
    repeated = {
        r[0]
        for r in db.execute(
            "SELECT substr(text, 1, 100) p FROM chunks WHERE author = 'human' AND length(text) >= 100 "
            "GROUP BY p HAVING count(*) >= 3"
        )
    }
    rows = db.execute(
        """SELECT id, source, session, turn, imported, ts, text, ref FROM chunks
           WHERE id > ? AND id <= ? AND author = 'human' AND source IN ('claude', 'codex', 'hermes', 'dsh')
             AND coalesce(ts, '') >= ? ORDER BY id""",
        (cursor, last_id, from_date),
    ).fetchall()

    msgs: list[dict[str, Any]] = []
    skipped: set[str] = set()
    for cid, src, session, turn, imported, ts, text, ref in rows:
        base = re.sub(r"~\d+$", "", ref)
        if base in skipped:
            continue
        if msgs and msgs[-1]["ref"] == base and len(msgs[-1]["text"]) + len(text) < 5400:
            msgs[-1]["text"] += "\n" + redact(text)
            msgs[-1]["ids"].append(cid)
            continue
        t = (text or "").strip()
        if not t or t[:100] in repeated or t.startswith(AUTOMATED_START):
            skipped.add(base)
            continue
        prev = None
        if session and turn is not None:
            prev = db.execute(
                """SELECT author, text, ts FROM chunks
                   WHERE source = ? AND session = ? AND imported = ? AND turn < ?
                   ORDER BY turn DESC, id DESC LIMIT 1""",
                (src, session, imported, turn),
            ).fetchone()
        ctx = prev if prev and prev[0] == "assistant" else None
        msgs.append(
            {
                "ids": [cid],
                "ref": base,
                "src": src,
                "ts": (ts or "")[:16].replace("T", " "),
                "text": redact(t),
                "ctx": redact(ctx[1])[-500:] if ctx else "",
                "ctx_time": (ctx[2] or "")[:16] if ctx else "",
            }
        )
    return msgs, max(cursor, last_id)


def distill_extract(
    cfg: StoreConfig,
    *,
    max_batches: int = 80,
    from_date: str = "",
    dry_run: bool = False,
) -> tuple[int, list[str]]:
    logs: list[str] = []
    if not cfg.db_path.exists():
        return -1, ["no index found — run `ai-memory index` first"]
    if not llm_available(cfg):
        return -1, [f"extract: local LLM not reachable at {cfg.llm_url}; retaining cursor"]

    cur_file = cfg.state_dir / "extract_cursor"
    try:
        cursor = int(_read(cur_file).strip())
    except ValueError:
        cursor = 0

    with closing(open_ro(cfg.db_path)) as db:
        msgs, last_id = _extraction_inputs(db, cursor, from_date)
    logs.append(f"extract: {len(msgs)} human message(s) after #{cursor}")

    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    size = 0
    for m in msgs:
        n = len(m["text"]) + len(m["ctx"]) + 120
        if cur and size + n > 7000:
            batches.append(cur)
            cur, size = [], 0
        cur.append(m)
        size += n
    if cur:
        batches.append(cur)

    origin = cfg.host_name

    def _save(lines: list[str], upto: int, backend: str) -> None:
        nonlocal cursor
        if dry_run:
            if lines:
                logs.extend(lines)
            return
        with _writer_lock(cfg, dry_run):
            if lines:
                cfg.inbox_dir.mkdir(parents=True, exist_ok=True)
                path = cfg.inbox_dir / f"{_today()}-facts-{origin}-{cursor + 1}-{upto}.md"
                if not path.exists():
                    header = (
                        f"# Facts from {cfg.user_name}'s chat messages, {origin} — extracted by {backend} (unreviewed)\n"
                        "# ev: date, tool, chunk ids (ai-memory recall --show <id>)\n\n"
                    )
                    atomic_write(path, header + "\n".join(lines) + "\n")
            atomic_write(cur_file, str(upto))
            cursor = upto

    seen: set[str] = set()
    used = 0
    total = 0
    durable = 0
    if not batches:
        _save([], last_id, "none")

    rules = _durability_rules(cfg.user_name)
    for bi, batch in enumerate(batches[:max_batches], 1):
        parts: list[str] = []
        idxmap: dict[int, dict[str, Any]] = {}
        idx = 0
        for m in batch:
            if m["ctx"]:
                idx += 1
                parts.append(
                    f'<message idx="{idx}" peer="assistant" target="false" time="{m["ctx_time"]}">…{_esc(m["ctx"])}</message>'
                )
            idx += 1
            idxmap[idx] = m
            parts.append(
                f'<message idx="{idx}" peer="user" target="true" time="{m["ts"]}">{_esc(m["text"])}</message>'
            )
        prompt = EXTRACT_PROMPT.format(user_name=cfg.user_name, rules=rules, messages="\n".join(parts))
        try:
            res, backend = complete(cfg, prompt, schema=FACT_SCHEMA, max_tokens=2500, timeout=600.0)
            facts = _expect_list(res, "facts")
        except Exception as exc:
            logs.append(f"extract: batch {bi} failed ({exc}); stopping to resume next run")
            return -1, logs
        used += 1
        out: list[str] = []
        for f in facts:
            cited = [idxmap[x] for x in dict.fromkeys(f.get("sources", [])) if x in idxmap]
            fact = re.sub(r"\s+", " ", str(f.get("fact", ""))).strip()
            if (
                not cited
                or not fact
                or SENSITIVE_RE.search(fact)
                or SECRET_RE.search(fact)
                or PRIVATE_LIFE_RE.search(fact)
                or _norm(fact) in seen
            ):
                continue
            seen.add(_norm(fact))
            kind = f.get("kind", "EVENT")
            id_list = ",".join(f"#{cid}" for c in cited for cid in c["ids"])
            out.append(f"- [{kind}] {fact} — ev: {cited[0]['ts'][:10]} {cited[0]['src']} {id_list}")
        total += len(out)
        durable += sum(1 for line in out if line[3:].split("]", 1)[0] in DURABLE)
        _save(out, last_id if bi == len(batches) else batch[-1]["ids"][-1], backend)

    logs.append(f"extract: {used} batch(es) -> {total} fact(s) ({durable} durable)")
    return total, logs


def _proposals_path(cfg: StoreConfig, *, fresh: bool = False) -> Path:
    d = _today()
    i = 1
    while True:
        suffix = "" if i == 1 else "-" + (chr(96 + i) if i <= 26 else str(i))
        p = cfg.proposals_dir / f"{d}{suffix}.md"
        if not p.exists() or (not fresh and _read(p).startswith("status: pending\n")):
            return p
        i += 1


def _write_items(
    cfg: StoreConfig,
    title: str,
    items: list[tuple[str, list[str]]],
    backend: str,
    *,
    fresh: bool = False,
    dry_run: bool = False,
) -> tuple[int, str]:
    if not items:
        return 0, f"{title}: no items"
    path = _proposals_path(cfg, fresh=fresh)
    old = _read(path)
    start = max([int(n) for n in re.findall(r"(?m)^(\d+)\. ", old)] or [0]) + 1
    body = ["", f"## {title} ({backend})", ""]
    for i, (head, ev) in enumerate(items, start):
        body.append(f"{i}. {head}")
        body += ["   > " + e for e in ev]
    prefix = f"status: pending\n# Memory proposals {_today()}\n" if not old else ""
    text = prefix + "\n".join(body) + "\n"
    if dry_run:
        return len(items), text
    atomic_write(path, old + text)
    return len(items), f"{title}: {len(items)} item(s) -> {path.relative_to(cfg.root)}"


def _q(s: str) -> str:
    return '"' + s.replace('"', "'") + '"'


def _check_item(
    it: dict[str, Any],
    files: dict[str, str],
    lines_ok: set[str],
    *,
    need_sources: int = 1,
) -> tuple[bool, str]:
    target = str(it.get("target", "")).strip().lstrip("~/").replace("AI-Memory/", "")
    it["target"] = target
    if not TARGET_RE.match(target):
        return False, "bad target " + target
    if it.get("op") not in ("ADD", "CHANGE", "REMOVE"):
        return False, "bad op"
    for key in ("new", "old", "why"):
        val = str(it.get(key, ""))
        if len(val.splitlines()) > 1 or SECRET_RE.search(val) or SENSITIVE_RE.search(val) or PRIVATE_LIFE_RE.search(val):
            return False, "sensitive or multiline content"
    if it["op"] in ("CHANGE", "REMOVE"):
        body = files.get(target, "")
        old = str(it.get("old", "")).strip()
        if not old or old not in [line.strip() for line in body.splitlines()]:
            return False, "old line not found verbatim in " + target
    if it["op"] in ("ADD", "CHANGE"):
        new = str(it.get("new", "")).strip()
        if not new:
            return False, "empty replacement"
        if it["op"] == "ADD" and any(
            _similar(new, line) for fname in (target, "core.md") for line in files.get(fname, "").splitlines()
        ):
            return False, "already in memory"
    srcs = list(dict.fromkeys(s for s in it.get("sources", []) if s in lines_ok))
    if len(srcs) < need_sources:
        return False, "missing/invalid citations"
    it["sources"] = srcs
    return True, ""


def _supported_change(it: dict[str, Any], evidence: list[str], extra_stop: set[str]) -> bool:
    old, new = str(it["old"]), str(it["new"])

    def _tokens(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+(?:[./-]\d+)*", s.lower()))

    stop = {"the", "a", "an", "for", "to", "in", "on", "is", "at", "of", "and", "or", "with", "now", "currently"}
    introduced = _tokens(new) - _tokens(old) - stop
    if not introduced:
        return any(_norm(new) == _norm(e) for e in evidence)
    negative = re.compile(r"(?i)\b(no|never|not|avoid|without)\b|n['’]t\b")
    transition = re.compile(r"(?i)\b(no longer|instead of|replaced|switched|moved|stopped)\b")
    old_neg, new_neg = bool(negative.search(old)), bool(negative.search(new))

    def _polarity_ok(e: str) -> bool:
        e_neg = bool(negative.search(e))
        if old_neg != new_neg:
            return e_neg == new_neg
        if new_neg or not e_neg:
            return True
        return bool(transition.search(e)) and not any(
            re.search(r"(?i)(?:\b(?:no|never|not|avoid|without)\b|n['’]t\b)\W+(?:\w+\W+){0,3}" + re.escape(tok) + r"\b", e)
            for tok in introduced
        )

    return any(_relevant(old, [e], extra_stop) and introduced <= _tokens(e) and _polarity_ok(e) for e in evidence)


def _render_item(it: dict[str, Any], evidence: dict[str, str]) -> tuple[str, list[str]]:
    op = it["op"]
    if op == "ADD":
        what = _q(str(it["new"]).strip())
    elif op == "CHANGE":
        what = f"{_q(str(it['old']).strip())} → {_q(str(it['new']).strip())}"
    else:
        what = _q(str(it["old"]).strip())
    head = (
        f"**{op}** · target: {it['target']} · {what} — why: {str(it.get('why', '')).strip()} "
        f"— kind: {it.get('kind', '')} — src: {', '.join(it['sources'])}"
    )
    ev = [f"{s}: {redact(evidence[s])[:220]}" for s in it["sources"] if s in evidence]
    return head, ev


PROPOSE_PROMPT = """You maintain {user_name}'s shared AI memory: core.md (tiny always-loaded rules) and topics/*.md (detail read on demand).
Below are the current files, then numbered NEW lines collected from chat extraction and tool memories. Propose memory changes.

{rules}

RULES:
- Only DURABLE kinds (IDENTITY, ATTRIBUTE, RELATIONSHIP, INSTRUCTION). Skip EVENTs, task logs, guesses, and transient status.
- INSTRUCTION goes in core.md only if every assistant needs it on every turn; other durable facts go in topics/<name>.md.
- Skip anything already stated. For updates/contradictions, use CHANGE with `old` copied EXACTLY (one physical line).
- `sources`: list of L-numbers (e.g. "L12") supporting the item. At most {max_items} items. Return [] if nothing qualifies.

=== CURRENT FILES ===
{files}

=== NEW LINES ===
{new_lines}"""


def _inbox_snapshot(cfg: StoreConfig) -> dict[Path, str]:
    snapshot: dict[Path, str] = {}
    if not cfg.inbox_dir.is_dir():
        return snapshot
    for path in sorted(cfg.inbox_dir.iterdir()):
        if not INBOX_FILE_RE.fullmatch(path.name) or path.is_symlink() or not path.is_file():
            continue
        text = _read(path)
        expected = "# Facts from " if "-facts-" in path.name else "# Harvest "
        if text.startswith(expected):
            snapshot[path] = text
    return snapshot


def _inbox_lines(snapshot: dict[Path, str]) -> dict[str, str]:
    ev: dict[str, str] = {}
    for text in snapshot.values():
        skip = False
        for line in text.splitlines():
            if line.startswith("#"):
                skip = "tdai" in line
                continue
            if skip or not line.strip():
                continue
            if " — ev: " in line:
                m = FACT_RE.match(line)
                if not m:
                    continue
                line = m.group(0)
            ev[f"L{len(ev) + 1}"] = redact(line.strip())
    return ev


def _files_blob(files: dict[str, str], limit: int = 40000) -> str:
    joined = "\n\n".join(f"--- {name} ---\n{body.strip()}" for name, body in files.items())
    return joined[:limit]


def distill_propose(cfg: StoreConfig, *, max_items: int = 12, dry_run: bool = False) -> tuple[int, list[str]]:
    if max_items < 1:
        raise ValueError("--max-items must be positive")
    logs: list[str] = []
    with _writer_lock(cfg, dry_run):
        snapshot = _inbox_snapshot(cfg)
        files = _memory_files(cfg)
    if not snapshot:
        return 0, ["propose: inbox empty"]
    if not llm_available(cfg):
        return -1, [f"propose: local LLM not reachable at {cfg.llm_url}; leaving inbox"]

    ev = _inbox_lines(snapshot)
    logs.append(f"propose: {len(snapshot)} inbox file(s), {len(ev)} line(s)")
    extra_stop = _user_stop(cfg)
    rules = _durability_rules(cfg.user_name)

    chunks: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for k in ev:
        if cur and size + len(ev[k]) > 22000:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(k)
        size += len(ev[k]) + 8
    if cur:
        chunks.append(cur)

    items: list[dict[str, Any]] = []
    backend = "none"
    for ch in chunks:
        new_lines = "\n".join(f"{k}: {ev[k][:600]}" for k in ch)
        prompt = PROPOSE_PROMPT.format(
            user_name=cfg.user_name,
            rules=rules,
            max_items=max_items,
            files=_files_blob(files),
            new_lines=new_lines,
        )
        try:
            res, backend = complete(cfg, prompt, schema=_items_schema(), max_tokens=3500, timeout=600.0)
            candidates = _expect_list(res, "items")
        except Exception as exc:
            logs.append(f"propose: model failed ({exc}), leaving inbox for retry")
            return -1, logs
        for it in candidates:
            if it.get("kind") not in DURABLE:
                continue
            ok, why = _check_item(it, files, set(ch))
            if not ok:
                logs.append(f"  drop {it.get('op')}: {why}")
                continue
            evidence = [ev[k][:600] for k in it["sources"]]
            if it["op"] == "CHANGE" and not _supported_change(it, evidence, extra_stop):
                logs.append("  drop unsupported replacement")
                continue
            if not _relevant(str(it.get("new", "") or it.get("old", "")), evidence, extra_stop):
                logs.append("  drop item (citations do not match content)")
                continue
            if any(_similar(str(it.get("new", "")) + str(it.get("old", "")), str(x.get("new", "")) + str(x.get("old", ""))) for x in items):
                continue
            items.append(it)

    with _writer_lock(cfg, dry_run):
        if any(p.is_symlink() or _read(p) != text for p, text in snapshot.items()) or files != _memory_files(cfg):
            logs.append("propose: inputs changed during inference, leaving inbox for retry")
            return -1, logs
        for start in range(0, len(items), max_items):
            batch = [_render_item(it, ev) for it in items[start : start + max_items]]
            _, msg = _write_items(cfg, "From new memories", batch, backend, fresh=True, dry_run=dry_run)
            logs.append(msg)
        if not dry_run:
            archive = cfg.inbox_dir / "processed"
            archive.mkdir(parents=True, exist_ok=True)
            for path in snapshot:
                dst = archive / path.name
                i = 1
                while dst.exists() or dst.is_symlink():
                    dst = archive / f"{path.stem}-{i}.md"
                    i += 1
                path.rename(dst)
    return len(items), logs


def _recent_facts(cfg: StoreConfig, days: int) -> list[dict[str, str]]:
    since = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
    paths: list[Path] = []
    if cfg.inbox_dir.is_dir():
        paths.extend(p for p in cfg.inbox_dir.iterdir() if "-facts-" in p.name and p.is_file())
    pdir = cfg.inbox_dir / "processed"
    if pdir.is_dir():
        paths.extend(p for p in pdir.iterdir() if "-facts-" in p.name and p.is_file())
    out: list[dict[str, str]] = []
    for p in sorted(paths):
        for line in _read(p).splitlines():
            m = FACT_RE.match(line)
            if m and m.group(3) >= since:
                out.append({"kind": m.group(1), "fact": m.group(2), "date": m.group(3), "src": m.group(4), "ids": m.group(5)})
    return out


def _git_log(cfg: StoreConfig, days: int) -> list[str]:
    if not (cfg.root / ".git").exists():
        return []
    r = subprocess.run(
        ["git", "log", f"--since={days} days ago", "--format=%ad %s", "--date=short"],
        cwd=cfg.root,
        capture_output=True,
        text=True,
    )
    return [line for line in r.stdout.splitlines() if ": sync " not in line]


REVIEW_PROMPT = """Audit one file of {user_name}'s shared AI memory. Only act on clear evidence of:
- SUPERSEDED (newer E-line proves line changed -> CHANGE)
- ENDED (evidence shows it ended/was removed -> REMOVE)
- CONTRADICTION (two lines cannot both be true -> CHANGE one, citing the other)
- DUPLICATE (same fact stated twice -> REMOVE less complete copy, citing the other)
No style edits, no shortening, no adding new facts. Cite F-lines, C-lines, or E-lines in `sources`. Return [] if clean.

=== FILE {name} (F-lines) ===
{body}

{core_part}=== EVIDENCE (E-lines) ===
{evidence}"""


def distill_review(cfg: StoreConfig, *, dry_run: bool = False) -> tuple[int, list[str]]:
    logs: list[str] = []
    if not llm_available(cfg):
        return -1, [f"review: local LLM not reachable at {cfg.llm_url}"]
    with _writer_lock(cfg, dry_run):
        files = _memory_files(cfg)

    facts = _recent_facts(cfg, 14)
    ev: dict[str, str] = {}
    for f in facts:
        ev[f"E{len(ev) + 1}"] = f"{f['date']} [{f['kind']}] {f['fact']} ({f['src']} {f['ids']})"
    for line in _git_log(cfg, 14):
        ev[f"E{len(ev) + 1}"] = "commit " + line
    ev = {k: v[:300] for k, v in list(ev.items())[-250:]}
    ev_text = "\n".join(f"{k}: {v}" for k, v in ev.items()) or "(none)"

    extra_stop = _user_stop(cfg)
    items: list[tuple[dict[str, Any], dict[str, str]]] = []
    backend = "none"
    schema = _items_schema({"problem": {"type": "string", "enum": ["SUPERSEDED", "ENDED", "CONTRADICTION", "DUPLICATE"]}})

    for name, body in files.items():
        if not body.strip():
            continue
        refs = dict(ev)
        refs.update({f"F{i}": line for i, line in enumerate(body.splitlines(), 1)})
        core_part = ""
        if name != "core.md":
            refs.update({f"C{i}": line for i, line in enumerate(files["core.md"].splitlines(), 1)})
            core_part = f"=== core.md (C-lines) ===\n{_numbered(files['core.md'], 'C')}\n\n"
        prompt = REVIEW_PROMPT.format(
            user_name=cfg.user_name,
            name=name,
            body=_numbered(body, "F"),
            core_part=core_part,
            evidence=ev_text,
        )
        try:
            res, backend = complete(cfg, prompt, schema=schema, max_tokens=2500, timeout=600.0)
            candidates = _expect_list(res, "items")
        except Exception as exc:
            logs.append(f"review {name}: model failed ({exc})")
            return -1, logs
        for it in candidates:
            if it.get("op") == "ADD":
                continue
            it["target"] = name
            old = str(it.get("old", "")).strip()
            it["sources"] = [s for s in it.get("sources", []) if s in refs and refs[s].strip() != old]
            ok, why = _check_item(it, files, set(it["sources"]))
            if not ok:
                logs.append(f"  drop {name}: {why}")
                continue
            evidence = [refs[x] for x in it["sources"]]
            if not _relevant(old, evidence, extra_stop):
                continue
            if it["op"] == "CHANGE" and not _supported_change(it, evidence, extra_stop):
                continue
            it["kind"] = "CLEANUP"
            it["why"] = f"{it.get('problem', '?')}: {it.get('why', '')}"
            items.append((it, refs))

    with _writer_lock(cfg, dry_run):
        if files != _memory_files(cfg):
            return -1, logs + ["review: memory files changed during inference, skipping write"]
        count, msg = _write_items(
            cfg,
            "Weekly cleanup (deduction)",
            [_render_item(it, refs) for it, refs in items[:15]],
            backend,
            dry_run=dry_run,
        )
        logs.append(msg)
        return count, logs


PATTERN_PROMPT = """From the dated facts about {user_name} below, identify recurring working PATTERNS (tendencies or
preferences appearing across >=3 distinct facts on >=2 different dates). Cite all supporting E-ids in `sources`.
Target: "topics/patterns.md", op "ADD", old "", kind "PATTERN". Return [] if none qualify.

=== EXISTING MEMORY ===
{existing}

=== FACTS ===
{facts}"""


def _independent_support(it: dict[str, Any], ev: dict[str, dict[str, str]], extra_stop: set[str]) -> list[str]:
    sources: list[str] = []
    messages: set[str] = set()
    statements: set[str] = set()
    for key in it.get("sources", []):
        if key not in ev:
            continue
        f = ev[key]
        ids = set(f["ids"].split(","))
        stmt = _norm(f["fact"])
        if not ids.isdisjoint(messages) or stmt in statements or not _relevant(str(it.get("new", "")), [f["fact"][:220]], extra_stop, need=1):
            continue
        messages.update(ids)
        statements.add(stmt)
        sources.append(key)
    return sources


def distill_patterns(cfg: StoreConfig, *, dry_run: bool = False) -> tuple[int, list[str]]:
    logs: list[str] = []
    if not llm_available(cfg):
        return -1, [f"patterns: local LLM not reachable at {cfg.llm_url}"]
    with _writer_lock(cfg, dry_run):
        files = _memory_files(cfg)
    facts = _recent_facts(cfg, 30)
    if len(facts) < 6:
        return 0, [f"patterns: only {len(facts)} facts in last 30 days; skipping"]

    ev = {f"E{i}": f for i, f in enumerate(facts[-400:], 1)}
    text = "\n".join(f"{k}: {f['date']} {f['fact'][:220]}" for k, f in ev.items())
    existing = "\n\n".join(
        f"--- {n} ---\n{files[n]}" for n in ("core.md", "topics/profile.md", "topics/patterns.md") if n in files
    )
    try:
        res, backend = complete(
            cfg,
            PATTERN_PROMPT.format(user_name=cfg.user_name, existing=existing, facts=text),
            schema=_items_schema(),
            max_tokens=2500,
            timeout=600.0,
        )
        candidates = _expect_list(res, "items")
    except Exception as exc:
        return -1, [f"patterns: model failed ({exc})"]

    extra_stop = _user_stop(cfg)
    items: list[dict[str, Any]] = []
    for it in candidates:
        it.update({"op": "ADD", "target": "topics/patterns.md", "kind": "PATTERN", "old": ""})
        srcs = _independent_support(it, ev, extra_stop)
        if len(srcs) < 3 or len({ev[s]["date"] for s in srcs}) < 2:
            continue
        ok, _ = _check_item(it, files, set(srcs), need_sources=3)
        if not ok:
            continue
        it["why"] = f"{str(it.get('why', '')).rstrip('.')} (inferred from {len(srcs)} facts, {len({ev[s]['date'] for s in srcs})} days)"
        items.append(it)

    lines = {k: f"{f['date']} {f['ids']} {f['fact']}" for k, f in ev.items()}
    with _writer_lock(cfg, dry_run):
        if files != _memory_files(cfg):
            return -1, logs + ["patterns: memory files changed during inference, skipping write"]
        count, msg = _write_items(
            cfg,
            "Weekly patterns (induction; inferred)",
            [_render_item(it, lines) for it in items],
            backend,
            dry_run=dry_run,
        )
        logs.append(msg)
        return count, logs


def run_distill(
    cfg: StoreConfig,
    action: str,
    *,
    max_batches: int = 80,
    from_date: str = "",
    max_items: int = 12,
    dry_run: bool = False,
) -> tuple[int, list[str]]:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(cfg.state_dir / "distill.lock"):
        if action == "extract":
            rc, logs = distill_extract(cfg, max_batches=max_batches, from_date=from_date, dry_run=dry_run)
        elif action == "propose":
            rc, logs = distill_propose(cfg, max_items=max_items, dry_run=dry_run)
        elif action == "review":
            rc, logs = distill_review(cfg, dry_run=dry_run)
        elif action == "patterns":
            rc, logs = distill_patterns(cfg, dry_run=dry_run)
        else:
            return 2, [f"unknown distill action: {action}"]
    return (1 if rc < 0 else 0), logs
