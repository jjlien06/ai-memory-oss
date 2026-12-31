"""Local, bounded reranking of FTS5 passages and nearby conversational evidence."""

from __future__ import annotations

import re
import sqlite3

_QUESTION = re.compile(r"^\s*(?:who|what|when|which|where|why|how)\b", re.I)
_FIRST_PERSON = re.compile(r"\b(?:i|my|we|our|me|mine|us)\b", re.I)
_QUESTION_WORDS = set(
    "she he her hers his him himself herself their themselves them they its itself own been being "
    "also both might many much most likely like type kind kinds some done doing including mention "
    "mentioned say said tell told think thinks get got take".split()
)

# Porter stemming already covers regular inflections. Keep the original word
# in each expansion and only expand questions, so literal code searches for
# e.g. 'go' or 'get' aren't treated as English verbs.
_IRREGULAR = {
    word: group.split()
    for group in (
        "begin began begun", "become became", "break broke broken", "bring brought", "build built",
        "buy bought", "choose chose chosen", "draw drew drawn", "drive drove driven", "eat ate eaten",
        "feel felt", "find found", "fly flew flown", "give gave given", "go went gone", "grow grew grown",
        "keep kept", "know knew known", "lead led", "leave left", "lose lost", "make made", "meet met",
        "pay paid", "ride rode ridden", "run ran", "see saw seen", "sell sold", "send sent",
        "show shown", "sing sang sung", "speak spoke spoken", "spend spent", "steal stole stolen",
        "teach taught", "wear wore worn", "win won", "write wrote written",
    )
    for word in group.split()
}


def _expression(terms: list[str]) -> str:
    return " OR ".join(f'"{token}"' for token in dict.fromkeys(terms))


def _evidence_weight(title: str, text: str, names: set[str]) -> float:
    # Prefer a named person's own statements over mentions or questions
    # addressed to them. Titles need to match the whole name.
    weight = 1.0
    if (title or "").lower() in names:
        weight *= 2
        if _FIRST_PERSON.search(text):
            weight *= 1.5
    return weight * (0.75 if "?" in text else 1.0)


def ranked_ids(
    db: sqlite3.Connection, query: str, words: list[str], where: str, params: list, k: int, *, sessions: bool,
) -> list[int]:
    """Return candidate IDs for search_db, which still filters and deduplicates final rows."""
    if not words:
        return []
    question = "?" in query or bool(_QUESTION.match(query))
    terms = [w for w in words if w not in _QUESTION_WORDS] if question else words
    terms = terms or words
    names = set()
    if question:
        # Probe the title index instead of enumerating the store's speakers.
        # Pulling a frequent speaker into the body query can return every turn.
        titles = db.execute(
            "SELECT chunks.title FROM fts JOIN chunks ON chunks.id = fts.rowid "
            f"WHERE fts MATCH ? AND {where} LIMIT 24", (f"title:({_expression(terms)})", *params),
        )
        names = {name.lower() for (name,) in titles if name and name.lower() in terms}
        content = [word for word in terms if word not in names] or terms
        terms = [term for word in content for term in _IRREGULAR.get(word, [word])]

    context = "session, turn" if sessions else "NULL, NULL"
    rows = db.execute(
        f"SELECT chunks.id, chunks.title, chunks.text, source, {context}, -bm25(fts, 1.0, 0.3) AS score "
        f"FROM fts JOIN chunks ON chunks.id = fts.rowid WHERE fts MATCH ? AND {where} "
        "ORDER BY score DESC, ts DESC, CASE WHEN source='memory' THEN -chunks.id ELSE chunks.id END LIMIT ?",
        (_expression(terms), *params, max(64, k * 6)),
    ).fetchall()
    scores = {}
    weights = {}
    keywords = set(terms)
    for cid, title, text, _, _, _, score in rows:
        # Reward distinct query terms in the body.
        if len(keywords) > 1:
            shared = keywords.intersection(re.findall(r"\w+", text.lower()))
            score *= 1 + 0.25 * max(0, len(shared) - 1)
        scores[cid] = score
        weights[cid] = _evidence_weight(title, text, names) if question else 1.0

    if question and sessions:
        # Answers often omit the terms in the preceding question. Pass a
        # fraction of each seed's original score one turn in either direction.
        # The (source, session, turn) index keeps these lookups bounded.
        for _, _, text, source, session, turn, score in rows[:20]:
            if not session or turn is None:
                continue
            for op, order in (("<", "DESC"), (">", "ASC")):
                neighbor = db.execute(
                    "SELECT id, title, text FROM chunks WHERE id = "
                    f"(SELECT id FROM chunks WHERE source=? AND session=? AND turn {op} ? "
                    f"ORDER BY turn {order} LIMIT 1) AND {where}", (source, session, turn, *params),
                ).fetchone()
                if neighbor:
                    cid, title, body = neighbor
                    likely_answer = ("?" in text) == (op == ">")
                    scores[cid] = scores.get(cid, 0.0) + score * (0.75 if likely_answer else 0.4)
                    if cid not in weights:
                        weights[cid] = _evidence_weight(title, body, names)
    return sorted(scores, key=lambda cid: -scores[cid] * weights[cid])
