"""Conservative matching for one-value duration policies in saved notes."""

from __future__ import annotations

import re

# Keep the grammar narrow. In particular, never infer that two similar
# sentences with names, dates, lists or bare numbers describe one setting.
_DURATION = re.compile(
    r"(?P<before>[A-Za-z]+(?: [A-Za-z]+){0,9}) "
    r"(?P<number>0|[1-9][0-9]{0,5}) "
    r"(?P<unit>ms|milliseconds?|seconds?|minutes?|hours?|days?|weeks?|months?|years?)"
    r"(?P<after>(?: [A-Za-z]+){0,9})\.?"
)
_SETTING = set("retention timeout delay interval expiry expiration duration window ttl cooldown period".split())
_EXCLUDE = set(
    "and or nor either both between from through until before after each per versus except "
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
    "hundred thousand million dozen half quarter id identifier number version ticket issue build "
    "today tomorrow yesterday last next january february march april may june july august "
    "september october november december monday tuesday wednesday thursday friday saturday sunday".split()
)
_STAMP = re.compile(r"## [0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}")


def setting_key(text: str) -> str | None:
    """Identify a single duration slot. Input is a plain note or one Markdown bullet."""
    text = text.removeprefix("- ")
    match = _DURATION.fullmatch(text)
    if not match:
        return None
    before = match["before"].split()
    after = match["after"].split()
    first = before[0].lower()
    if first in {"the", "cache", "default"} or first in _SETTING:
        before[0] = first
    needs_setting = True
    if first == "use" and len(before) == 1 and after[:1] == ["for"]:
        subject = after[1:]
    elif not after and first in {"keep", "retain", "cache"} and before[-1] == "for":
        subject = before[1:-1]
        needs_setting = False
    elif not after and first == "set" and before[-1] == "to":
        subject = before[1:-1]
    elif not after and before[-1] == "is":
        subject = before[:-1]
    else:
        return None
    if not subject or any(word.lower() in _EXCLUDE for word in subject):
        return None
    if needs_setting and subject[-1].lower() not in _SETTING:
        return None
    if any(not word.islower() and word not in {"API", "HTTP", "TTL"} for word in subject):
        return None

    # Keep units and context distinct. Singular/plural is the only allowed
    # difference beyond the value and a sentence-final period.
    unit = match["unit"]
    if unit != "ms":
        unit = unit.removesuffix("s")
    return f"{match['before']} {{value}} {unit}{match['after']}"


def duration_value(line: str) -> str:
    match = _DURATION.fullmatch(line.removeprefix("- "))
    if not match:
        raise ValueError("Expected a single duration setting.")
    return f"{match['number']} {match['unit']}"


def isolated_entry(lines: list[str], index: int) -> bool:
    """An entry produced by remember has its own heading and a single bullet."""
    return (
        index > 0
        and _STAMP.fullmatch(lines[index - 1]) is not None
        and (index + 1 == len(lines) or lines[index + 1].startswith("## "))
    )


def replacement_index(lines: list[str], line: str, *, core: bool, replaces: str | None) -> int | None:
    """Require explicit intent for shared instructions, ambiguous matches and manual lists."""
    if replaces is not None:
        old = f"- {replaces}"
        matches = [i for i, existing in enumerate(lines) if existing == old]
        if not matches:
            raise ValueError("The earlier note was not found. Check the file and use its exact text without '- '.")
        if len(matches) != 1:
            raise ValueError("More than one note matches that text. Edit the intended line in the Markdown file.")
        if old != line and line in lines:
            raise ValueError("The new note already exists. No notes were changed.")
        return matches[0]

    if line in lines:
        return None
    key = setting_key(line)
    if key is None:
        return None
    matches = [i for i, existing in enumerate(lines) if existing.startswith("- ") and setting_key(existing) == key]
    if not matches:
        return None
    if core or len(matches) != 1 or not isolated_entry(lines, matches[0]):
        raise ValueError("A similar setting already exists. Use --replaces with the exact earlier note to update it.")
    return matches[0]
