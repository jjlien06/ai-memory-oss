"""Time the local keyword pipeline on a reproducible, fictional workload."""

from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_memory.config import init_store
from ai_memory.indexer import run_index
from ai_memory.recall import run_recall


def measure(fn, repeats: int = 1) -> float:
    times = []
    for _ in range(repeats):
        start = perf_counter()
        fn()
        times.append((perf_counter() - start) * 1000)
    return round(statistics.median(times), 3)


def benchmark(home: Path, messages: int, notes: int, repeats: int) -> dict:
    cfg = init_store(home / "store", home=home, host_name="bench")
    cfg.data["index_mode"] = "keyword"
    sessions = home / ".codex" / "sessions"
    sessions.mkdir(parents=True)
    with (sessions / "example.jsonl").open("w", encoding="utf-8") as stream:
        print(json.dumps({"type": "session_meta", "payload": {"id": "sample", "source": "cli"}}), file=stream)
        for i in range(messages):
            text = f"Tracking issue {i} for release {i % 50} in the harbor scheduling service"
            if i % 1000 == 0:
                text += " with a lighthouse sensor"
            event = {
                "type": "response_item", "ordinal": i,
                "payload": {"type": "message", "role": "user", "content": [{"text": text}]},
            }
            print(json.dumps(event), file=stream)
    files = [cfg.topics_dir / f"note-{i}.md" for i in range(notes)]
    for i, path in enumerate(files):
        path.write_text(f"Decision {i} for ferry departures near the old terminal.\n", encoding="utf-8")

    def index():
        rc, lines = run_index(cfg, no_embed=True)
        if rc:
            raise RuntimeError(lines)

    def query():
        rc, body = run_recall(cfg, query="lighthouse", local=True, mode="fast")
        if rc or "lighthouse sensor" not in body:
            raise RuntimeError(body)

    def cli():
        completed = subprocess.run(
            [sys.executable, "-m", "ai_memory", "--dir", str(cfg.root), "recall", "--local", "lighthouse"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
        if "lighthouse sensor" not in completed.stdout:
            raise RuntimeError(completed.stdout)

    results = {
        "python": platform.python_version(), "sqlite": sqlite3.sqlite_version,
        "messages": messages, "notes": notes, "repeats": repeats,
        "first_index_ms": measure(index),
        "unchanged_index_ms": measure(index, 3),
    }
    for i, path in enumerate(files[::10]):
        path.write_text(f"Decision {i * 10} updated for ferry departures at the new terminal.\n", encoding="utf-8")
    results["edit_10pct_ms"] = measure(index)
    query()
    cli()
    results["recall_ms"] = measure(query, repeats)
    results["cli_recall_ms"] = measure(cli, repeats)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--messages", type=int, default=50_000)
    parser.add_argument("--notes", type=int, default=1_000)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if min(args.messages, args.notes, args.repeats) < 1:
        parser.error("all counts must be positive")
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(benchmark(Path(tmp).resolve(), **vars(args)), indent=2))
