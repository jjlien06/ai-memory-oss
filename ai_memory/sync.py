"""Hourly sync orchestrator, nightly/weekly distillation runners, status dashboard, and scheduler templates."""

from __future__ import annotations

import datetime
import json
import os
import platform
import plistlib
import re
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from ai_memory.config import StoreConfig, atomic_write, file_lock
from ai_memory.distill import run_distill
from ai_memory.harvest import run_harvest
from ai_memory.indexer import index_stats, open_ro, run_index
from ai_memory.publish import publish_all
from ai_memory.review import newest_pending_proposal
from ai_memory.ship import run_ship

DAY_RE = r"\d{4}-\d{2}-\d{2}"
BATCH_RE = re.compile(rf"^inbox/(?:processed/)?{DAY_RE}-(?:facts-)?[a-z0-9][a-z0-9-]*\.md$")
PROPOSAL_RE = re.compile(rf"^proposals/{DAY_RE}(?:-[a-z0-9]+)?\.md$")


def _git(cfg: StoreConfig, *args: str, timeout: float = 120.0) -> str:
    res = subprocess.run(
        ["git", "-c", "user.name=AI-Memory", "-c", "user.email=ai-memory@localhost", *args],
        cwd=cfg.root,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=True,
    )
    return res.stdout


def _has_git_remote(cfg: StoreConfig) -> bool:
    if not (cfg.root / ".git").exists():
        return False
    res = subprocess.run(["git", "remote"], cwd=cfg.root, capture_output=True, text=True)
    return res.returncode == 0 and "origin" in res.stdout.split()


def _is_generated(cfg: StoreConfig, rel_path: str, status: str) -> bool:
    f = cfg.root / rel_path
    if not f.is_file() or f.is_symlink():
        return False
    if BATCH_RE.fullmatch(rel_path) and status in ("??", " A"):
        with f.open(encoding="utf-8") as stream:
            expected = "# Facts from " if "-facts-" in rel_path else "# Harvest "
            return stream.readline().startswith(expected)
    if PROPOSAL_RE.fullmatch(rel_path) and status in ("??", " A", " M"):
        old = _git(cfg, "show", "HEAD:" + rel_path) if status == " M" else ""
        body = f.read_text(encoding="utf-8")
        return (
            body.startswith("status: pending\n# Memory proposals ")
            and body.startswith(old)
            and body[len(old) :].lstrip().startswith("## " if old else "status: pending")
            and bool(re.search(r"(?m)^\d+\. \*\*(ADD|CHANGE|REMOVE)\*\* · target:", body[len(old) :]))
        )
    return False


def inspect_repo(cfg: StoreConfig) -> tuple[list[str], list[str]]:
    """Verify the memory Git repo is clean except for generated inbox/proposal files."""
    branch = _git(cfg, "symbolic-ref", "--quiet", "--short", "HEAD").strip()
    if branch != cfg.git_branch:
        raise RuntimeError(f"automatic sync requires branch {cfg.git_branch!r} (currently on {branch!r})")
    gitdir = Path(_git(cfg, "rev-parse", "--absolute-git-dir").strip())
    for marker in ("rebase-apply", "rebase-merge", "MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "sequencer", "index.lock"):
        if (gitdir / marker).exists():
            raise RuntimeError(f"Git operation in progress ({marker})")

    entries = _git(cfg, "status", "--porcelain=v1", "--no-renames", "--untracked-files=all", "-z")
    paths: list[str] = []
    new_files: list[str] = []
    for entry in entries.split("\0"):
        if not entry:
            continue
        status, rel = entry[:2], entry[3:]
        if status not in ("??", " A", " M", " D"):
            raise RuntimeError(f"staged or conflicting changes present ({rel})")
        if _is_generated(cfg, rel, status):
            if status == "??":
                new_files.append(rel)
        elif status == " D" and BATCH_RE.fullmatch(rel) and Path(rel).parent == Path("inbox"):
            previous = _git(cfg, "show", "HEAD:" + rel)
            stem = Path(rel).stem
            if not any(
                p.is_file() and not p.is_symlink() and p.read_text(encoding="utf-8") == previous
                for p in (cfg.inbox_dir / "processed").glob(stem + "*.md")
            ):
                raise RuntimeError(f"inbox deletion without matching archive ({rel})")
        elif status == "??":
            continue
        else:
            raise RuntimeError(f"uncommitted edits outside generated records ({rel})")
        paths.append(rel)
    return paths, new_files


def git_exchange(cfg: StoreConfig) -> None:
    """Commit only generated inbox/proposal records, rebase onto origin, and push."""
    with file_lock(cfg.state_dir / "writer.lock"):
        paths, new_files = inspect_repo(cfg)
        if paths:
            if new_files:
                _git(cfg, "add", "--intent-to-add", "--", *new_files)
            _git(cfg, "commit", "--quiet", "--only", "-m", time.strftime("AI-Memory: sync %F %T"), "--", *paths)
        _git(cfg, "pull", "--quiet", "--rebase", "--no-autostash", "origin", cfg.git_branch)
    _git(cfg, "push", "--quiet", "origin", cfg.git_branch)


def notify(message: str) -> bool:
    """Best-effort desktop notification on macOS or Linux."""
    system = platform.system()
    try:
        if system == "Darwin" and shutil.which("osascript"):
            subprocess.run(
                ["osascript", "-e", f'display notification "{message}" with title "AI-Memory"'],
                timeout=10,
                check=True,
                capture_output=True,
            )
            return True
        if system == "Linux" and shutil.which("notify-send"):
            subprocess.run(["notify-send", "AI-Memory", message], timeout=10, check=True, capture_output=True)
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    return False


def check_pending_proposals(cfg: StoreConfig, *, send_notification: bool = True) -> str | None:
    marker = cfg.state_dir / "notified"
    pending = newest_pending_proposal(cfg)
    if not pending:
        return None
    body = pending.read_text(encoding="utf-8")
    count = len(re.findall(r"(?m)^\d+\. ", body))
    if not count:
        return None
    key = f"{pending.name} {count}"
    if send_notification and (not marker.exists() or marker.read_text(encoding="utf-8") != key):
        if notify(f"{count} memory proposal(s) waiting. Run `ai-memory review`."):
            atomic_write(marker, key)
    return f"{count} pending proposal(s) in {pending.name}"


def run_sync(
    cfg: StoreConfig,
    *,
    scheduled: bool = False,
    no_git: bool = False,
    no_embed: bool = False,
    embed_seconds: float = 240.0,
) -> tuple[int, list[str]]:
    cfg.state_dir.mkdir(parents=True, exist_ok=True)
    logs: list[str] = [time.strftime("===== %F %T sync")]
    status_file = cfg.state_dir / "sync-status.json"
    status: dict[str, Any] = json.loads(status_file.read_text(encoding="utf-8")) if status_file.exists() else {}
    failures: list[str] = []

    def _stage(name: str, fn) -> bool:
        info = status.setdefault(name, {})
        info["last_attempt"] = int(time.time())
        try:
            res = fn()
            if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], int):
                rc, out = res
                if isinstance(out, list):
                    logs.extend(out)
                elif out:
                    logs.append(str(out))
                if rc != 0:
                    raise RuntimeError(f"exit {rc}")
        except Exception as exc:
            failures.append(name)
            info["failures"] = info.get("failures", 0) + 1
            logs.append(f"{name} failed ({exc}), attempt {info['failures']}")
            if info["failures"] == 3:
                notify(f"AI-Memory {name} failed three times. Run `ai-memory status`.")
        else:
            info.update(failures=0, last_success=int(time.time()))
        atomic_write(status_file, json.dumps(status, indent=2) + "\n")
        return name not in failures

    deadline = time.monotonic() + (1800 if scheduled else 0)
    while True:
        try:
            with file_lock(cfg.state_dir / "sync.lock", blocking=False):
                use_git = (not no_git) and _has_git_remote(cfg)
                if use_git and not _stage("preflight", lambda: inspect_repo(cfg)):
                    return 2, logs

                _stage("harvest", lambda: run_harvest(cfg))

                if use_git:
                    exchanged = _stage("exchange", lambda: git_exchange(cfg))
                    if not exchanged and not _stage("worktree", lambda: inspect_repo(cfg)):
                        return 2, logs

                _stage("publish", lambda: (0, publish_all(cfg)[1]))
                indexed = _stage(
                    "index",
                    lambda: run_index(cfg, no_embed=no_embed, embed_seconds=embed_seconds),
                )
                if indexed and str(cfg.remote.get("host") or "").strip():
                    _stage("ship", lambda: run_ship(cfg))

                _stage("proposals", lambda: (0, check_pending_proposals(cfg) or "no pending proposals"))
                logs.append("failed: " + ", ".join(failures) if failures else "done")
                return (1 if failures else 0), logs
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return 1, logs + ["sync already running"]
            time.sleep(5)


def run_nightly(cfg: StoreConfig, *, max_batches: int = 150, max_items: int = 12, no_git: bool = False) -> tuple[int, list[str]]:
    logs: list[str] = [time.strftime("===== %F %T nightly")]
    rc, out = run_sync(cfg, scheduled=True, no_git=no_git)
    logs.extend(out)
    if rc == 2:
        logs.append("repo not clean; aborting nightly")
        return 2, logs
    status = rc

    erc, eout = run_distill(cfg, "extract", max_batches=max_batches)
    logs.extend(eout)
    if erc != 0:
        status = 1

    if any(cfg.inbox_dir.glob("*.md")):
        prc, pout = run_distill(cfg, "propose", max_items=max_items)
        logs.extend(pout)
        if prc != 0:
            status = 1
    else:
        logs.append("propose: nothing new in inbox")

    rc2, out2 = run_sync(cfg, scheduled=True, no_git=no_git)
    logs.extend(out2)
    if rc2 != 0:
        status = 1
    return status, logs


def run_weekly(cfg: StoreConfig, *, no_git: bool = False) -> tuple[int, list[str]]:
    logs: list[str] = [time.strftime("===== %F %T weekly")]
    rc, out = run_sync(cfg, scheduled=True, no_git=no_git)
    logs.extend(out)
    if rc == 2:
        logs.append("repo not clean; aborting weekly")
        return 2, logs
    status = rc

    for action in ("review", "patterns"):
        arc, aout = run_distill(cfg, action)
        logs.extend(aout)
        if arc != 0:
            status = 1

    rc2, out2 = run_sync(cfg, scheduled=True, no_git=no_git)
    logs.extend(out2)
    if rc2 != 0:
        status = 1
    return status, logs


def render_status(cfg: StoreConfig) -> list[str]:
    lines: list[str] = [f"Store: {cfg.root} (host: {cfg.host_name}, user: {cfg.user_name})"]
    if (cfg.root / ".git").exists():
        res = subprocess.run(["git", "status", "-sb"], cwd=cfg.root, capture_output=True, text=True)
        head = res.stdout.strip().splitlines()[0] if res.stdout.strip() else "unknown"
        lines.append(f"Git:   {head}")
    else:
        lines.append("Git:   not initialized")

    lines.append("\nPublish:")
    try:
        _, pub_lines = publish_all(cfg, check=True)
        lines.extend(pub_lines)
    except (OSError, ValueError) as exc:
        lines.append(f"  {exc}")

    lines.append("\nIndex:")
    lines.extend(index_stats(cfg))

    lines.append("\nProposals:")
    pending = newest_pending_proposal(cfg)
    if pending:
        body = pending.read_text(encoding="utf-8")
        count = len(re.findall(r"(?m)^\d+\. ", body))
        lines.append(f"  {count} pending in {pending.name} (run `ai-memory review`)")
    else:
        lines.append("  0 pending")

    status_file = cfg.state_dir / "sync-status.json"
    if status_file.exists():
        lines.append("\nSync stages:")
        data = json.loads(status_file.read_text(encoding="utf-8"))
        for name, info in data.items():
            fails = info.get("failures", 0)
            la = datetime.datetime.fromtimestamp(info["last_attempt"]).strftime("%Y-%m-%d %H:%M")
            ls = (
                datetime.datetime.fromtimestamp(info["last_success"]).strftime("%Y-%m-%d %H:%M")
                if "last_success" in info
                else "never"
            )
            lines.append(f"  {name:<10} failures={fails:<3} last_attempt={la}  last_success={ls}")

    return lines


def _schedule_launcher() -> list[str]:
    """Keep the invoking interpreter (including its venv) and avoid relying on cron's cwd or PATH."""
    root = Path(__file__).parents[1].resolve()
    if root.is_file():  # A zipapp's __file__ is <archive>/ai_memory/sync.py.
        return [sys.executable, str(root)]
    if (root / "ai-memory").is_file():
        return [sys.executable, str(root / "ai-memory")]
    return [sys.executable, "-m", "ai_memory"]


def generate_schedule(cfg: StoreConfig, kind: str, *, include_distill: bool = False) -> dict[str, str]:
    """Generate scheduler templates only. Installing or starting them is a separate user action."""
    base = [*_schedule_launcher(), "--dir", str(cfg.root)]
    if any("\n" in arg or "\r" in arg for arg in base):
        raise ValueError("scheduler paths must not contain line breaks")
    jobs = {"sync": [*base, "sync", "--scheduled"]}
    if include_distill:
        jobs.update(nightly=[*base, "nightly"], weekly=[*base, "weekly"])

    if kind == "cron":
        times = {"sync": "0 * * * *", "nightly": "0 3 * * *", "weekly": "30 4 * * 0"}
        rows = []
        for name, argv in jobs.items():
            log = shlex.quote(str(cfg.state_dir / f"{name}.log"))
            command = f"{shlex.join(argv)} >> {log} 2>&1"
            # Cron interprets % before the shell sees the quotes.
            rows.append(f"{times[name]} " + command.replace("%", r"\%"))
        return {"crontab.txt": "\n".join(rows) + "\n"}

    out: dict[str, str] = {}
    if kind == "launchd":
        triggers = {
            "sync": {"StartInterval": 3600, "RunAtLoad": True},
            "nightly": {"StartCalendarInterval": {"Hour": 3, "Minute": 0}},
            "weekly": {"StartCalendarInterval": {"Weekday": 0, "Hour": 4, "Minute": 30}},
        }
        for name, argv in jobs.items():
            label = f"com.ai-memory.{name}"
            log = str(cfg.state_dir / f"{name}.log")
            plist = {
                "Label": label,
                "ProgramArguments": argv,
                **triggers[name],
                "StandardOutPath": log,
                "StandardErrorPath": log,
                "LowPriorityIO": True,
            }
            out[f"{label}.plist"] = plistlib.dumps(plist, sort_keys=False).decode("utf-8")
        return out

    if kind == "systemd":
        timers = {
            "sync": "OnBootSec=5m\nOnUnitActiveSec=1h",
            "nightly": "OnCalendar=*-*-* 03:00:00",
            "weekly": "OnCalendar=Sun *-*-* 04:30:00",
        }
        for name, argv in jobs.items():
            # ExecStart has its own quoting, specifier and environment expansion rules.
            command = " ".join(json.dumps(arg, ensure_ascii=False) for arg in argv)
            command = command.replace("%", "%%").replace("$", "$$")
            out[f"ai-memory-{name}.service"] = (
                f"[Unit]\nDescription=AI-Memory {name}\n\n"
                f"[Service]\nType=oneshot\nExecStart={command}\n"
            )
            out[f"ai-memory-{name}.timer"] = (
                f"[Unit]\nDescription=Run AI-Memory {name}\n\n"
                f"[Timer]\n{timers[name]}\nPersistent=true\n\n"
                "[Install]\nWantedBy=timers.target\n"
            )
        return out

    raise ValueError(f"unsupported scheduler type: {kind}")
