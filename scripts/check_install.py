"""Exercise a packaged CLI in fresh processes outside the checkout."""

from __future__ import annotations

import json
import os
import plistlib
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path


def check(command: list[str], home: Path) -> None:
    store = home / "Work & Notes"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AI_MEMORY_", "PYTHON", "GIT_"))}
    env.update(HOME=str(home), AI_MEMORY_HOME=str(store), PYTHONUTF8="1")

    def run(*args: str, expected: int = 0) -> str:
        result = subprocess.run(
            [*command, *args], cwd=home, env=env, capture_output=True, text=True, timeout=30,
        )
        if result.returncode != expected or "Traceback" in result.stderr:
            raise RuntimeError(f"{args} exited {result.returncode}\n{result.stdout}\n{result.stderr}")
        return result.stdout

    local = "Use the existing formatter.\r\n"
    target = home / ".codex" / "AGENTS.md"
    target.parent.mkdir()
    target.write_bytes(local.encode())
    project = home / ".claude" / "projects" / "local"
    project.mkdir(parents=True)
    decision = "Keep deployment manifests in the release directory for reproducible builds."
    chat = {"type": "user", "uuid": "turn-a", "message": {"content": decision}}
    (project / "history.jsonl").write_text(json.dumps(chat) + "\n", encoding="utf-8")

    print(run("--version").strip())
    run("init", "--dir", str(store), "--user", "Alex")
    run("doctor")
    run("remember", "Use UTC for invoices")
    token = re.search(r"#\d+@[a-f0-9]{16}", run("recall", "invoices"))[0]
    run("remember", "Use monthly partitions")
    assert "Use UTC for invoices" in run("recall", "--show", token)
    assert "no matches" in run("recall", "--source", "claude", "manifests")
    run("index")
    hits = run("recall", "--source", "claude", "manifests")
    citation = re.search(r"#\d+@[a-f0-9]{16}", hits)[0]
    assert decision in run("recall", "--show", citation)
    edit = ["review", "--target", "core.md", "--op", "ADD", "--new", decision, "--cite", citation]
    run(*edit)
    assert decision not in (store / "core.md").read_text(encoding="utf-8")
    run(*edit, "--approve", "true")
    assert decision in run("recall", "--source", "memory", "manifests")
    assert "Codex" in run("publish", "--dry-run")
    run("publish", "--check", expected=1)
    assert target.read_bytes() == local.encode()
    run("publish")
    run("publish", "--check")
    published = target.read_bytes()
    assert published.endswith(local.encode()) and decision.encode() in published
    assert decision in (home / ".claude" / "CLAUDE.md").read_text(encoding="utf-8")
    assert "invoices" not in published.decode()
    lookup = re.search(r'with `([^`]+ recall "search terms")`', published.decode())[1]
    assistant_env = {key: value for key, value in env.items() if key != "AI_MEMORY_HOME"}
    answer = subprocess.run(
        [*shlex.split(lookup)[:-1], "invoices"], cwd=project, env=assistant_env,
        text=True, capture_output=True, check=True, timeout=30,
    )
    assert "Use UTC for invoices" in answer.stdout
    assert any(p.read_bytes() == local.encode() for p in (store / ".backups").glob("*.orig"))
    run("sync", "--no-git", "--no-embed")
    assert target.read_bytes() == published
    assert "memory" in run("index", "--stats")
    run("--project", "ledger", "setup", "--yes")
    run("--project", "ledger", "remember", "Reconcile shipment counts")
    assert "Reconcile shipment" in run("--project", "ledger", "recall", "shipment")
    assert "Reconcile shipment" in run("--project", "ledger", "recall", "--ranked", "What shipment counts?")
    assert "no matches" in run("recall", "shipment")
    run("--project", "ledger", "remember", "Audit regional totals")
    assert "regional" in run("--project", "ledger", "history")
    run("--project", "ledger", "undo")
    assert "no matches" in run("--project", "ledger", "recall", "regional")
    removal = run("--project", "ledger", "forget", "shipment")
    version = re.search(r"--confirm ([0-9a-f]+)", removal)[1]
    run("--project", "ledger", "forget", "shipment", "--confirm", version)
    assert "no matches" in run("--project", "ledger", "recall", "shipment")
    # Exercise the exact handler installed by this build, from outside the
    # checkout and with no AI_MEMORY_HOME override in the assistant process.
    run("setup", "--yes", "--publish")
    run("remember", "Use 14 days for invoice retention.")
    assert "Updated" in run("remember", "Use 30 days for invoice retention.")
    event = {"hook_event_name": "UserPromptSubmit", "cwd": str(home), "prompt": "What is invoice retention?"}
    for assistant, settings in (("codex", ".codex/hooks.json"), ("claude", ".claude/settings.json")):
        run("auto-recall", assistant, "--apply")
        hooks = json.loads((home / settings).read_text())["hooks"]["UserPromptSubmit"]
        cmd = shlex.split(hooks[0]["hooks"][0]["command"])
        hook = subprocess.run(cmd, input=json.dumps(event), cwd=home, env=assistant_env, timeout=10,
                              text=True, capture_output=True, check=True)
        context = json.loads(hook.stdout)["hookSpecificOutput"]["additionalContext"]
        assert "30 days" in context and "14 days" not in context
        run("auto-recall", assistant, "--disable", "--apply")
    run("schedule", "launchd", "--out-dir", str(home))
    job = plistlib.loads((home / "com.ai-memory.sync.plist").read_bytes())
    subprocess.run([*job["ProgramArguments"][:-2], "status"], cwd=home, env=env, check=True,
                   stdout=subprocess.DEVNULL, timeout=30)
    print("Passed setup, retrieval, review, publication, project isolation, history, forget, sync and scheduling.")


if __name__ == "__main__":
    if len(sys.argv) == 1 or not __debug__:
        raise SystemExit("Usage: python3 scripts/check_install.py COMMAND [ARGS...] (without -O)")
    with tempfile.TemporaryDirectory() as tmp:
        check(sys.argv[1:], Path(tmp).resolve())
