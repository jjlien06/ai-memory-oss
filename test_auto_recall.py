"""Exercise both assistants' generated commands in isolated stores, without a model."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ai_memory.auto_recall import EVENT, FILES
from ai_memory.config import load_config

CLI = Path(__file__).resolve().parent / "ai-memory"


class AutoRecallTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.root = self.home / "Alex's work & notes"
        self.env = dict(os.environ, HOME=str(self.home), AI_MEMORY_HOME=str(self.root))
        for filename, _ in FILES.values():
            (self.home / filename).parent.mkdir()
        self.cli("setup", "--yes", "--publish")
        self.prompt = "How long is invoice retention?"

    def cli(self, *args, expected=0, answers=""):
        p = subprocess.run([sys.executable, str(CLI), *args], env=self.env, cwd=self.home, text=True,
                           input=answers, capture_output=True, timeout=10)
        self.assertEqual(p.returncode, expected, p.stdout + p.stderr)
        return p.stdout + p.stderr

    def invoke(self, command, *, cwd=None, raw=None):
        event = dict(hook_event_name=EVENT, cwd=str(cwd or self.home), prompt=self.prompt)
        env = dict(self.env, AI_MEMORY_HOME=str(self.home / "other store"))
        p = subprocess.run(shlex.split(command), input=raw if raw is not None else json.dumps(event),
                           cwd=self.home, env=env, text=True, capture_output=True, timeout=10)
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        payload = json.loads(p.stdout)
        if not payload:
            return []
        response = payload["hookSpecificOutput"]
        self.assertEqual(response["hookEventName"], EVENT)
        return json.loads(response["additionalContext"].split("\n", 1)[1])

    def hooks(self, assistant):
        return json.loads((self.home / FILES[assistant][0]).read_text())["hooks"][EVENT]

    def test_both_assistants_opt_in_deduplicate_and_remove_only_our_hook(self):
        self.cli("remember", "Use 14 days for invoice retention.")
        self.cli("remember", "Use 30 days for invoice retention.")
        for assistant, (filename, _) in FILES.items():
            with self.subTest(assistant=assistant):
                path = self.home / filename
                old = {"hooks": {EVENT: [{"hooks": [{"type": "command", "command": "keep"}]}]}, "extra": True}
                path.write_text(json.dumps(old))
                before = path.read_bytes()
                self.assertIn("Preview only", self.cli("auto-recall", assistant))
                self.assertEqual(before, path.read_bytes())
                self.cli("auto-recall", assistant, "--apply")
                self.cli("auto-recall", assistant, "--apply")
                self.assertEqual(len(self.hooks(assistant)), 2)
                command = self.hooks(assistant)[-1]["hooks"][0]["command"]
                record, = self.invoke(command)
                self.assertEqual(record["note"], "Use 30 days for invoice retention.")
                self.assertIn("30 days", self.cli("recall", "--show", record["citation"]))
                self.cli("auto-recall", assistant, "--disable", "--apply")
                self.assertEqual(json.loads(path.read_text()), old)

    def test_scoped_hooks_never_fall_back_to_another_project_or_global_notes(self):
        self.cli("remember", "Use 30 days for invoice retention.")
        self.cli("auto-recall", "codex", "--apply")
        folder = self.home / "work"
        (folder / "src").mkdir(parents=True)
        self.cli("project", "init", "atlas", "--path", str(folder), "--connect", "codex")
        self.cli("--project", "atlas", "remember", "Use 7 days for invoice retention.")
        self.cli("--project", "atlas", "auto-recall", "codex", "--apply")
        first, second = [h["hooks"][0]["command"] for h in self.hooks("codex")]
        self.assertEqual(self.invoke(first, cwd=folder), [])
        self.assertEqual(self.invoke(second), [])
        self.assertIn("7 days", self.invoke(second, cwd=folder / "src")[0]["note"])
        self.cli("project", "init", "atlas", "--connect", "none")
        self.assertEqual(self.invoke(second, cwd=folder), [])
        self.assertEqual(self.invoke(first, cwd=folder), [])

    def test_hook_ignores_other_files_irrelevant_prompts_and_disconnected_assistants(self):
        self.cli("auto-recall", "claude", "--apply")
        command = self.hooks("claude")[0]["hooks"][0]["command"]
        other = self.root / "topics" / "other.md"
        other.write_text("## 2026-01-01 12:00\n- Invoice retention is private.\n")
        self.assertEqual(self.invoke(command), [])
        self.cli("remember", "Use 30 days for invoice retention.")
        self.assertIn("30 days", self.cli("auto-recall", "claude", "--test", self.prompt))
        self.assertIn("No matching", self.cli("auto-recall", "claude", "--test", "Write music."))
        for raw in ("invalid", "null", "{}", "x" * 70000):
            self.assertEqual(self.invoke(command, raw=raw), [])
        self.cli("setup", "--store-only", answers="none\n")
        self.assertEqual(self.invoke(command), [])
        self.cli("auto-recall", "claude", "--apply", expected=1)
        self.cli("auto-recall", "claude", "--disable", "--apply")
        self.assertNotIn("hooks", json.loads((self.home / FILES["claude"][0]).read_text()))

    def test_malformed_or_duplicate_settings_are_never_overwritten(self):
        path = self.home / FILES["codex"][0]
        for data in ("{", "null", '{"hooks": null}', '{"hooks": {}, "hooks": {}}'):
            path.write_text(data)
            self.cli("auto-recall", "codex", "--apply", expected=1)
            self.assertEqual(path.read_text(), data)

    def test_old_store_cannot_infer_consent_before_setup_is_run_again(self):
        cfg = load_config(self.root, home=self.home)
        cfg.data.pop("target_policy_version")
        cfg.data.update(auto_detect_targets=True, targets=[])
        cfg.config_path.write_text(json.dumps(cfg.data))
        other = self.home / ".gemini"
        other.mkdir()
        self.assertIn("paused", self.cli("sync", "--no-git", "--no-embed"))
        self.assertIn("paused", self.cli("publish"))
        self.assertFalse((other / "GEMINI.md").exists())

    def test_explicit_correction_and_legacy_ties(self):
        self.cli("remember", "Use alpine for releases.")
        self.cli("remember", "Use debian for releases.", "--replaces", "Use alpine for releases.")
        self.assertIn("no matches", self.cli("recall", "alpine"))
        self.cli("undo")
        self.assertIn("alpine", self.cli("recall", "releases"))
        path = self.root / "topics" / "notes.md"
        path.write_text("## 2025-05-20 15:00\n- Use 14 days for invoice retention.\n"
                        "## 2025-05-20 15:00\n- Use 30 days for invoice retention.\n")
        for mode in ("--fast", "--ranked"):
            self.assertIn("30 days", self.cli("recall", mode, "invoice retention", "-k", "1"))
