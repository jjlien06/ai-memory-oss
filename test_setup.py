"""First-run setup with fictional assistants in an isolated home directory."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ai_memory.config import init_store, load_config
from ai_memory.indexer import open_ro
from ai_memory.publish import BEGIN_HEADER, discover_targets
from ai_memory.setup import run_setup


class SetupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.root = self.home / "Private notes"
        self.command = f"python3 '/tools/AI Memory.pyz' --dir '{self.root}'"
        self.claude = self.home / ".claude" / "CLAUDE.md"
        self.codex = self.home / ".codex" / "AGENTS.md"
        self.claude.parent.mkdir()
        self.codex.parent.mkdir()
        self.claude.write_bytes(b"Local-only note.\n")
        project = self.claude.parent / "projects" / "fixture"
        project.mkdir(parents=True)
        event = {
            "type": "user", "uuid": "m1",
            "message": {"content": "We keep all staging ferry departure timestamps in UTC."},
        }
        (project / "session.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")

    def setup(self, *answers, **flags):
        args = dict(user=None, yes=False, publish=False, store_only=False)
        output = io.StringIO()
        with patch("builtins.input", side_effect=answers) as prompts, redirect_stdout(output):
            rc = run_setup(self.root, home=self.home, command=self.command, **(args | flags))
        self.assertEqual(rc, 0, output.getvalue())
        self.assertEqual(prompts.call_count, len(answers))
        self.cfg = load_config(self.root, home=self.home)
        with closing(open_ro(self.cfg.db_path)) as db:
            self.sources = {row[0] for row in db.execute("SELECT DISTINCT source FROM chunks")}
        return output.getvalue()

    def test_unattended_defaults_are_private_and_repeatable(self):
        output = self.setup(yes=True, user="Alex")
        self.assertIn(f"{self.command} recall", output)
        self.assertTrue(self.cfg.data["store_only"])
        self.assertEqual(self.sources, {"memory"})
        self.assertIn(self.command, self.cfg.core_path.read_text(encoding="utf-8"))
        self.assertFalse(self.codex.exists())
        self.assertEqual(self.claude.read_bytes(), b"Local-only note.\n")
        self.cfg.core_path.write_bytes(b"My edits\n")
        settings = self.cfg.config_path.read_bytes()
        self.setup(yes=True, user="Different")
        self.assertEqual(self.cfg.core_path.read_bytes(), b"My edits\n")
        self.assertEqual(self.cfg.config_path.read_bytes(), settings)

    def test_unattended_publish_requires_flag_and_skips_history(self):
        self.setup(yes=True, publish=True)
        self.assertEqual(self.sources, {"memory"})
        self.assertTrue(self.claude.read_bytes().endswith(b"Local-only note.\n"))
        self.assertTrue(self.codex.read_bytes().startswith(BEGIN_HEADER.encode()))
        self.assertEqual(next(self.cfg.backups_dir.glob("*.orig")).read_bytes(), b"Local-only note.\n")

    def test_unattended_publish_respects_previous_selection(self):
        self.setup("2", "yes", user="Alex", store_only=True)
        self.cfg.core_path.write_bytes(b"Changed instruction\n")
        self.setup(yes=True, publish=True)
        self.assertIn(b"Changed instruction", self.codex.read_bytes())
        self.assertEqual(self.claude.read_bytes(), b"Local-only note.\n")

    def test_selection_preview_and_explicit_consent(self):
        output = self.setup("Alex", "no", "9", "2", "yes")
        self.assertIn("would create file", output)
        self.assertNotIn("Local-only note.", output)
        self.assertIn("Alex", self.codex.read_text(encoding="utf-8"))
        self.assertEqual(self.claude.read_bytes(), b"Local-only note.\n")
        self.assertEqual([t.path for t in discover_targets(self.cfg)], [self.codex])
        self.assertEqual(self.sources, {"memory"})

    def test_declining_publish_leaves_assistants_untouched(self):
        output = self.setup("all", "no", user="Alex", store_only=True)
        self.assertIn("would insert", output)
        self.setup("", publish=True, store_only=True)
        self.assertFalse(self.codex.exists())
        self.assertEqual(self.claude.read_bytes(), b"Local-only note.\n")
        self.assertFalse(list(self.cfg.backups_dir.iterdir()))

    def test_history_is_opt_in_and_independent_of_publish(self):
        self.setup("yes", "none", user="Alex")
        self.assertFalse(self.cfg.data["store_only"])
        self.assertIn("claude", self.sources)
        self.assertFalse(self.codex.exists())
        self.setup(yes=True, store_only=True)
        self.assertTrue(self.cfg.data["store_only"])
        self.assertIn("claude", self.sources)  # Existing records stay intact.

    def test_existing_preferences_and_unknown_keys_survive_reconfiguration(self):
        cfg = init_store(self.root, home=self.home, user_name="Alex")
        custom = {"path": "~/custom.md", "position": "bottom", "extra": 7}
        cfg.data.update(auto_detect_targets=False, targets=[custom], custom_setting={"key": "value"})
        cfg.config_path.write_text(json.dumps(cfg.data), encoding="utf-8")
        self.setup(yes=True)
        self.assertEqual(self.cfg.data, cfg.data)
        self.assertEqual(self.sources, {"memory"})
        self.setup("no", "detect", "2", "yes")
        self.assertTrue(self.cfg.data["store_only"])
        self.assertEqual(self.cfg.data["custom_setting"], {"key": "value"})
        self.assertEqual(self.cfg.data["targets"][0], custom)
        self.assertFalse((self.home / "custom.md").exists())
        self.assertIn(BEGIN_HEADER.encode(), self.claude.read_bytes())
        self.assertFalse(self.codex.exists())

    def test_custom_file_can_be_added_and_selected(self):
        self.setup("+", "~/Tool instructions.md", "3", "y", user="Alex", store_only=True)
        custom = self.home / "Tool instructions.md"
        self.assertTrue(custom.read_bytes().startswith(BEGIN_HEADER.encode()))
        self.assertEqual([t.path for t in discover_targets(self.cfg)], [custom])
        self.assertFalse(self.codex.exists())

    def test_no_publication_on_interrupted_prompt_or_failed_preflight(self):
        with self.assertRaisesRegex(ValueError, "--yes"):
            self.setup("all", EOFError, user="Alex", store_only=True)
        self.codex.write_bytes(b"<!-- AI-MEMORY:BEGIN")
        with self.assertRaisesRegex(ValueError, "malformed"):
            self.setup(yes=True, publish=True)
        self.assertEqual(self.claude.read_bytes(), b"Local-only note.\n")
