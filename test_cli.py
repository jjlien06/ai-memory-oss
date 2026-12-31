"""Product-level regressions under an isolated home directory."""

import io
import json
import os
import re
import shlex
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ai_memory.cli import main
from ai_memory.config import file_lock, load_config


class CommandTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.root = self.home / "Team's notes [work]"
        self.config = self.root / "config.json"
        self.notes = self.root / "topics" / "notes.md"
        env = patch.dict(os.environ, AI_MEMORY_HOME=str(self.root))
        env.start()
        self.addCleanup(env.stop)

    def cli(self, *args, expected=0):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                status = main(list(args), home=self.home)
            except SystemExit as exc:
                status = exc.code
        output = out.getvalue() + err.getvalue()
        self.assertEqual(status, expected, output)
        self.assertNotIn("Traceback", output)
        return output

    def test_empty_home_help_and_diagnostics_do_not_collect_data(self):
        self.assertIn("remember", self.cli())
        self.assertIn("FTS5", self.cli("doctor", expected=1))
        self.assertIn("ai-memory setup", self.cli("index", expected=1))
        self.assertFalse(self.root.exists())

    def test_dir_before_and_after_command_precedes_environment_and_round_trips(self):
        other = str(self.home / "Another person's store")
        self.cli("init", "--dir", other, "--user", "Alex")
        self.cli("--dir", other, "remember", "Prefer citrus fruit")
        result = self.cli("recall", "citrus", "--dir", other)
        command = shlex.split(result.splitlines()[-1])
        self.assertIn(other, command)
        self.assertIn("Prefer citrus fruit", self.cli(*command[command.index("--dir"):]))
        self.assertFalse(self.root.exists())

    def test_note_is_idempotent_and_keeps_an_earlier_citation(self):
        self.cli("init")
        self.cli("remember", "Use UTC")
        token = re.search(r"#\d+@[a-f0-9]{16}", self.cli("recall", "UTC"))[0]
        self.cli("remember", "Ship on Fridays")
        self.assertIn("Already saved", self.cli("remember", "Use UTC"))
        self.assertEqual(self.notes.read_text(encoding="utf-8").count("Use UTC"), 1)
        self.assertIn("Use UTC", self.cli("recall", "--show", token))
        self.assertIn("Ship on Fridays", self.cli("recall", "Fridays"))
        self.cli("index")
        self.assertIn("Use UTC", self.cli("recall", "--show", token))

    def test_saving_a_shared_rule_requires_separate_publish(self):
        target = self.home / ".codex" / "AGENTS.md"
        target.parent.mkdir()
        self.cli("init")
        self.cli("remember", "--core", "Always run integration tests")
        self.cli("remember", "Prefer green tea")
        self.cli("publish", "--dry-run")
        self.assertFalse(target.exists())
        self.cli("publish")
        body = target.read_text(encoding="utf-8")
        self.assertIn("Always run integration tests", body)
        self.assertNotIn("green tea", body)
        self.cli("publish", "--check")

    def test_note_rejects_invalid_input_before_any_write(self):
        self.cli("init")
        for text in ("", "first\nsecond", "api_key=", "<!-- marker -->", "password:"):
            self.cli("remember", text, expected=1)
        self.assertFalse(self.notes.exists())
        self.assertFalse((self.root / ".index" / "recall.db").exists())

    @unittest.skipIf(os.name == "nt", "requires advisory locks")
    def test_busy_index_does_not_lose_or_duplicate_a_saved_note(self):
        self.cli("init")
        with file_lock(self.root / ".index" / "index.lock"):
            self.assertIn("Saved to disk", self.cli("remember", "Keep logs", expected=1))
        self.cli("remember", "Keep logs")
        self.assertEqual(self.notes.read_text(encoding="utf-8").count("Keep logs"), 1)
        self.assertIn("Keep logs", self.cli("recall", "logs"))

    def test_store_only_skips_history_and_harvest_but_includes_custom_notes(self):
        self.cli("init", "--store-only")
        folder = self.home / ".codex" / "memories"
        folder.mkdir(parents=True)
        (folder / "MEMORY.md").write_text("Sensitive draft", encoding="utf-8")
        (self.home / "include.md").write_text("Ship on Wednesday", encoding="utf-8")
        data = json.loads(self.config.read_text(encoding="utf-8"))
        data["extra_markdown_globs"] = ["~/include.md"]
        self.config.write_text(json.dumps(data), encoding="utf-8")
        with patch("ai_memory.indexer.src_codex", side_effect=AssertionError):
            self.cli("index")
        self.assertIn("skipped", self.cli("harvest"))
        self.assertIn("no matches", self.cli("recall", "Sensitive"))
        self.assertIn("Wednesday", self.cli("recall", "Wednesday"))
        self.assertEqual(list((self.root / "inbox").glob("*.md")), [])

    def test_new_store_has_no_default_model_or_remote_calls(self):
        self.cli("init")
        self.assertEqual(load_config().index_mode, "keyword")
        with patch("urllib.request.urlopen") as model, patch("socket.create_connection") as ssh:
            self.cli("index")
            self.assertIn("Standing rules", self.cli("recall", "standing rules"))
            model.assert_not_called()
            ssh.assert_not_called()

    def test_repeated_init_preserves_existing_config_and_core(self):
        self.cli("init", "--user", "Alex")
        self.cli("remember", "--core", "Run migrations before startup")
        self.cli("init", "--user", "Other")
        self.cli("init", "--store-only", expected=1)
        self.assertEqual(load_config().user_name, "Alex")
        self.assertIn("Run migrations", load_config().core_path.read_text(encoding="utf-8"))

    def test_bad_settings_and_arguments_have_actionable_errors(self):
        self.cli("init")
        for args in (["-k", "0"], ["--since", "2026-02-31"], ["--deep", "--fast"]):
            self.cli("recall", "UTC", *args, expected=2)
        self.cli("review", "--approve", "unknown", expected=1)
        for raw in ('{"bad":', '[]', '{"store_only":"false"}', '{"index_mode":"typo"}', '{"targets":[{}]}'):
            self.config.write_text(raw, encoding="utf-8")
            self.assertIn(str(self.config), self.cli("doctor", expected=1))

    def test_invalid_proposal_selection_preserves_all_files(self):
        self.cli("init")
        proposal = self.root / "proposals" / "2026-02-01.md"
        body = (
            "status: pending\n# Memory proposals 2026-02-01\n"
            '1. **ADD** · target: core.md · "Label release builds" — why: Project rule\n'
            "   > Label release builds\n"
            '2. **ADD** · target: core.md · "Use numbered tags" — why: Project rule\n'
        )
        proposal.write_text(body, encoding="utf-8")
        before = (self.root / "core.md").read_bytes()
        for selection in ("1,2", "1,3"):
            self.cli("review", "--approve", selection, "--mark-done", expected=1)
            self.assertEqual(proposal.read_text(encoding="utf-8"), body)
            self.assertEqual((self.root / "core.md").read_bytes(), before)
        self.cli("review", "--approve", "1", "--mark-done")
        self.assertIn("Label release builds", self.cli("recall", "builds"))
        self.cli("review", "--file", str(proposal), "--all", expected=1)
