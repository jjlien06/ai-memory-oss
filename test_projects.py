"""Project lifecycle, search isolation and explicit workspace destinations."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ai_memory.cli import main
from ai_memory.projects import init_project, list_projects, load_project, project_root


class ProjectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.base = self.home / "Shared store"
        self.workspace = self.home / "Ferry tracker"
        self.workspace.mkdir()
        self.codex = self.home / ".codex"
        self.codex.mkdir()
        self.global_rules = self.codex / "AGENTS.md"
        self.global_rules.write_text("Global preferences", encoding="utf-8")
        env = patch.dict(os.environ, {"AI_MEMORY_HOME": str(self.base)})
        env.start()
        self.addCleanup(env.stop)

    def cli(self, *args, expected=0):
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            result = main(list(args), home=self.home)
        self.assertEqual(result, expected, output.getvalue())
        return output.getvalue()

    def test_project_notes_and_history_do_not_cross_scopes(self):
        self.cli("init", "--store-only")
        self.cli("remember", "Global preference for graphite")
        memory = self.codex / "memories"
        memory.mkdir()
        (memory / "MEMORY.md").write_text("Private assistant note about juniper", encoding="utf-8")
        setup = self.cli("--project", "Ferry Plan", "setup", "--yes")
        self.assertIn("ai-memory --project ferry-plan recall timestamps", setup)
        self.cli("remember", "Switch departures to amethyst", "--project", "ferry-plan")
        self.cli("--project", "harbor", "init")
        self.cli("--project", "harbor", "remember", "Schedule cobalt checks")
        self.cli("--project", "ferry-plan", "index")
        self.assertIn("amethyst", self.cli("--project", "ferry-plan", "recall", "amethyst"))
        self.assertIn("ai-memory --project ferry-plan recall --show", self.cli(
            "--project", "ferry-plan", "recall", "amethyst",
        ))
        self.assertIn("no matches", self.cli("--project", "ferry-plan", "recall", "graphite juniper cobalt"))
        self.assertIn("no matches", self.cli("--project", "harbor", "recall", "amethyst"))
        self.assertIn("no matches", self.cli("recall", "amethyst"))
        self.assertEqual([p["name"] for p in json.loads(self.cli("projects", "--json"))], ["ferry-plan", "harbor"])
        self.assertEqual(self.global_rules.read_text(encoding="utf-8"), "Global preferences")

    def test_explicit_connections_only_publish_in_the_project(self):
        args = ["project", "init", "ferry", "--path", str(self.workspace)]
        self.cli(*args)
        self.cli("--project", "ferry", "publish")
        self.assertEqual(list(self.workspace.iterdir()), [])
        self.cli(*args, "--connect", "codex,claude")
        self.assertIn("AGENTS.md", self.cli("--project", "ferry", "publish", "--dry-run"))
        self.assertEqual(list(self.workspace.iterdir()), [])
        self.cli("--project", "ferry", "remember", "--core", "Use the lake schedule.")
        self.cli("--project", "ferry", "publish")
        for name in ("AGENTS.md", "CLAUDE.md"):
            published = (self.workspace / name).read_text(encoding="utf-8")
            self.assertIn("Use the lake schedule.", published)
            self.assertIn("--project ferry", published)
        self.assertFalse((self.workspace / "GEMINI.md").exists())
        self.assertEqual(self.global_rules.read_text(encoding="utf-8"), "Global preferences")
        self.assertIn("already managed", self.cli(
            "project", "init", "other", "--path", str(self.workspace), "--connect", "codex", expected=1,
        ))
        self.cli(*args, "--connect", "none")
        self.assertEqual(load_project(self.base, "ferry", home=self.home).data["targets"], [])

    def test_idempotent_create_and_custom_parent(self):
        other = self.home / "Another store"
        self.cli("project", "init", "pilot", "--dir", str(other))
        self.cli("--dir", str(other), "--project", "pilot", "remember", "Save the beacon manifest")
        self.cli("--dir", str(other), "--project", "pilot", "setup", "--yes")
        self.assertEqual(list_projects(self.base), [])
        cfg = load_project(other, "pilot", home=self.home)
        self.assertTrue(cfg.data["store_only"])
        self.assertEqual(cfg.index_mode, "keyword")
        self.assertFalse(cfg.data["auto_detect_targets"])
        self.assertEqual(cfg.data["targets"], [])
        self.assertIn("beacon", (cfg.topics_dir / "notes.md").read_text(encoding="utf-8"))
        self.assertFalse((other / "config.json").exists())

    def test_bad_names_unrelated_directories_and_unknown_projects(self):
        for name in ("", ".", "..", "a/b", "../another", "a\\b", "/tmp", "x" * 65):
            with self.subTest(name=name), self.assertRaises(ValueError):
                project_root(self.base, name)
        self.assertIn("Unknown project", self.cli("--project", "unknown", "remember", "Test", expected=1))
        self.assertFalse(self.base.exists())
        unrelated = self.base / "projects" / "existing"
        unrelated.mkdir(parents=True)
        (unrelated / "notes.md").write_text("Keep me", encoding="utf-8")
        with self.assertRaises(ValueError):
            init_project(self.base, "existing", home=self.home)
        self.assertEqual(list_projects(self.base), [])
        self.assertEqual(list(unrelated.iterdir()), [unrelated / "notes.md"])

    def test_reject_unsafe_destinations(self):
        for target in (self.home, self.codex, self.home / "absent", None):
            with self.subTest(target=target), self.assertRaises(ValueError):
                init_project(self.base, "unsafe", home=self.home, path=target, connect="codex")
        (self.workspace / "AGENTS.md").symlink_to(self.global_rules)
        with self.assertRaises(ValueError):
            init_project(self.base, "link", home=self.home, path=self.workspace, connect="codex")
        (self.base / "projects" / "linked-store").symlink_to(self.workspace)
        with self.assertRaises(ValueError):
            init_project(self.base, "linked-store", home=self.home)
        self.assertEqual(self.global_rules.read_text(encoding="utf-8"), "Global preferences")

    def test_modified_config_cannot_silently_enable_global_targets_or_scans(self):
        cfg = init_project(self.base, "pilot", home=self.home)
        for change in ({"auto_detect_targets": True}, {"store_only": False},
                       {"targets": [{"path": "~/.codex/AGENTS.md"}]}):
            with self.subTest(change=change):
                cfg.config_path.write_text(json.dumps({**cfg.data, **change}), encoding="utf-8")
                self.assertIn("project-level", self.cli("--project", "pilot", "publish", expected=1))
        self.assertEqual(self.global_rules.read_text(encoding="utf-8"), "Global preferences")


if __name__ == "__main__":
    unittest.main()
