"""Filesystem and preview guarantees for publishing to existing assistant files."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_memory.config import init_store
from ai_memory.publish import BEGIN_HEADER, END_MARKER, merge_managed_block, publish_all


class PublishTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.cfg = init_store(self.home / "store", host_name="workstation", home=self.home)
        self.cfg.core_path.write_text("Shared note\n", encoding="utf-8")
        self.first = self.home / ".claude" / "CLAUDE.md"
        self.second = self.home / ".codex" / "AGENTS.md"
        self.first.parent.mkdir()
        self.second.parent.mkdir()
        self.first.write_bytes(b"Local note\n")

    def test_preview_describes_changes_without_writes_or_private_text(self):
        before = set(self.home.rglob("*"))
        count, lines = publish_all(self.cfg, dry_run=True)
        preview = "\n".join(lines)
        self.assertEqual(count, 2)
        for detail in ("insert at top", "create file", "CLAUDE.md", "AGENTS.md", ".orig"):
            self.assertIn(detail, preview)
        for text in ("Local note", "Shared note"):
            self.assertNotIn(text, preview)
        self.assertEqual(self.first.read_bytes(), b"Local note\n")
        self.assertEqual(set(self.home.rglob("*")), before)

        publish_all(self.cfg)
        self.cfg.core_path.write_bytes(b"Updated note")
        self.assertIn("replace block", "\n".join(publish_all(self.cfg, dry_run=True)[1]))

    def test_late_invalid_target_leaves_every_file_untouched(self):
        for invalid in (
            b"<!-- AI-MEMORY:BEGIN",
            b"<!-- AI-MEMORY:END",
            b"<!-- AI-MEMORY:BEGIN <!-- AI-MEMORY:BEGIN -->\n<!-- AI-MEMORY:END -->",
            b"<!-- AI-MEMORY:BEGIN -->\n<!-- AI-MEMORY:END -->\n<!-- AI-MEMORY:BEGIN",
            b"\x80",
        ):
            with self.subTest(invalid=invalid):
                self.second.write_bytes(invalid)
                with self.assertRaisesRegex(ValueError, "AGENTS.md"):
                    publish_all(self.cfg)
                self.assertEqual(self.first.read_bytes(), b"Local note\n")
                self.assertEqual(self.second.read_bytes(), invalid)
                self.assertFalse(list(self.cfg.backups_dir.iterdir()))

    def test_preserves_bom_whitespace_newlines_permissions_and_first_backup(self):
        original = b"\xef\xbb\xbf\r\n  Local note  \r\n\r\n"
        self.first.write_bytes(original)
        self.first.chmod(0o640)
        mode = self.first.stat().st_mode
        publish_all(self.cfg)
        self.assertEqual(self.first.stat().st_mode, mode)
        if os.name == "posix":
            self.assertEqual(self.second.stat().st_mode & 0o077, 0)
        self.cfg.core_path.write_bytes(b"New rule\n")
        publish_all(self.cfg)
        expected = f"\ufeff{BEGIN_HEADER}\r\nNew rule\r\n{END_MARKER}\r\n\r\n"
        self.assertEqual(self.first.read_bytes(), expected.encode() + original[3:])
        self.assertEqual(publish_all(self.cfg)[0], 0)
        backups = list(self.cfg.backups_dir.glob("*CLAUDE.md.orig"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), original)

    def test_existing_block_replacement_preserves_both_sides(self):
        left = "Custom intro\r\n\r\n"
        right = "\n\nCustom footer\t"
        text = left + f"{BEGIN_HEADER}\r\nOld\r\n{END_MARKER}" + right
        self.assertEqual(
            merge_managed_block(text, "New"),
            left + f"{BEGIN_HEADER}\r\nNew\r\n{END_MARKER}" + right,
        )

    def test_explicit_only_skips_defaults_and_profiles(self):
        profile = self.home / ".hermes/profiles/other/SOUL.md"
        profile.parent.mkdir(parents=True)
        profile.write_bytes(b"Private")
        target = self.home / "custom.md"
        original = b"Local\n\n\n"
        target.write_bytes(original)
        self.cfg.data.update(auto_detect_targets=False, targets=[{"path": "~/custom.md", "position": "bottom"}])
        self.assertEqual(publish_all(self.cfg)[0], 1)
        self.assertTrue(target.read_bytes().startswith(original))
        self.assertEqual(profile.read_bytes(), b"Private")
        self.assertEqual(self.first.read_bytes(), b"Local note\n")
        self.assertFalse(self.second.exists())

    def test_misconfigured_destinations_are_actionable(self):
        for path, error in (("~/missing/new.md", "missing target directory"), ("core.md", "store file")):
            with self.subTest(path=path):
                self.cfg.data["targets"] = [{"path": path}]
                with self.assertRaisesRegex(ValueError, error):
                    publish_all(self.cfg)
                self.assertEqual(self.first.read_bytes(), b"Local note\n")
                self.assertFalse(self.second.exists())

    def test_explicit_target_overrides_default_and_backups_remain_distinct(self):
        flat = self.home / ".claude__CLAUDE.md"
        flat.write_bytes(b"Separate note")
        self.cfg.data["targets"] = [
            {"path": "~/.claude/CLAUDE.md", "position": "bottom"},
            {"path": "~/.claude__CLAUDE.md"},
        ]
        self.assertEqual(publish_all(self.cfg)[0], 3)
        self.assertTrue(self.first.read_bytes().startswith(b"Local note\n"))
        backups = {p.read_bytes() for p in self.cfg.backups_dir.glob("*.orig")}
        self.assertEqual(backups, {b"Local note\n", b"Separate note"})

    @unittest.skipUnless(os.name == "posix", "symlinks require special permissions on Windows")
    def test_preserves_links_and_deduplicates_shared_file(self):
        self.second.symlink_to(self.home / "shared.md")
        with self.assertRaisesRegex(ValueError, "broken symlink"):
            publish_all(self.cfg)
        self.first.rename(self.home / "shared.md")
        self.first.symlink_to(self.home / "shared.md")
        self.assertIn("shared.md", "\n".join(publish_all(self.cfg, dry_run=True)[1]))
        self.assertEqual(publish_all(self.cfg)[0], 1)
        self.assertTrue(self.first.is_symlink() and self.second.is_symlink())
        self.assertIn(b"Shared note", self.second.read_bytes())

    def test_late_staging_failure_cleans_temps_and_preserves_originals(self):
        self.second.write_bytes(b"Another note")
        before = set(self.home.rglob("*"))
        with patch("ai_memory.publish.shutil.copymode", side_effect=[None, PermissionError]):
            with self.assertRaises(PermissionError):
                publish_all(self.cfg)
        self.assertEqual(set(self.home.rglob("*")) - {self.cfg.state_dir / "writer.lock"}, before)
        self.assertEqual(self.first.read_bytes(), b"Local note\n")
        self.assertEqual(self.second.read_bytes(), b"Another note")

    def test_edit_during_staging_aborts_before_any_replacement(self):
        def simulate_edit(path, tmp):
            path.write_bytes(b"Concurrent edit")

        with patch("ai_memory.publish.shutil.copymode", side_effect=simulate_edit):
            with self.assertRaisesRegex(ValueError, "changed during publish"):
                publish_all(self.cfg)
        self.assertEqual(self.first.read_bytes(), b"Concurrent edit")
        self.assertFalse(self.second.exists())
        self.assertFalse(list(self.cfg.backups_dir.iterdir()))
