"""Corrections stay local to one note and keep a restorable prior version."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_memory.config import init_store
from ai_memory.history import list_history, restore, write_version
from ai_memory.notes import remember
from ai_memory.recall import run_recall
from ai_memory.updates import setting_key


class NoteUpdateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name).resolve()
        self.cfg = init_store(home / "store", home=home, store_only=True)
        self.notes = self.cfg.topics_dir / "notes.md"
        self.old = "Use 14 days for invoice retention."
        self.new = "Use 30 days for invoice retention."

    def recall(self, query):
        rc, output = run_recall(self.cfg, query=query, local=True, mode="fast")
        self.assertEqual(rc, 0)
        return output

    def test_automatic_correction_refreshes_search_and_preserves_other_notes(self):
        remember(self.cfg, self.old)
        remember(self.cfg, "Keep the purple lighthouse icon.")
        before = self.notes.read_bytes()
        token = self.recall("lighthouse").split()[1]
        result = remember(self.cfg, self.new, command="ai-memory --project coast")
        self.assertIn("14 days → 30 days", result)
        self.assertIn("ai-memory --project coast undo --target topics/notes.md", result)
        self.assertEqual(self.notes.read_text().count("invoice retention"), 1)
        self.assertNotIn(self.old, self.notes.read_text())
        self.assertIn(self.new, self.recall("invoice retention"))
        self.assertNotIn(self.old, self.recall("invoice retention"))
        self.assertEqual(run_recall(self.cfg, show=token, local=True)[0], 0)
        self.assertIn("Already saved", remember(self.cfg, self.new))
        self.assertIn("Already saved", remember(self.cfg, self.new.removesuffix(".")))
        self.assertEqual(len(list_history(self.cfg)), 3)
        self.assertEqual(list_history(self.cfg)[0]["action"], "update")
        restore(self.cfg, target="topics/notes.md")
        self.assertEqual(self.notes.read_bytes(), before)
        self.assertIn(self.old, self.recall("invoice retention"))
        self.assertNotIn(self.new, self.recall("invoice retention"))

    def test_only_clear_duration_templates_match(self):
        for old, new in [
            (self.old, self.new),
            ("Keep logs for 1 day.", "Keep logs for 7 days"),
            ("Set the request timeout to 5 seconds.", "Set the request timeout to 10 seconds."),
            ("Cache TTL is 5 minutes.", "Cache TTL is 45 minutes."),
        ]:
            with self.subTest(old=old):
                self.assertIsNotNone(setting_key(old))
                self.assertEqual(setting_key("- " + old), setting_key(new))
        for other in ("Use 14 weeks for invoice retention.", "Use 14 days for export retention."):
            self.assertNotEqual(setting_key(self.old), setting_key(other))
        for fact in (
            "Review on March 14.", "Review on 2026-03-14.", "The ticket ID is 14.",
            "Use 14 days for Alex retention.", "Keep Maya for 14 days.", "Keep january logs for 14 days.",
            "Keep 3 backups for 14 days.", "Keep two backups for 14 days.",
            "Keep logs and exports for 14 days.", "Keep reports for 14 days or 3 weeks.",
            "Keep logs for 14.5 days.", "Use 14 days for annual leave.", "Flight 14 is ready.",
        ):
            with self.subTest(fact=fact):
                self.assertIsNone(setting_key(fact))

    def test_unrelated_values_and_units_remain_independent(self):
        notes = [self.old, "Use 3 weeks for invoice retention.", "Use 7 days for export retention.",
                 "Flight 14 is ready.", "Flight 30 is ready.", "Meet on May 3.", "Meet on May 5."]
        for text in notes:
            remember(self.cfg, text)
        self.assertEqual([line[2:] for line in self.notes.read_text().splitlines() if line.startswith("- ")], notes)

    def test_core_requires_explicit_intent_and_never_updates_private_notes(self):
        remember(self.cfg, self.old, core=True)
        remember(self.cfg, self.old)
        before = self.cfg.core_path.read_bytes()
        with self.assertRaisesRegex(ValueError, "--replaces"):
            remember(self.cfg, self.new, core=True)
        self.assertEqual(self.cfg.core_path.read_bytes(), before)
        remember(self.cfg, self.new, core=True, replaces=self.old)
        self.assertIn(self.new, self.cfg.core_path.read_text())
        self.assertNotIn(self.old, self.cfg.core_path.read_text())
        self.assertIn(self.old, self.notes.read_text())
        self.cfg.data["max_core_chars"] = len(self.cfg.core_path.read_text())
        with self.assertRaisesRegex(ValueError, "budget"):
            remember(self.cfg, self.new + " Until further notice.", core=True, replaces=self.new)
        restore(self.cfg, target="core.md")
        self.assertEqual(self.cfg.core_path.read_bytes(), before)

    def test_manual_markdown_requires_exact_replacement_and_keeps_formatting(self):
        original = ("\ufeff# Decisions\r\n- " + self.old + "\r\n- Keep this line.").encode()
        self.notes.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "--replaces"):
            remember(self.cfg, self.new)
        remember(self.cfg, "Archive after review.", replaces=self.old)
        self.assertEqual(self.notes.read_bytes(), original.replace(self.old.encode(), b"Archive after review."))
        with self.assertRaisesRegex(ValueError, "not found"):
            remember(self.cfg, self.new, replaces=self.old)
        self.assertEqual(len(list_history(self.cfg)), 1)

    def test_ambiguity_duplicates_and_invalid_updates_leave_no_edits(self):
        other = "Use 21 days for invoice retention."
        original = f"- {self.old}\n- {other}\n- Repeated\n- Repeated\n"
        self.notes.write_text(original, encoding="utf-8")
        for text, replaces in (
            (self.new, None), ("Change", "Repeated"), (other, self.old), ("X", ""),
            ("first\nsecond", self.old), ("api_key=example", self.old), ("X", "first\nsecond"),
        ):
            with self.subTest(text=text, replaces=replaces), self.assertRaises(ValueError):
                remember(self.cfg, text, replaces=replaces)
        self.assertEqual(self.notes.read_text(), original)
        self.assertEqual(list_history(self.cfg), [])
        remember(self.cfg, self.new, replaces=self.old)
        self.assertEqual(self.notes.read_text(), original.replace(self.old, self.new))

    def test_concurrent_edit_is_never_overwritten(self):
        remember(self.cfg, self.old)

        def external_edit(*args, **kwargs):
            self.notes.write_text("Written by another editor.\n", encoding="utf-8")
            write_version(*args, **kwargs)

        with (
            patch("ai_memory.notes.write_version", side_effect=external_edit),
            self.assertRaisesRegex(ValueError, "changed"),
        ):
            remember(self.cfg, self.new)
        self.assertEqual(self.notes.read_text(), "Written by another editor.\n")
        self.assertEqual(len(list_history(self.cfg)), 1)
