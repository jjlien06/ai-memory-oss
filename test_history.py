"""Managed file history, undo and selective erasure in private temporary stores."""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from ai_memory.config import fcntl, file_lock, init_store
from ai_memory.history import (
    format_history, list_history, matching_history, purge_matching_history, restore, write_version,
)
from ai_memory.indexer import open_db, store_chunk
from ai_memory.notes import remember
from ai_memory.recall import run_recall
from ai_memory.review import apply_direct_edit, apply_proposal_items


class HistoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name).resolve()
        self.cfg = init_store(home / "store", host_name="laptop", home=home, store_only=True)
        self.notes = self.cfg.topics_dir / "notes.md"

    def test_first_note_undo_and_redo_refresh_the_index(self):
        self.assertEqual(list_history(self.cfg), [])
        self.assertFalse((self.cfg.state_dir / "history.sqlite3").exists())
        remember(self.cfg, "Use amber markers")
        saved = self.notes.read_bytes()
        remember(self.cfg, "Use amber markers")
        [entry] = list_history(self.cfg)
        self.assertIn("amber markers", entry["preview"])
        self.assertTrue(entry["can_restore"])
        self.assertIn(entry["id"], format_history(self.cfg))
        restore(self.cfg)
        self.assertFalse(self.notes.exists())
        self.assertIn("no matches", run_recall(self.cfg, query="amber")[1])
        undo, original = list_history(self.cfg)
        self.assertFalse(original["can_restore"])
        self.assertEqual(undo["action"], "undo")
        restore(self.cfg, undo["id"], version=undo["version"])
        self.assertEqual(self.notes.read_bytes(), saved)
        self.assertIn("amber markers", run_recall(self.cfg, query="amber")[1])

    def test_repeated_undo_walks_backward_and_respects_file_scope(self):
        before = self.cfg.core_path.read_bytes()
        remember(self.cfg, "First departure")
        remember(self.cfg, "Check the weather", core=True)
        remember(self.cfg, "Last departure")
        restore(self.cfg, target="topics/notes.md")
        self.assertNotIn(b"Last departure", self.notes.read_bytes())
        self.assertIn(b"weather", self.cfg.core_path.read_bytes())
        restore(self.cfg)
        self.assertEqual(self.cfg.core_path.read_bytes(), before)
        restore(self.cfg)
        self.assertFalse(self.notes.exists())
        with self.assertRaisesRegex(ValueError, "No matching"):
            restore(self.cfg)

    def test_restore_older_version_is_itself_undoable(self):
        remember(self.cfg, "Yellow boat")
        before = self.notes.read_bytes()
        remember(self.cfg, "Blue boat")
        entry = list_history(self.cfg)[0]
        remember(self.cfg, "Red boat")
        after = self.notes.read_bytes()
        with self.assertRaisesRegex(ValueError, "changed"):
            restore(self.cfg, entry["id"], version=entry["version"])
        restore(self.cfg, entry["id"])
        self.assertEqual(self.notes.read_bytes(), before)
        restore(self.cfg)
        self.assertEqual(self.notes.read_bytes(), after)

    def test_external_edit_blocks_both_undo_and_restore(self):
        remember(self.cfg, "Favorite harbor")
        self.notes.write_bytes(b"Hand edited")
        [entry] = list_history(self.cfg)
        self.assertFalse(entry["can_restore"])
        for key in (None, entry["id"]):
            with self.assertRaisesRegex(ValueError, "changed"):
                restore(self.cfg, key)
        self.assertEqual(self.notes.read_bytes(), b"Hand edited")
        self.assertEqual(len(list_history(self.cfg)), 1)

    def test_direct_review_and_grouped_proposals_create_one_snapshot_per_file(self):
        before = self.cfg.core_path.read_bytes()
        with closing(open_db(self.cfg)) as db, db:
            store_chunk(db, "A42", "claude", "", "", "", "Use UTC for ferry departures.")
        edit = dict(target="core.md", op="ADD", new="Use UTC for ferry departures.", cites=["A42"])
        self.assertEqual(apply_direct_edit(self.cfg, **edit)[0], 0)
        self.assertEqual(list_history(self.cfg), [])
        self.assertEqual(apply_direct_edit(self.cfg, **edit, approved=True)[0], 0)
        proposal = self.cfg.proposals_dir / "batch.md"
        proposal.write_text(
            "status: pending\n"
            '1. **ADD** · target: core.md · "Use bright markers." — why: convention\n'
            "> Use bright markers.\n"
            '2. **ADD** · target: core.md · "Avoid changing private files." — why: preference\n'
            "> Avoid changing private files.\n", encoding="utf-8",
        )
        rc, lines = apply_proposal_items(self.cfg, proposal, approve_all=True)
        self.assertEqual(rc, 0, lines)
        self.assertEqual([r["action"] for r in list_history(self.cfg)], ["review", "review"])
        restore(self.cfg)
        self.assertEqual(self.cfg.core_path.read_bytes(), before + b"Use UTC for ferry departures.\n")
        restore(self.cfg)
        self.assertEqual(self.cfg.core_path.read_bytes(), before)

    def test_private_bounded_history_and_redacted_previews(self):
        with patch("ai_memory.history.MAX_VERSIONS", 2):
            remember(self.cfg, "Preserve this", core=True)
            for i in range(4):
                remember(self.cfg, f"Departure number {i}")
        self.assertEqual(len(list_history(self.cfg, target="topics/notes.md")), 2)
        self.assertEqual(len(list_history(self.cfg)), 3)
        if os.name == "posix":
            self.assertEqual((self.cfg.state_dir / "history.sqlite3").stat().st_mode & 0o077, 0)
        old = b"\xef\xbb\xbfPlaceholder\r\ntoken=fictional-test-value\r\n"
        self.notes.write_bytes(old)
        with file_lock(self.cfg.state_dir / "writer.lock"):
            write_version(self.cfg, self.notes, "Updated note", action="dashboard")
        self.assertNotIn("fictional-test-value", format_history(self.cfg))
        restore(self.cfg)
        self.assertEqual(self.notes.read_bytes(), old)

    def test_forget_purges_matching_snapshots_and_change_previews_only(self):
        remember(self.cfg, "Keep this note")
        earlier = list_history(self.cfg)[0]
        remember(self.cfg, "Secretariat was a racehorse")
        remember(self.cfg, "Ships have anchors")
        with file_lock(self.cfg.state_dir / "writer.lock"):
            write_version(self.cfg, self.notes, "Ships have anchors", action="dashboard")
            self.assertEqual(len(matching_history(self.cfg, "SECRETARIAT")), 3)
            self.assertEqual(purge_matching_history(self.cfg, "secretariat"), 3)
        self.assertEqual(matching_history(self.cfg, "secretariat"), [])
        self.assertEqual([row["id"] for row in list_history(self.cfg)], [earlier["id"]])
        with self.assertRaises(ValueError):
            purge_matching_history(self.cfg, "")

    def test_failed_write_rolls_back_snapshot(self):
        with patch("ai_memory.history.atomic_write", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                remember(self.cfg, "Testing a failed write")
        self.assertFalse(self.notes.exists())
        self.assertEqual(list_history(self.cfg), [])

    def test_damaged_history_cannot_be_restored_or_silently_ignored_during_forget(self):
        remember(self.cfg, "Amber markers")
        saved = self.notes.read_bytes()
        with closing(sqlite3.connect(self.cfg.state_dir / "history.sqlite3")) as db, db:
            db.execute("UPDATE versions SET prior=X'00'")
        with self.assertRaisesRegex(ValueError, "Damaged"):
            restore(self.cfg)
        with self.assertRaisesRegex(ValueError, "Damaged"):
            matching_history(self.cfg, "unrelated")
        self.assertEqual(self.notes.read_bytes(), saved)

    @unittest.skipUnless(os.name == "posix", "symlinks require special permissions on Windows")
    def test_restore_refuses_a_newly_linked_destination(self):
        remember(self.cfg, "Still local")
        moved = self.cfg.home / "outside.md"
        self.notes.rename(moved)
        self.notes.symlink_to(moved)
        with self.assertRaisesRegex(ValueError, "unlinked"):
            restore(self.cfg)
        self.assertTrue(self.notes.is_symlink())
        self.assertIn(b"Still local", moved.read_bytes())

    @unittest.skipIf(fcntl is None, "requires file locking")
    def test_busy_search_index_leaves_undo_available(self):
        remember(self.cfg, "Keep until indexing finishes")
        with file_lock(self.cfg.index_dir / "index.lock"), self.assertRaisesRegex(ValueError, "busy"):
            restore(self.cfg)
        self.assertTrue(self.notes.exists())
        restore(self.cfg)
        self.assertFalse(self.notes.exists())

    def test_foreign_target_and_invalid_snapshot_id_are_rejected(self):
        remember(self.cfg, "Local text")
        key = list_history(self.cfg)[0]["id"]
        with self.assertRaises(ValueError):
            restore(self.cfg, key, target="core.md")
        with self.assertRaises(ValueError):
            restore(self.cfg, "../core.md")
        with self.assertRaises(ValueError):
            list_history(self.cfg, target="topics/../core.md")
        self.assertTrue(self.notes.is_file())
