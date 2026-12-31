"""Search must see manual edits without starting a full index or inspecting other stores."""

import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from ai_memory.config import StoreConfig, file_lock
from ai_memory.indexer import (
    cur_set,
    open_db,
    open_ro,
    passage_hash,
    refresh_local_notes,
    store_chunk,
)
from ai_memory.recall import citation, run_recall, show_citation


class RefreshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.cfg = StoreConfig(self.home / "Store [demo]", home=self.home)
        self.note = self.cfg.topics_dir / "plans.md"

    def save(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def refresh(self):
        self.assertIsNone(refresh_local_notes(self.cfg))

    def hits(self, word):
        with closing(open_ro(self.cfg.db_path)) as db:
            rows = db.execute(
                "SELECT id, source, origin, ts, chunks.title, chunks.text FROM chunks "
                "JOIN fts ON fts.rowid=chunks.id WHERE fts MATCH ?", (word,),
            )
            return [citation(cid, row) for cid, *row in rows]

    def test_recall_notices_a_hand_edit_before_show_or_search(self):
        self.save(self.note, "Sail at dawn.")
        rc, output = run_recall(self.cfg, query="dawn", local=True)
        self.assertEqual(rc, 0)
        token, = self.hits("dawn")
        self.assertIn(token, output)
        self.save(self.note, "Sail at dusk.")
        rc, stale = run_recall(self.cfg, show=token, local=True)
        self.assertEqual(rc, 1)
        self.assertIn("missing or has changed", stale)
        self.assertIn("Sail at dusk.", run_recall(self.cfg, query="dusk", local=True)[1])
        self.note.unlink()
        self.assertIn("no matches", run_recall(self.cfg, query="dusk", local=True)[1])

    def test_recall_refuses_busy_show_and_skips_refresh_for_chat_only_queries(self):
        self.save(self.note, "Northerly winds")
        self.refresh()
        token, = self.hits("northerly")
        self.save(self.note, "Southerly winds")
        with file_lock(self.cfg.index_dir / "index.lock"):
            rc, warning = run_recall(self.cfg, show=token, local=True)
            self.assertEqual(rc, 1)
            self.assertIn("busy", warning)
            self.assertNotIn("Northerly", warning)
            self.assertIn("Warning", run_recall(self.cfg, query="winds", local=True)[1])
        with patch("ai_memory.recall.refresh_local_notes", side_effect=AssertionError("unexpected refresh")):
            rc, body = run_recall(self.cfg, query="winds", sources=["codex"], local=True)
            self.assertEqual(rc, 0)
            self.assertIn("no matches", body)

    def test_new_notes_hand_edits_deletion_and_stale_citations(self):
        self.refresh()
        self.assertFalse(self.cfg.root.exists())
        self.save(self.cfg.core_path, "Schedule maintenance.")
        self.refresh()
        core = self.hits("maintenance")
        self.save(self.note, "Board at sunrise.")
        self.refresh()
        before, = self.hits("sunrise")
        original = self.note.stat()
        replacement = self.note.with_suffix(".tmp")
        self.save(replacement, "Board at sundown.")
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        replacement.replace(self.note)
        self.refresh()
        self.assertEqual(self.hits("sunrise"), [])
        after, = self.hits("sundown")
        self.assertEqual(core, self.hits("maintenance"))
        with closing(open_ro(self.cfg.db_path)) as db:
            self.assertEqual(show_citation(db, before)[0], 1)
            self.assertEqual(show_citation(db, after)[0], 0)
        self.note.unlink()
        self.cfg.core_path.unlink()
        self.refresh()
        self.assertEqual(self.hits("maintenance OR sundown"), [])

    def test_replaced_links_are_neither_read_nor_kept(self):
        self.save(self.note, "Barometer")
        self.save(self.cfg.core_path, "Lighthouse")
        self.refresh()
        external = self.home / "other" / "plans.md"
        self.save(external, "Sailboat")
        self.note.unlink()
        self.note.symlink_to(external)
        self.cfg.core_path.unlink()
        self.cfg.core_path.symlink_to(external)
        self.refresh()
        self.assertEqual(self.hits("barometer OR lighthouse OR sailboat"), [])
        self.note.unlink()
        self.save(self.note, "Waterline")
        self.refresh()
        self.cfg.topics_dir.rename(self.home / "moved")
        self.cfg.topics_dir.symlink_to(external.parent, target_is_directory=True)
        self.refresh()
        self.assertEqual(self.hits("waterline OR sailboat"), [])

    def test_only_direct_notes_and_no_external_scans(self):
        self.save(self.note, "Keep harbor lights.")
        self.save(self.cfg.topics_dir / "nested" / "extra.md", "Outside")
        self.save(self.cfg.topics_dir / ".hidden.md", "Outside")
        self.save(self.home / ".codex/memories/MEMORY.md", "Outside")
        self.cfg.data["extra_markdown_globs"] = ["~/**/*.md"]
        with closing(open_db(self.cfg)) as db, db:
            store_chunk(db, "cc:1", "claude", "work", "", "Chat", "Buoy")
            cur_set(db, "md:" + str(self.home / "outside.md"), "external")
        with patch("ai_memory.indexer.glob.glob", side_effect=AssertionError("glob")), \
             patch("ai_memory.indexer.run_embeddings", side_effect=AssertionError("model")), \
             patch("ai_memory.indexer.subprocess.run", side_effect=AssertionError("subprocess")):
            self.refresh()
        self.assertEqual(len(self.hits("buoy")), 1)
        self.assertEqual(len(self.hits("harbor")), 1)
        self.assertEqual(self.hits("outside"), [])
        with closing(open_ro(self.cfg.db_path)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM cursor WHERE val='external'").fetchone(), (1,))

    def test_unchanged_store_skips_writes_file_reads_and_unrelated_cursors(self):
        self.save(self.note, "Keep the fog signal.")
        self.refresh()
        with closing(open_db(self.cfg)) as db, db:
            db.executemany("INSERT INTO cursor VALUES(?, 'old')", (
                (key,) for i in range(5000) for key in (f"off:chat/{i}", f"md:/external/{i}")
            ))
        before = self.cfg.db_path.stat().st_mtime_ns

        def bounded_reader(*args, **kwargs):
            db = open_ro(*args, **kwargs)
            # A full scan of unrelated cursors would need far more instructions.
            db.set_progress_handler(lambda: 1, 2000)
            return db

        with patch("ai_memory.indexer.open_ro", bounded_reader), \
             patch("ai_memory.indexer.open_db", side_effect=AssertionError("unexpected writer")), \
             patch("ai_memory.indexer.file_lock", side_effect=AssertionError("unexpected lock")), \
             patch("ai_memory.indexer.os.fdopen", side_effect=AssertionError("unexpected read")):
            self.refresh()
        self.assertEqual(before, self.cfg.db_path.stat().st_mtime_ns)

    def test_busy_or_read_only_store_preserves_existing_index(self):
        self.save(self.note, "Bayside")
        self.refresh()
        self.save(self.note, "Updated boardwalk")
        for lock in (self.cfg.state_dir / "writer.lock", self.cfg.index_dir / "index.lock"):
            with file_lock(lock):
                self.assertIn("busy", refresh_local_notes(self.cfg))
                self.assertEqual(len(self.hits("bayside")), 1)
        failure = sqlite3.OperationalError("readonly database")
        with patch("ai_memory.indexer._initialize_db", side_effect=failure) as initialize:
            self.assertIn("stale", refresh_local_notes(self.cfg))
        with self.assertRaises(sqlite3.ProgrammingError):
            initialize.call_args.args[0].execute("SELECT 1")  # Failed setup must close the connection.
        self.assertEqual(len(self.hits("bayside")), 1)
        self.refresh()
        self.assertEqual(self.hits("bayside"), [])
        self.assertEqual(len(self.hits("boardwalk")), 1)

    def test_standalone_read_only_snapshot_without_wal_sidecars(self):
        self.save(self.note, "Twilight")
        self.refresh()
        with closing(open_db(self.cfg)) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        for sidecar in self.cfg.index_dir.glob("recall.db-*"):
            sidecar.rename(self.home / sidecar.name)
        self.cfg.db_path.chmod(0o400)
        self.cfg.index_dir.chmod(0o500)
        try:
            self.refresh()
            self.assertIn("Twilight", run_recall(self.cfg, query="twilight", local=True)[1])
            if not os.access(self.cfg.index_dir, os.W_OK):
                self.assertEqual(list(self.cfg.index_dir.glob("recall.db-*")), [])
                self.save(self.note, "Moonlit ferry")
                self.assertIn("stale", run_recall(self.cfg, query="twilight", local=True)[1])
        finally:
            self.cfg.index_dir.chmod(0o700)
            self.cfg.db_path.chmod(0o600)

    def test_transcript_only_legacy_database_is_left_alone(self):
        self.cfg.index_dir.mkdir(parents=True)
        with closing(sqlite3.connect(self.cfg.db_path)) as db:
            db.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, text TEXT)")
        with patch("ai_memory.indexer.open_db", side_effect=AssertionError("schema migration")):
            self.refresh()
        self.assertFalse(self.cfg.state_dir.exists())

    def test_old_markdown_signature_and_forget_list(self):
        self.save(self.note, "Moonrise")
        self.save(self.cfg.state_dir / "forgotten.sha256", passage_hash("Moonrise") + "\n")
        with closing(open_db(self.cfg)) as db, db:
            cur_set(db, "md:" + str(self.note), "legacy")
        self.refresh()
        self.assertEqual(self.hits("moonrise"), [])
        self.save(self.note, "Fog warning")
        self.refresh()
        self.assertEqual(len(self.hits("warning")), 1)

    def test_linked_index_is_rejected_before_writing(self):
        self.cfg.root.mkdir()
        other = self.home / "other"
        other.mkdir()
        self.cfg.index_dir.symlink_to(other, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "unlinked"):
            self.refresh()
        self.assertEqual(list(other.iterdir()), [])
