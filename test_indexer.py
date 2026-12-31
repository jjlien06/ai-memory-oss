"""Regression tests for incremental indexing. All sources live under temporary homes."""

import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_memory.config import StoreConfig
from ai_memory.indexer import (
    MAX_PIECE,
    MAX_PIECES,
    add_message,
    cur_set,
    index_markdown_file,
    open_db,
    rebuild_source,
    run_embeddings,
    split_pieces,
    src_markdown,
    store_chunk,
)


class MarkdownIndexTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name).resolve()
        self.cfg = StoreConfig(home / "store", home=home)
        self.cfg.topics_dir.mkdir(parents=True)
        self.db = open_db(self.cfg)
        self.addCleanup(self.db.close)
        self.note = self.cfg.topics_dir / "decisions.md"

    def scan(self):
        with self.db:
            return src_markdown(self.db, self.cfg)

    def hits(self, term):
        return self.db.execute(
            "SELECT id, chunks.text FROM chunks JOIN fts ON chunks.id=fts.rowid WHERE fts MATCH ?",
            (term,),
        ).fetchall()

    def test_preserves_short_notes_sentence_spacing_and_long_sections(self):
        short = "Use SQLite.  Ship Friday."
        long = "northbound " * 700 + "destination"
        self.note.write_text(short + "\n## Route\n" + long, encoding="utf-8")
        self.assertGreater(self.scan(), MAX_PIECES + 1)
        self.assertEqual(self.hits("Friday"), [(1, short)])
        self.assertEqual(len(self.hits("destination")), 1)
        rows = self.db.execute("SELECT text FROM chunks WHERE id>1 ORDER BY id").fetchall()
        self.assertEqual(" ".join(row[0] for row in rows), "## Route\n" + long)
        self.assertTrue(all(len(row[0]) <= MAX_PIECE for row in rows))

    def test_legacy_cursor_recovers_missing_pieces_and_keeps_unchanged_citations(self):
        old = "Remember to publish the schedule before the first departure."
        self.note.write_text(old + "\n## Plan\nUse sonar.", encoding="utf-8")
        key = f"md:{self.note}"
        cur_set(self.db, key, hashlib.sha256(self.note.read_bytes()).hexdigest())
        store_chunk(self.db, key + "#0", "memory", self.cfg.tilde(self.note), "2025", "legacy", old)
        self.assertEqual(self.scan(), 1)
        self.assertEqual(self.hits("sonar"), [(2, "## Plan\nUse sonar.")])
        self.assertEqual(self.db.execute("SELECT id, ts FROM chunks WHERE id=1").fetchone(), (1, "2025"))
        self.assertEqual(self.scan(), 0)

    def test_no_reread_for_unchanged_files_and_overlapping_patterns(self):
        self.cfg.data["extra_markdown_globs"] = ["topics/*.md", "**/decisions.md"]
        self.note.write_text("Sail at dawn.", encoding="utf-8")
        self.assertEqual(self.scan(), 1)
        with patch.object(Path, "read_text", side_effect=AssertionError("unexpected read")):
            self.assertEqual(self.scan(), 0)
        rebuild_source(self.db, self.cfg, "memory")
        with patch.object(Path, "read_text", return_value="Sail at dawn.") as read:
            self.assertEqual(self.scan(), 0)
            read.assert_called_once()

    def test_replacement_and_deletion_clear_old_fts_and_embeddings(self):
        self.note.write_text("Keep this.\n## Color\nBlue", encoding="utf-8")
        self.assertEqual(self.scan(), 2)
        self.db.execute("INSERT INTO emb SELECT id, X'FF' FROM chunks")
        self.db.execute("DELETE FROM qmd_dirty")
        previous = self.note.stat()
        replacement = self.note.with_suffix(".tmp")
        replacement.write_text("Keep this.\n## Color\nGray", encoding="utf-8")
        os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        replacement.replace(self.note)
        self.assertEqual(self.scan(), 1)
        self.assertEqual(self.hits("keep"), [(1, "Keep this.")])
        self.assertEqual(self.hits("blue"), [])
        self.assertEqual(self.hits("gray"), [(3, "## Color\nGray")])
        self.assertEqual(self.db.execute("SELECT id FROM emb").fetchall(), [(1,)])
        self.assertEqual(self.db.execute("SELECT id FROM qmd_dirty ORDER BY id").fetchall(), [(2,), (3,)])

        self.note.unlink()
        self.scan()
        self.assertEqual(self.hits("gray"), [])
        self.assertEqual(self.db.execute("SELECT id FROM emb").fetchall(), [])
        self.assertEqual(self.db.execute("SELECT id FROM chunks").fetchall(), [])
        self.note.write_text("Green", encoding="utf-8")
        self.assertEqual(self.scan(), 1)
        self.assertEqual(self.hits("green"), [(4, "Green")])

    def test_single_note_refresh_does_not_scan_other_sources(self):
        self.note.write_text("Navigation", encoding="utf-8")
        self.cfg.core_path.write_text("Maintenance", encoding="utf-8")
        with self.db:
            self.assertEqual(index_markdown_file(self.db, self.cfg, self.note), 1)
        self.assertEqual(self.hits("navigation"), [(1, "Navigation")])
        self.assertEqual(self.hits("maintenance"), [])
        self.assertEqual(self.scan(), 1)
        self.assertEqual(self.hits("navigation"), [(1, "Navigation")])

    def test_chat_limit_and_short_human_turns(self):
        text = "x" * (MAX_PIECE * MAX_PIECES + 12)
        self.assertEqual(split_pieces(text), ["x" * MAX_PIECE] * MAX_PIECES)
        self.assertEqual("".join(split_pieces(text, limit=None)), text)
        self.assertEqual(add_message(self.db, "c", "claude", "", "", "Claude · user", "Use UTC."), 1)
        self.assertEqual(add_message(self.db, "d", "claude", "", "", "Claude · assistant", "OK."), 0)
        self.assertEqual(add_message(self.db, "e", "claude", "", "", "Claude · assistant", text), MAX_PIECES)


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name).resolve()
        self.cfg = StoreConfig(home / "store", home=home)
        self.db = open_db(self.cfg)
        self.addCleanup(self.db.close)
        exporter = patch("ai_memory.indexer.export_matrix")
        self.export = exporter.start()
        self.addCleanup(exporter.stop)

    def fill(self, count):
        with self.db:
            for i in range(count):
                store_chunk(self.db, str(i), "claude", "sample", "", "Title", str(i))

    def test_batches_cover_each_missing_row_once_and_resume_after_failure(self):
        self.fill(131)
        self.db.execute("INSERT INTO emb VALUES(65, X'00000000')")
        with patch("ai_memory.indexer.embed_texts", side_effect=[[[1.0, 2.0]] * 64, OSError("offline")]):
            self.assertEqual(run_embeddings(self.db, self.cfg), (64, 66, "offline"))
        with patch("ai_memory.indexer.embed_texts", side_effect=[[[1.0, 2.0]] * 64, [[1.0, 2.0]] * 2]) as embed:
            self.assertEqual(run_embeddings(self.db, self.cfg), (66, 0, None))
            self.assertEqual(run_embeddings(self.db, self.cfg), (0, 0, None))
            self.assertEqual(embed.call_count, 2)
        self.assertEqual(self.export.call_count, 2)
        self.assertEqual(self.db.execute("SELECT count(*) FROM emb").fetchone(), (131,))

    def test_invalid_response_stops_after_one_request_without_partial_writes(self):
        self.fill(2)
        for bad in ([], [[1]], [[1], []], [[1], [1, 2]], [[1], [float("nan")]], [[1], [0]]):
            with self.subTest(response=bad), patch("ai_memory.indexer.embed_texts", side_effect=[bad]) as embed:
                done, left, err = run_embeddings(self.db, self.cfg)
                self.assertEqual((done, left), (0, 2))
                self.assertTrue(err)
                embed.assert_called_once()
        self.export.assert_not_called()


if __name__ == "__main__":
    unittest.main()
