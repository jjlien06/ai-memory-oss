"""Forget always previews against a temporary, fictional memory store."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from ai_memory.config import init_store
from ai_memory.forget import PreviewChanged, forget, run_forget
from ai_memory.history import list_history, matching_history
from ai_memory.indexer import forgotten_path, import_chunks, open_db, open_ro, run_index, store_chunk
from ai_memory.notes import remember
from ai_memory.recall import search_db, show_citation


class ForgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.cfg = init_store(self.home / "store", home=self.home, user_name="Alex")
        self.phrase = "Orchid beacon"
        self.text = "Keep the Orchid beacon schedule private on the test ferry."

    def preview(self):
        return forget(self.cfg, self.phrase)

    def apply(self, preview):
        return forget(self.cfg, self.phrase, confirm=preview["version"])

    def test_no_mutation_before_confirmation_and_recheck_on_change(self):
        self.cfg.core_path.write_text(self.text + "\n", encoding="utf-8")
        plan = self.preview()
        self.assertEqual(plan["counts"], {"lines": 1, "chunks": 0, "history": 0})
        self.assertFalse(self.cfg.db_path.exists())
        self.assertFalse(forgotten_path(self.cfg).exists())
        self.assertEqual(self.cfg.core_path.read_text(), self.text + "\n")
        with self.assertRaises(PreviewChanged):
            self.apply({"version": "incorrect"})
        updated = self.text + "\nEdited elsewhere.\n"
        self.cfg.core_path.write_text(updated, encoding="utf-8")
        with self.assertRaises(PreviewChanged):
            self.apply(plan)
        self.assertEqual(self.cfg.core_path.read_text(), updated)
        self.apply(self.preview())
        self.assertEqual(self.cfg.core_path.read_text(), "Edited elsewhere.\n")

    def test_selective_history_purge_and_markdown_preservation(self):
        remember(self.cfg, "Protect the seagull habitat.")
        keep = list_history(self.cfg)[0]["id"]
        remember(self.cfg, self.text)
        remember(self.cfg, "Check departure times in UTC.")
        topic = self.cfg.topics_dir / "Fleet notes.md"
        topic.write_bytes(b"\xef\xbb\xbf# Fleet\r\nORCHID BEACON\r\nKeep the hull inspection.\r\n")
        self.assertEqual(run_index(self.cfg, no_embed=True)[0], 0)
        plan = self.preview()
        self.assertEqual(plan["counts"]["lines"], 2)
        self.assertEqual(plan["counts"]["history"], 2)
        self.apply(plan)
        self.assertEqual(topic.read_bytes(), b"\xef\xbb\xbf# Fleet\r\nKeep the hull inspection.\r\n")
        notes = (self.cfg.topics_dir / "notes.md").read_text()
        self.assertIn("seagull", notes)
        self.assertIn("departure times", notes)
        self.assertNotIn("Orchid", notes)
        self.assertEqual(matching_history(self.cfg, self.phrase), [])
        self.assertEqual([v["id"] for v in list_history(self.cfg)], [keep])
        self.assertEqual(self.preview()["changed"], 0)
        with closing(open_ro(self.cfg.db_path)) as db:
            self.assertTrue(search_db(db, self.cfg, "hull")[0])
            self.assertEqual(search_db(db, self.cfg, "Orchid")[0], [])

    def test_all_passages_removed_from_fts_vectors_and_exported_files(self):
        with closing(open_db(self.cfg)) as db, db:
            for i in range(131):
                text = f"{self.text} Message {i}." if i else "Keep harbor schedules."
                store_chunk(db, str(i), "codex", "app", "2026", "User", text)
            db.execute("INSERT INTO emb SELECT id, X'0000' FROM chunks")
        directory = self.cfg.index_dir / "qmd-docs"
        directory.mkdir()
        for cid in (1, 2):
            (directory / f"c{cid}.md").write_text(str(cid))
        for name in ("emb.npy", "ids.npy"):
            (self.cfg.index_dir / name).write_bytes(b"stale")
        plan = self.preview()
        self.assertEqual(plan["counts"]["chunks"], 130)
        self.assertLessEqual(len(plan["examples"]), 4)
        self.apply(plan)
        with closing(open_ro(self.cfg.db_path)) as db:
            self.assertEqual(db.execute("SELECT id FROM chunks").fetchall(), [(1,)])
            self.assertEqual(db.execute("SELECT id FROM emb").fetchall(), [(1,)])
            self.assertEqual(db.execute("SELECT rowid FROM fts WHERE fts MATCH 'orchid'").fetchall(), [])
            self.assertEqual(db.execute("SELECT rowid FROM fts WHERE fts MATCH 'harbor'").fetchall(), [(1,)])
            self.assertEqual(show_citation(db, "#2")[0], 1)
        self.assertFalse((directory / "c2.md").exists())
        self.assertTrue((directory / "c1.md").exists())
        self.assertFalse((self.cfg.index_dir / "emb.npy").exists())
        self.assertFalse((self.cfg.index_dir / "ids.npy").exists())
        hashes = forgotten_path(self.cfg).read_text()
        self.assertNotIn("Orchid", hashes)
        self.assertEqual(len(hashes.splitlines()), 130)

    def test_external_logs_unchanged_and_exact_replays_suppressed(self):
        sessions = self.home / ".codex" / "sessions"
        sessions.mkdir(parents=True)
        transcript = sessions / "sample.jsonl"
        payload = {"type": "message", "role": "user", "content": [{"text": self.text}]}
        before = json.dumps({"type": "response_item", "ordinal": 1, "payload": payload}) + "\n"
        transcript.write_text(before, encoding="utf-8")
        self.assertEqual(run_index(self.cfg, no_embed=True)[0], 0)
        plan = self.preview()
        self.assertEqual(plan["counts"]["chunks"], 1)
        self.apply(plan)
        self.assertEqual(transcript.read_text(), before)
        for recreate in (False, True):
            if recreate:
                self.cfg.db_path.unlink()
            self.assertEqual(run_index(self.cfg, rebuild="codex", no_embed=True)[0], 0)
            self.assertEqual(self.preview()["changed"], 0)
        with closing(open_db(self.cfg)) as db:
            duplicate = {"ref": "copy", "source": "codex", "text": self.text}
            self.assertEqual(import_chunks(db, [json.dumps(duplicate)]), (0, 1))
            duplicate["text"] += " This is new context."
            self.assertEqual(import_chunks(db, [json.dumps(duplicate)]), (1, 1))

    def test_matching_is_literal_and_preview_cli_is_actionable(self):
        self.cfg.core_path.write_text("Dock #5.1\nDock #5x1\n", encoding="utf-8")
        rc, preview = run_forget(self.cfg, "#5.1")
        self.assertEqual(rc, 0)
        token = preview[-1].split("--confirm ")[1]
        self.assertEqual(run_forget(self.cfg, "#5.1", confirm=token)[0], 0)
        self.assertEqual(self.cfg.core_path.read_text(), "Dock #5x1\n")
        self.assertEqual(run_forget(self.cfg, "#5.1", confirm=token)[0], 1)
        self.assertEqual(run_forget(self.cfg, "   ")[0], 1)
