"""Ranked keyword retrieval on small, fictional conversations."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_memory.config import StoreConfig
from ai_memory.indexer import open_db, store_chunk
from ai_memory.recall import run_recall, search_db


class RankedRetrievalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.cfg = StoreConfig(root / "store", home=root, data={"index_mode": "auto", "enable_qmd": True})
        self.db = open_db(self.cfg)
        self.addCleanup(self.db.close)

    def add(self, title, text, turn, session="meeting", source="codex", date="2026-05-10"):
        ref = f"{source}/{session}/{turn}"
        store_chunk(self.db, ref, source, "example", date, title, text, session, turn)

    def results(self, query, **kwargs):
        rows, _, label = search_db(self.db, self.cfg, query, mode="ranked", **kwargs)
        self.assertEqual(label, "ranked keyword")
        return [row[4] for _, row in rows]

    def test_answer_can_omit_the_question_words(self):
        self.add("Sky", "Which color did you choose for the prototype?", 1)
        self.add("Robin", "Sea green.", 2)
        self.add("Robin", "Orange.", 3, session="unrelated")
        query = "What color did Robin choose for the prototype?"
        hits = self.results(query)
        self.assertEqual(hits[0], "Sea green.")
        self.assertNotIn("Orange.", hits)
        self.assertNotIn("Sea green.", self.results("prototype"))

    def test_irregular_verb_and_speaker_attribution(self):
        self.add("Morgan", "I bought a telescope.", 1, session="weekend")
        self.add("Taylor", "Morgan, where do you buy supplies?", 2)
        self.add("Morgan", "I finished a report.", 1, session="office")
        hits = self.results("What did Morgan buy?")
        self.assertEqual(hits[0], "I bought a telescope.")
        self.assertNotIn("I finished a report.", hits)

    def test_neighbors_respect_source_date_automation_and_requested_limit(self):
        self.add("Sky", "Where should we deploy the firmware?", 5)
        self.add("Robin", "Yesterday.", 4, date="2025-01-01")
        self.add("Robin", "Out of scope.", 6, source="claude")
        self.add("Robin", "Background task.", 7)
        self.db.execute("UPDATE chunks SET author='automated' WHERE turn=7")
        hits = self.results("Where should we deploy the firmware?", sources=["codex"], since="2026-01-01")
        self.assertEqual(hits, ["Where should we deploy the firmware?"])
        self.assertEqual(self.results("firmware", k=0), [])
        self.assertEqual(self.results("?!"), [])
        self.assertEqual(self.results("unmatched"), [])

    def test_memory_priority_deduplication_and_literal_search(self):
        self.add("Decision", "Review the backup job", 1, source="memory", session=None)
        self.add("User", "Deploy backup job", 2)
        self.add("Assistant", "Deploy  backup job", 3)
        self.assertEqual(self.results("backup job", memory_first=True, k=1), ["Review the backup job"])
        self.assertEqual(len(self.results("backup job", sources=["codex"])), 1)
        self.add("User", "The build went smoothly.", 4)
        self.add("Assistant", "Go module paths changed.", 5)
        self.assertEqual(self.results("go"), ["Go module paths changed."])

    def test_ranked_never_requires_remote_models_or_ssh(self):
        self.add("Ada", "The testbed uses a local cache.", 1)
        self.db.commit()
        self.cfg.data["remote"] = {"host": "example.invalid"}
        with (
            patch("ai_memory.recall._qmd_hits") as qmd,
            patch("ai_memory.recall._vector_hits") as vectors,
            patch("ai_memory.recall.try_remote_recall") as remote,
        ):
            rc, body = run_recall(self.cfg, query="cache", mode="ranked", raw_argv=["cache"])
        self.assertEqual(rc, 0)
        self.assertIn("ranked keyword search", body)
        self.assertIn("local cache", body)
        for backend in (qmd, vectors, remote):
            backend.assert_not_called()
