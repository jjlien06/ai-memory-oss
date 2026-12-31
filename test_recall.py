"""Offline search regression tests using fictional transcript snippets."""

from __future__ import annotations

import heapq
import shlex
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_memory.config import StoreConfig
from ai_memory.indexer import export_matrix, open_db, store_chunk
from ai_memory.recall import format_hits, search_db, show_citation


class RecallTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name).resolve()
        self.cfg = StoreConfig(root=home / "store", home=home, data={"index_mode": "keyword"})
        self.db = open_db(self.cfg)
        self.addCleanup(self.db.close)

    def add(self, text, source="codex", ts="2026-04-01"):
        ref = f"row-{self.db.total_changes}"
        store_chunk(self.db, ref, source, "fixture", ts, "Notes", text)
        return self.db.execute("SELECT id FROM chunks WHERE ref=?", (ref,)).fetchone()[0]

    def test_keyword_skips_models_even_on_previously_embedded_index(self):
        cid = self.add("weather sensor")
        self.cfg.data["enable_qmd"] = True
        self.db.execute("INSERT INTO emb VALUES (?, ?)", (cid, struct.pack("<2e", 1, 0)))
        with mock.patch("ai_memory.recall._vector_hits") as vectors, mock.patch("ai_memory.recall._qmd_hits") as qmd:
            hits, _, label = search_db(self.db, self.cfg, "weather")
        vectors.assert_not_called()
        qmd.assert_not_called()
        self.assertEqual(label, "keyword only")
        self.assertEqual([row[0] for row in hits], [cid])

    def test_no_full_chunk_scan_for_rare_queries(self):
        with self.db:
            cid = self.add("weather sensor")
            self.db.executemany(
                "INSERT INTO chunks(id, text) VALUES (?, 'noise')", ((n,) for n in range(2, 5002))
            )
            self.db.execute("INSERT INTO fts(fts) VALUES ('rebuild')")
        for mode in ("keyword", "auto"):
            with self.subTest(mode=mode):
                self.cfg.data["index_mode"] = mode
                # Abort if a lookup spends 10,000 SQLite instructions. Just
                # enumerating every irrelevant ID would exceed this budget.
                self.db.set_progress_handler(lambda: 1, 10_000)
                try:
                    hits, _, _ = search_db(self.db, self.cfg, "weather")
                finally:
                    self.db.set_progress_handler(None, 0)
                self.assertEqual([row[0] for row in hits], [cid])

    def test_all_terms_first_then_partial_and_latest_on_ties(self):
        self.add("harbor harbor harbor")
        self.add("harbor weather " + "sensor " * 50, ts="2026-01-01")
        latest = self.add("harbor weather " + "sensor " * 50, ts="2026-03-01")
        hits, _, _ = search_db(self.db, self.cfg, "harbor weather")
        self.assertEqual(hits[0][0], latest)
        self.assertEqual([row[4] for _, row in hits[1:]], ["harbor harbor harbor"])

    def test_source_date_and_memory_reservations_apply_before_limiting(self):
        self.add("harbor schedule archived", source="memory", ts="2026-01-01")
        for i in range(100):
            self.add(f"harbor schedule item {i}", source="claude")
        for _ in range(100):
            self.add("harbor harbor schedule")
        self.add("harbor departure")
        self.add("harbor dock", source="memory", ts="2026-02-01")
        self.add("harbor cranes", source="memory")
        options = dict(since="2026-02-01", memory_first=True)
        hits, _, _ = search_db(self.db, self.cfg, "harbor schedule", sources=["codex", "memory"], k=4, **options)
        self.assertEqual(
            [row[4] for _, row in hits],
            ["harbor cranes", "harbor dock", "harbor harbor schedule", "harbor departure"],
        )
        hits, _, _ = search_db(self.db, self.cfg, "harbor", sources=["codex"], k=1, **options)
        self.assertEqual([row[0] for _, row in hits], ["codex"])

    def test_filtered_embeddings_do_not_trigger_model_requests(self):
        self.cfg.data["index_mode"] = "auto"
        cid = self.add("archived forecast", ts="2024-01-01")
        self.db.execute("INSERT INTO emb VALUES (?, ?)", (cid, struct.pack("<2e", 1, 0)))
        self.add("current weather")
        with mock.patch("ai_memory.recall.embed_texts") as embed:
            hits, _, _ = search_db(self.db, self.cfg, "weather", since="2026-01-01")
        embed.assert_not_called()
        self.assertEqual([row[4] for _, row in hits], ["current weather"])

    @mock.patch("ai_memory.recall.embed_texts", return_value=[[1.0, 0.0]])
    def test_vector_filters_ties_and_incomplete_matrix_fallback(self, _embed):
        self.cfg.data["index_mode"] = "auto"

        def add_vector(text, vector, source="codex"):
            cid = self.add(text, source=source)
            self.db.execute("INSERT INTO emb VALUES (?, ?)", (cid, struct.pack("<2e", *vector)))

        def search():
            hits, _, label = search_db(self.db, self.cfg, "forecast", sources=["codex"], k=2)
            self.assertEqual(label, "hybrid")
            return [row[4] for _, row in hits]

        add_vector("excluded", (1, 0), source="claude")
        for i in range(513):  # The top hits arrive after the first vector batch.
            add_vector(f"irrelevant {i}", (0, 1))
        add_vector("rain", (0.8, 0.6))
        add_vector("fog", (0.8, 0.6))
        self.assertEqual(search(), ["rain", "fog"])
        export_matrix(self.db, self.cfg)  # Optional when NumPy is available.
        with mock.patch("ai_memory.recall.heapq.nsmallest", wraps=heapq.nsmallest) as fallback:
            self.assertEqual(search(), ["rain", "fog"])
            self.assertEqual(fallback.called, not (self.cfg.index_dir / "emb.npy").exists())
        add_vector("storm", (1, 0))
        self.assertEqual(search(), ["storm", "rain"])

    def test_footer_resolves_and_stale_or_oversized_ids_fail_cleanly(self):
        cid = self.add("Use dock 5 for ferries")
        body = format_hits(*search_db(self.db, self.cfg, "5"))
        argv = shlex.split(body.splitlines()[-1], comments=True)
        self.assertEqual(argv[:3], ["ai-memory", "recall", "--show"])
        token = argv[3]
        self.assertIn("dock 5", show_citation(self.db, token)[1])
        self.db.execute("UPDATE chunks SET text = 'Use dock 6' WHERE id=?", (cid,))
        self.assertEqual(show_citation(self.db, token)[0], 1)
        self.assertEqual(show_citation(self.db, str(2**63))[0], 2)
