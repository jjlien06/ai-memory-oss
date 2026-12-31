"""Cross-module regression tests for local imports, retrieval, edits and publishing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ai_memory.config import init_store
from ai_memory.indexer import import_chunks, open_db
from ai_memory.publish import BEGIN_HEADER, END_MARKER, merge_managed_block
from ai_memory.recall import citation, search_db, show_citation
from ai_memory.review import apply_direct_edit

DECISION = "Change the ferry tracker cache to 5 minutes. Riders missed a cancellation."
MESSAGES = (
    {"ref": "C17", "source": "codex", "text": "For the ferry tracker, cache departure times for 30 minutes."},
    {"ref": "H08", "source": "hermes", "text": "The harbor dashboard currently has three routes."},
    {"ref": "A42", "source": "claude", "text": DECISION},
    {"ref": "H09", "source": "hermes", "text": DECISION},
)
OLD = "Use a 30 minute cache for the ferry tracker."
NEW = "Use a 5 minute cache for the ferry tracker."
CURRENT = f"{OLD}\nKeep timestamps in UTC.\n"
LOCAL = "Use the project's existing formatter.\n"


class MemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name).resolve()
        self.cfg = init_store(home / "store", host_name="laptop", home=home)
        self.cfg.core_path.write_bytes(CURRENT.encode())
        self.db = open_db(self.cfg)
        self.addCleanup(self.db.close)
        self.assertEqual(import_chunks(self.db, map(json.dumps, MESSAGES)), (4, 4))

    def hits(self, query, k=5):
        return search_db(self.db, self.cfg, query, k=k, mode="fast", vectors=False)[0]

    def edit(self, *, approved=True, new=NEW, cites=("A42",)):
        return apply_direct_edit(
            self.cfg, target="core.md", op="CHANGE", old=OLD, new=new, cites=list(cites), approved=approved
        )

    def test_repeated_import_keeps_original_citations(self):
        [(cid, row)] = self.hits("riders")
        token = citation(cid, row)
        self.assertEqual(import_chunks(self.db, map(json.dumps, MESSAGES)), (0, 4))
        self.assertEqual(self.hits("riders"), [(cid, row)])
        self.assertEqual(row[0], "claude")
        self.assertIn(DECISION, show_citation(self.db, token)[1])

    def test_batch_conflict_rolls_back_messages_and_search_index(self):
        new = {"ref": "Z23", "source": "memory", "text": "Add terminal kiosks."}
        conflict = {**MESSAGES[0], "text": "Different evidence"}
        with self.assertRaisesRegex(ValueError, "conflict"):
            import_chunks(self.db, map(json.dumps, [new, conflict]))
        self.assertEqual(self.hits("kiosks"), [])
        self.assertEqual(import_chunks(self.db, [json.dumps(new)]), (1, 1))
        [(_, row)] = self.hits("kiosks")
        self.assertEqual(row[4], new["text"])

    def test_distinct_hits_before_cutoff(self):
        hits = self.hits("ferry tracker cache", k=2)
        self.assertEqual(
            {(row[0], row[4]) for _, row in hits},
            {("claude", DECISION), ("codex", MESSAGES[0]["text"])},
        )
        self.assertEqual(self.hits("ferry", k=0), [])

    def test_pasted_match_operators_are_plain_text(self):
        self.assertEqual(self.hits('"""* ()'), [])
        [(_, row)] = self.hits('harbor OR ("*')
        self.assertEqual(row[4], MESSAGES[1]["text"])

    def test_pending_review_cannot_apply_a_change(self):
        for approved in (False, "false"):
            with self.subTest(approved=approved):
                self.edit(approved=approved)
                self.assertEqual(self.cfg.core_path.read_bytes(), CURRENT.encode())

    def test_replacement_preserves_other_lines_and_blocks_stale_replay(self):
        snapshot = CURRENT.replace("\n", "\r\n").encode()
        self.cfg.core_path.write_bytes(snapshot)
        [(cid, row)] = self.hits("riders")
        rc, message = self.edit(cites=[citation(cid, row)])
        self.assertEqual(rc, 0, message)
        self.assertEqual(self.cfg.core_path.read_bytes(), snapshot.replace(OLD.encode(), NEW.encode()))
        rc, message = self.edit()
        self.assertEqual(rc, 1)
        self.assertIn("exactly one", message)

    def test_repeated_target_is_ambiguous(self):
        self.cfg.core_path.write_bytes((CURRENT * 2).encode())
        rc, message = self.edit()
        self.assertEqual(rc, 1)
        self.assertIn("exactly one", message)

    def test_each_citation_must_exist_and_share_content(self):
        for refs in [(), ("absent",), ("A42", "H08"), ("A42", "absent")]:
            with self.subTest(refs=refs):
                self.cfg.core_path.write_bytes(CURRENT.encode())
                self.assertEqual(self.edit(cites=refs)[0], 1)
                self.assertEqual(self.cfg.core_path.read_bytes(), CURRENT.encode())

    def test_old_related_message_does_not_support_new_duration(self):
        rc, message = self.edit(cites=["C17"])
        self.assertEqual(rc, 1)
        self.assertIn("numbers", message)

    def test_rejects_duplicate_instruction(self):
        self.cfg.core_path.write_bytes((CURRENT + NEW).encode())
        rc, message = self.edit()
        self.assertEqual(rc, 1)
        self.assertIn("duplicates", message)

    def test_rejects_multiline_edits_markers_and_credential_labels(self):
        for suffix in ["\nAnother rule", END_MARKER, " api_key=", " password:"]:
            with self.subTest(suffix=suffix):
                self.cfg.core_path.write_bytes(CURRENT.encode())
                self.assertEqual(self.edit(new=NEW + suffix)[0], 1)
                self.assertEqual(self.cfg.core_path.read_bytes(), CURRENT.encode())


class PublishTests(unittest.TestCase):
    def test_repeated_render_is_stable(self):
        preview = merge_managed_block(LOCAL, CURRENT)
        self.assertEqual(merge_managed_block(preview, CURRENT), preview)
        self.assertTrue(preview.endswith(LOCAL))

    def test_user_text_on_both_sides_is_preserved(self):
        old = f"  prefix\r\n{BEGIN_HEADER}old{END_MARKER}\n  trailing  "
        self.assertEqual(merge_managed_block(old, "new"), old.replace("old", "\r\nnew\r\n"))

    def test_rejects_partial_reversed_and_nested_blocks(self):
        for existing in [BEGIN_HEADER, END_MARKER, END_MARKER + BEGIN_HEADER, BEGIN_HEADER * 2 + END_MARKER * 2]:
            with self.subTest(existing=existing), self.assertRaises(ValueError):
                merge_managed_block(existing, CURRENT)
        with self.assertRaises(ValueError):
            merge_managed_block(LOCAL, BEGIN_HEADER)


if __name__ == "__main__":
    unittest.main()
