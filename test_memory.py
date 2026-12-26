import unittest
from dataclasses import replace

from demo import CURRENT, LOCAL, MESSAGES, UPDATE
from memory import (
    END,
    START,
    Message,
    ReviewError,
    ingest,
    open_index,
    recall,
    render,
    review,
)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.db = open_index()
        self.addCleanup(self.db.close)
        ingest(self.db, MESSAGES)

    def test_repeated_import_keeps_original_citations(self):
        self.assertEqual(ingest(self.db, MESSAGES), 0)
        self.assertEqual([m.ref for m in recall(self.db, "riders")], ["A42"])

    def test_batch_conflict_rolls_back_messages_and_search_index(self):
        new = Message("Z23", "Notes", "Add terminal kiosks.")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            ingest(self.db, [new, replace(MESSAGES[0], text="Different evidence")])
        self.assertEqual(recall(self.db, "kiosks"), [])
        self.assertEqual(ingest(self.db, [new]), 1)
        self.assertEqual(recall(self.db, "kiosks"), [new])

    def test_distinct_hits_before_cutoff(self):
        hits = recall(self.db, "ferry tracker cache", limit=2)
        self.assertEqual({h.ref for h in hits}, {"A42", "C17"})
        self.assertEqual(recall(self.db, "ferry", limit=0), [])

    def test_pasted_match_operators_are_plain_text(self):
        self.assertEqual(recall(self.db, '"""* ()'), [])
        self.assertEqual(recall(self.db, 'harbor OR ("*'), [MESSAGES[1]])

    def test_pending_review_cannot_apply_a_change(self):
        self.assertEqual(review(self.db, CURRENT, UPDATE), CURRENT)
        self.assertEqual(review(self.db, CURRENT, UPDATE, approved="false"), CURRENT)

    def test_replacement_preserves_other_lines_and_blocks_stale_replay(self):
        snapshot = CURRENT.replace("\n", "\r\n")
        updated = review(self.db, snapshot, UPDATE, approved=True)
        self.assertEqual(updated, snapshot.replace("30 minute", "5 minute"))
        with self.assertRaisesRegex(ReviewError, "exactly one"):
            review(self.db, updated, UPDATE, approved=True)

    def test_repeated_target_is_ambiguous(self):
        with self.assertRaisesRegex(ReviewError, "exactly one"):
            review(self.db, CURRENT * 2, UPDATE, approved=True)

    def test_each_citation_must_exist_and_share_content(self):
        for refs in [(), ("absent",), ("A42", "H08"), ("A42", "absent")]:
            with self.subTest(refs=refs), self.assertRaises(ReviewError):
                review(self.db, CURRENT, replace(UPDATE, citations=refs), approved=True)

    def test_old_related_message_does_not_support_new_duration(self):
        with self.assertRaisesRegex(ReviewError, "numbers"):
            review(self.db, CURRENT, replace(UPDATE, citations=("C17",)), approved=True)

    def test_rejects_duplicate_instruction(self):
        with self.assertRaisesRegex(ReviewError, "duplicates"):
            review(self.db, CURRENT + UPDATE.after, UPDATE, approved=True)

    def test_rejects_multiline_edits_markers_and_credential_labels(self):
        for suffix in ["\nAnother rule", END, " api_key=", " password:"]:
            with self.subTest(suffix=suffix), self.assertRaises(ReviewError):
                review(
                    self.db,
                    CURRENT,
                    replace(UPDATE, after=UPDATE.after + suffix),
                    approved=True,
                )


class PublishTests(unittest.TestCase):
    def test_repeated_render_is_stable(self):
        preview = render(LOCAL, CURRENT)
        self.assertEqual(render(preview, CURRENT), preview)
        self.assertTrue(preview.endswith(LOCAL))

    def test_user_text_on_both_sides_is_preserved(self):
        old = f"  prefix\r\n{START}old{END}\n  trailing  "
        self.assertEqual(render(old, "new"), old.replace("old", "\nnew\n"))

    def test_rejects_partial_reversed_and_nested_blocks(self):
        for existing in [START, END, END + START, START + START + END + END]:
            with self.subTest(existing=existing), self.assertRaises(ValueError):
                render(existing, CURRENT)
        with self.assertRaises(ValueError):
            render(LOCAL, START)


if __name__ == "__main__":
    unittest.main()
