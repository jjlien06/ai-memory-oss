"""Comprehensive offline unit and integration tests for the usable ai-memory CLI and library."""

from __future__ import annotations

import datetime
import io
import json
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path
from unittest import mock

from ai_memory.cli import main as cli_main
from ai_memory.config import init_store, load_config
from ai_memory.distill import run_distill
from ai_memory.harvest import run_harvest
from ai_memory.indexer import import_chunks, open_db, run_index
from ai_memory.publish import BEGIN_HEADER, END_MARKER, merge_managed_block, publish_all
from ai_memory.recall import citation, run_recall
from ai_memory.review import apply_direct_edit, apply_proposal_items, newest_pending_proposal
from ai_memory.ship import run_ship
from ai_memory.sync import generate_schedule, inspect_repo, render_status, run_sync


class _FakeHTTPResp:
    def __init__(self, payload: dict, status: int = 200):
        self._body = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _seed_fake_assistants(home: Path) -> None:
    # Claude Code instruction + transcript
    claude_dir = home / ".claude" / "projects" / f"{str(home).replace('/', '-')}-work-ferry"
    claude_dir.mkdir(parents=True)
    (home / ".claude" / "CLAUDE.md").write_text("# Local Claude rules\nKeep tests fast.\n", encoding="utf-8")
    claude_lines = [
        {
            "type": "user",
            "uuid": "u-1",
            "sessionId": "sess-1",
            "timestamp": "2026-10-01T10:00:00Z",
            "origin": {"kind": "human"},
            "message": {"content": "Change the ferry tracker cache to 5 minutes because riders missed cancellations."},
        },
        {
            "type": "assistant",
            "uuid": "a-1",
            "sessionId": "sess-1",
            "timestamp": "2026-10-01T10:00:05Z",
            "message": {"content": [{"type": "text", "text": "Updated the ferry tracker cache TTL to 5 minutes."}]},
        },
        {
            "type": "user",
            "uuid": "auto-1",
            "sessionId": "sess-1",
            "timestamp": "2026-10-01T10:01:00Z",
            "isSidechain": True,
            "message": {"content": "Automated background sidechain prompt that should not be indexed."},
        },
    ]
    (claude_dir / "session.jsonl").write_text("\n".join(json.dumps(x) for x in claude_lines) + "\n", encoding="utf-8")

    # Codex instruction + session
    codex_dir = home / ".codex" / "sessions" / "2026" / "10" / "02"
    codex_dir.mkdir(parents=True)
    (home / ".codex" / "AGENTS.md").write_text("# Local Codex rules\n", encoding="utf-8")
    codex_lines = [
        {
            "type": "session_meta",
            "timestamp": "2026-10-02T12:00:00Z",
            "payload": {"id": "cx-sess-1", "cwd": str(home / "work" / "ferry"), "source": "cli"},
        },
        {
            "type": "response_item",
            "ordinal": 1,
            "timestamp": "2026-10-02T12:00:02Z",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"text": "Always keep ferry timestamps in UTC and never commit api_key=sk-secretvalue123456."}],
            },
        },
    ]
    (codex_dir / "rollout.jsonl").write_text("\n".join(json.dumps(x) for x in codex_lines) + "\n", encoding="utf-8")

    # Hermes instruction + sqlite state.db
    hermes_dir = home / ".hermes"
    hermes_dir.mkdir(parents=True)
    (hermes_dir / "SOUL.md").write_text("# Identity line stays first\nBe helpful.\n", encoding="utf-8")
    with closing(sqlite3.connect(str(hermes_dir / "state.db"))) as hdb:
        hdb.executescript(
            """
            CREATE TABLE sessions(id TEXT PRIMARY KEY, source TEXT);
            CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, timestamp REAL);
            INSERT INTO sessions VALUES('hs-1', 'cli'), ('hs-cron', 'cron');
            INSERT INTO messages VALUES(1, 'hs-1', 'user', 'Harbor API endpoint uses port 8443 for staging deploys.', 1759480000.0);
            INSERT INTO messages VALUES(2, 'hs-cron', 'user', 'Cron heartbeat message that must be ignored.', 1759480100.0);
            """
        )
        hdb.commit()


class StoreAndPublishTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = (Path(self.tmp.name) / "home").resolve()
        self.home.mkdir()
        self.store = self.home / "AI-Memory"
        _seed_fake_assistants(self.home)

    def test_init_publish_backups_and_idempotency(self):
        cfg = init_store(self.store, user_name="Alex", host_name="laptop", git_init=True, home=self.home)
        self.assertTrue((self.store / ".git").is_dir())
        self.assertIn("Alex", cfg.core_path.read_text(encoding="utf-8"))

        # Custom target via config.json
        custom_file = self.home / ".cursor" / "rules.md"
        custom_file.parent.mkdir(parents=True)
        custom_file.write_text("Custom local note.\n", encoding="utf-8")
        cfg.data["targets"] = [{"name": "Cursor", "path": "~/.cursor/rules.md", "position": "top"}]

        changed, _ = publish_all(cfg, check=True)
        self.assertEqual(changed, 4)  # Claude, Codex, Hermes, Cursor

        changed, _ = publish_all(cfg)
        self.assertEqual(changed, 4)

        # Hermes keeps identity line at top (block appended at bottom)
        hermes_text = (self.home / ".hermes" / "SOUL.md").read_text(encoding="utf-8")
        self.assertTrue(hermes_text.startswith("# Identity line stays first"))
        self.assertIn(END_MARKER, hermes_text)

        # Claude keeps local content after block at top
        claude_text = (self.home / ".claude" / "CLAUDE.md").read_text(encoding="utf-8")
        self.assertTrue(claude_text.startswith(BEGIN_HEADER))
        self.assertIn("Keep tests fast.", claude_text)

        # Backups saved once
        backups = list(cfg.backups_dir.glob("*.orig"))
        self.assertEqual(len(backups), 4)

        # Second publish is idempotent
        stale, _ = publish_all(cfg, check=True)
        self.assertEqual(stale, 0)

    def test_publish_rejects_corrupt_markers(self):
        for bad in (BEGIN_HEADER, END_MARKER, END_MARKER + BEGIN_HEADER):
            with self.assertRaises(ValueError):
                merge_managed_block(bad, "Some core rule.")


class IndexRecallAndReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = (Path(self.tmp.name) / "home").resolve()
        self.home.mkdir()
        self.store = self.home / "AI-Memory"
        _seed_fake_assistants(self.home)
        self.cfg = init_store(self.store, user_name="Alex", host_name="laptop", home=self.home)

    def test_index_recall_redaction_and_fingerprinted_show(self):
        rc, _ = run_index(self.cfg, no_embed=True)
        self.assertEqual(rc, 0)

        # Incremental re-run adds 0 new chunks
        rc, lines = run_index(self.cfg, no_embed=True)
        self.assertEqual(rc, 0)
        self.assertTrue(any("claude   +0" in line for line in lines))

        # Sidechain and cron messages excluded
        rc, out = run_recall(self.cfg, query="sidechain heartbeat", mode="fast")
        self.assertEqual(rc, 0)
        self.assertIn("no matches", out)

        # Secret redacted in recall output
        rc, out = run_recall(self.cfg, query="ferry timestamps UTC", mode="fast")
        self.assertEqual(rc, 0)
        self.assertIn("[redacted]", out)
        self.assertNotIn("sk-secretvalue123456", out)

        # Verify #id@fingerprint show + tamper detection
        rc, out = run_recall(self.cfg, query="riders missed cancellations", sources=["claude"], mode="fast")
        self.assertEqual(rc, 0)
        self.assertIn("~/work/ferry", out)
        token = [w for w in out.split() if w.startswith("#") and "@" in w][0]
        rc, full = run_recall(self.cfg, show=token)
        self.assertEqual(rc, 0)
        self.assertIn("riders missed cancellations", full)

        bad_token = token.split("@")[0] + "@0000000000000000"
        rc, err = run_recall(self.cfg, show=bad_token)
        self.assertEqual(rc, 1)
        self.assertIn("missing or has changed", err)

    def test_hybrid_embeddings_and_ask_with_mock_http(self):
        def fake_urlopen(req, timeout=20):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.endswith("/api/embed"):
                payload = json.loads(req.data.decode("utf-8"))
                # Deterministic 4-dim vectors keyed on keywords
                vecs = []
                for txt in payload["input"]:
                    low = txt.lower()
                    vecs.append([
                        1.0 if "harbor" in low or "8443" in low else 0.1,
                        1.0 if "ferry" in low or "cache" in low else 0.1,
                        0.2,
                        0.1,
                    ])
                return _FakeHTTPResp({"embeddings": vecs})
            if url.endswith("/health"):
                return _FakeHTTPResp({"status": "ok"})
            if url.endswith("/v1/chat/completions"):
                body = json.loads(req.data.decode("utf-8"))
                prompt = body["messages"][0]["content"]
                # Pull first [#id] from excerpts
                import re

                ids = [int(x) for x in re.findall(r"\[#(\d+)\]", prompt)]
                return _FakeHTTPResp(
                    {
                        "model": "mock-local",
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "answer": "Staging deploys use port 8443 on the Harbor API.",
                                            "cites": ids[:1],
                                            "search_again": "",
                                        }
                                    )
                                }
                            }
                        ],
                    }
                )
            raise AssertionError(f"unexpected URL: {url}")

        self.cfg.data["index_mode"] = "auto"
        self.cfg.data["embed_dims"] = 4
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            rc, lines = run_index(self.cfg, no_embed=False)
            self.assertEqual(rc, 0)
            self.assertTrue(any("embedded" in l for l in lines))

            rc, out = run_recall(self.cfg, query="staging port", mode="fast")
            self.assertEqual(rc, 0)
            self.assertIn("hybrid search", out)
            self.assertIn("8443", out)

            rc, out = run_recall(self.cfg, query="what port does Harbor API use", ask=True)
            self.assertEqual(rc, 0)
            self.assertIn("8443", out)
            self.assertIn("answered by mock-local", out)

    def test_direct_review_edit_enforces_citations_and_numbers(self):
        self.cfg.core_path.write_text(
            "# Core\n- Use a 30 minute cache for the ferry tracker.\n", encoding="utf-8"
        )
        run_index(self.cfg, no_embed=True)
        _, out = run_recall(self.cfg, query="ferry tracker cache 5 minutes", sources=["claude"], mode="fast")
        cite = [w for w in out.split() if w.startswith("#") and "@" in w][0]

        # Wrong number blocked
        rc, msg = apply_direct_edit(
            self.cfg,
            target="core.md",
            op="CHANGE",
            old="- Use a 30 minute cache for the ferry tracker.",
            new="- Use a 15 minute cache for the ferry tracker.",
            cites=[cite],
            approved=True,
        )
        self.assertEqual(rc, 1)
        self.assertIn("numbers", msg)

        # Valid edit succeeds when approved
        rc, msg = apply_direct_edit(
            self.cfg,
            target="core.md",
            op="CHANGE",
            old="- Use a 30 minute cache for the ferry tracker.",
            new="- Use a 5 minute cache for the ferry tracker.",
            cites=[cite],
            approved=True,
        )
        self.assertEqual(rc, 0)
        self.assertIn("5 minute cache", self.cfg.core_path.read_text(encoding="utf-8"))

        # Stale replay fails
        rc, msg = apply_direct_edit(
            self.cfg,
            target="core.md",
            op="CHANGE",
            old="- Use a 30 minute cache for the ferry tracker.",
            new="- Use a 5 minute cache for the ferry tracker.",
            cites=[cite],
            approved=True,
        )
        self.assertEqual(rc, 1)
        self.assertIn("exactly one", msg)


class HarvestDistillShipSyncTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = (Path(self.tmp.name) / "home").resolve()
        self.home.mkdir()
        self.store = self.home / "AI-Memory"
        _seed_fake_assistants(self.home)
        self.cfg = init_store(self.store, user_name="Alex", host_name="laptop", git_init=True, home=self.home)

    def test_harvest_ignores_managed_block_and_redacts_secrets(self):
        publish_all(self.cfg)
        rc, msg = run_harvest(self.cfg, baseline=True)
        self.assertEqual(rc, 0)
        self.assertEqual(msg, "baseline snapshot taken")

        # Edit Claude memory file outside managed block
        claude_md = self.home / ".claude" / "CLAUDE.md"
        claude_md.write_text(
            claude_md.read_text(encoding="utf-8")
            + "\n- Prefer pytest over nose for Python tests.\n- token=ghp_fake1234567890abcdef\n",
            encoding="utf-8",
        )
        rc, out = run_harvest(self.cfg)
        self.assertEqual(rc, 0)
        inbox_file = Path(out)
        self.assertTrue(inbox_file.exists())
        body = inbox_file.read_text(encoding="utf-8")
        self.assertIn("Prefer pytest over nose", body)
        self.assertIn("[redacted]", body)
        self.assertNotIn("ghp_fake1234567890abcdef", body)
        self.assertNotIn("AI-MEMORY:BEGIN", body)

        # Second run sees nothing new
        rc, msg2 = run_harvest(self.cfg)
        self.assertEqual(rc, 0)
        self.assertEqual(msg2, "nothing new")

    def test_distill_extract_propose_and_review_apply(self):
        run_index(self.cfg, no_embed=True)
        today = datetime.date.today().isoformat()

        def fake_urlopen(req, timeout=20):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.endswith("/health"):
                return _FakeHTTPResp({"status": "ok"})
            body = json.loads(req.data.decode("utf-8"))
            prompt = body["messages"][0]["content"]
            if "extract **explicit atomic facts**" in prompt:
                return _FakeHTTPResp(
                    {
                        "model": "mock-llm",
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "facts": [
                                                {
                                                    "fact": "Alex changed the ferry tracker cache to 5 minutes because riders missed cancellations.",
                                                    "kind": "ATTRIBUTE",
                                                    "sources": [1],
                                                },
                                                {
                                                    "fact": "Alex's secret api_key=sk-shouldneverpass12345",
                                                    "kind": "ATTRIBUTE",
                                                    "sources": [1],
                                                },
                                            ]
                                        }
                                    )
                                }
                            }
                        ],
                    }
                )
            if "Propose memory changes" in prompt:
                return _FakeHTTPResp(
                    {
                        "model": "mock-llm",
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "items": [
                                                {
                                                    "op": "ADD",
                                                    "target": "topics/projects.md",
                                                    "old": "",
                                                    "new": "- Ferry tracker uses a 5 minute cache so riders do not miss cancellations.",
                                                    "kind": "ATTRIBUTE",
                                                    "why": "Explicitly stated project cache setting.",
                                                    "sources": ["L1"],
                                                }
                                            ]
                                        }
                                    )
                                }
                            }
                        ],
                    }
                )
            raise AssertionError("unexpected prompt")

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            rc, _ = run_distill(self.cfg, "extract")
            self.assertEqual(rc, 0)
            fact_files = list(self.cfg.inbox_dir.glob(f"{today}-facts-*.md"))
            self.assertEqual(len(fact_files), 1)
            self.assertNotIn("sk-shouldneverpass", fact_files[0].read_text(encoding="utf-8"))

            rc, _ = run_distill(self.cfg, "propose")
            self.assertEqual(rc, 0)
            pending = newest_pending_proposal(self.cfg)
            self.assertIsNotNone(pending)
            # Inbox archived
            self.assertEqual(list(self.cfg.inbox_dir.glob("*.md")), [])
            self.assertEqual(len(list((self.cfg.inbox_dir / "processed").glob("*.md"))), 1)

        # Apply proposal via review
        assert pending is not None
        rc, _ = apply_proposal_items(self.cfg, pending, approve_nums={1}, mark_done=True)
        self.assertEqual(rc, 0)
        self.assertIn("5 minute cache", (self.cfg.topics_dir / "projects.md").read_text(encoding="utf-8"))
        self.assertIsNone(newest_pending_proposal(self.cfg))

    def test_ship_and_provenance_import_between_two_stores(self):
        run_index(self.cfg, no_embed=True)
        remote_store = self.home / "Remote-AI-Memory"
        remote_cfg = init_store(remote_store, user_name="Alex", host_name="server", home=self.home)
        self.cfg.data["remote"]["host"] = "alex@example-host"

        def local_transport(_cfg, _host, payload, _count):
            with closing(open_db(remote_cfg)) as rdb:
                added, total = import_chunks(rdb, io.StringIO(payload), require_provenance=True)
            return True, f"imported {added}/{total} v1"

        rc, logs = run_ship(self.cfg, transport=local_transport)
        self.assertEqual(rc, 0)
        self.assertTrue(any("acknowledged" in l for l in logs))
        self.assertTrue(any("0 pending" in l for l in logs))

        # Verify remote store received prefixed Hermes chunk and searchable Claude chunk
        rc, out = run_recall(remote_cfg, query="Harbor API 8443", mode="fast")
        self.assertEqual(rc, 0)
        self.assertIn("8443", out)

        # Failed transport keeps cursor untouched
        def failing_transport(_cfg, _host, _payload, _count):
            return False, "timed out (exit 255)"

        (self.cfg.state_dir / "shipped_id").unlink()
        rc, _ = run_ship(self.cfg, transport=failing_transport)
        self.assertEqual(rc, 1)
        self.assertFalse((self.cfg.state_dir / "shipped_id").exists())

    def test_sync_with_bare_git_remote_and_dirty_guard(self):
        bare = Path(self.tmp.name) / "origin.git"
        subprocess.run(["git", "init", "--bare", "-b", "main", str(bare)], check=True, capture_output=True)
        subprocess.run(["git", "remote", "add", "origin", str(bare)], cwd=self.store, check=True, capture_output=True)
        subprocess.run(["git", "push", "-u", "origin", "main"], cwd=self.store, check=True, capture_output=True)

        # Clean sync succeeds end-to-end (harvest + git exchange + publish + index)
        rc, logs = run_sync(self.cfg, no_embed=True)
        self.assertEqual(rc, 0, "\n".join(logs))
        self.assertTrue((self.cfg.state_dir / "sync-status.json").exists())

        # Uncommitted manual edit to core.md aborts preflight with exit 2
        self.cfg.core_path.write_text(self.cfg.core_path.read_text(encoding="utf-8") + "\n- Manual draft.\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "uncommitted edits"):
            inspect_repo(self.cfg)
        rc, _ = run_sync(self.cfg, no_embed=True)
        self.assertEqual(rc, 2)

    def test_schedule_status_and_cli_smoke(self):
        for kind in ("launchd", "cron", "systemd"):
            files = generate_schedule(self.cfg, kind, include_distill=True)
            self.assertTrue(files)
            for name, content in files.items():
                if not name.endswith(".timer"):
                    self.assertIn(str(self.store), content)
        status_lines = render_status(self.cfg)
        self.assertTrue(any("Store:" in l for l in status_lines))

        # Verify the same CLI users get after installing the package.
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["doctor", "--dir", str(self.store)], home=self.home)
        self.assertEqual(rc, 0)
        self.assertIn("FTS5", buf.getvalue())

    def test_distill_review_and_patterns_enforce_evidence_bars(self):
        self.cfg.core_path.write_text(
            "# Core\n- Use a 30 minute cache for the ferry tracker.\n", encoding="utf-8"
        )
        # Seed 6 dated facts across 3 days so patterns has >= 6 facts and >= 2 days
        d1 = (datetime.date.today() - datetime.timedelta(days=5)).isoformat()
        d2 = (datetime.date.today() - datetime.timedelta(days=3)).isoformat()
        d3 = (datetime.date.today() - datetime.timedelta(days=1)).isoformat()
        fact_doc = "\n".join(
            [
                "# Facts from Alex's chat messages, laptop — extracted by mock (unreviewed)",
                f"- [ATTRIBUTE] Alex switched the ferry tracker cache from 30 minutes to 5 minutes. — ev: {d3} claude #1",
                f"- [ATTRIBUTE] Alex prefers concise replies without filler in terminal tools. — ev: {d1} claude #2",
                f"- [ATTRIBUTE] Alex asks for concise diffs and no filler explanations. — ev: {d2} codex #3",
                f"- [ATTRIBUTE] Alex prefers concise summaries over verbose status blocks. — ev: {d3} hermes #4",
                f"- [EVENT] Alex ran unit tests on the ferry tracker. — ev: {d1} claude #5",
                f"- [EVENT] Alex checked SQLite FTS5 indexes on laptop. — ev: {d2} codex #6",
            ]
        ) + "\n"
        (self.cfg.inbox_dir / "processed" / f"{d3}-facts-laptop-1-6.md").write_text(fact_doc, encoding="utf-8")

        def fake_urlopen(req, timeout=20):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.endswith("/health"):
                return _FakeHTTPResp({"status": "ok"})
            prompt = json.loads(req.data.decode("utf-8"))["messages"][0]["content"]
            if "Audit one file" in prompt:
                return _FakeHTTPResp(
                    {
                        "model": "mock-llm",
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "items": [
                                                {
                                                    "op": "CHANGE",
                                                    "target": "core.md",
                                                    "old": "- Use a 30 minute cache for the ferry tracker.",
                                                    "new": "- Use a 5 minute cache for the ferry tracker.",
                                                    "kind": "CLEANUP",
                                                    "problem": "SUPERSEDED",
                                                    "why": "Newer fact changed cache duration to 5 minutes.",
                                                    "sources": ["E1"],
                                                }
                                            ]
                                        }
                                    )
                                }
                            }
                        ],
                    }
                )
            if "identify recurring working PATTERNS" in prompt:
                return _FakeHTTPResp(
                    {
                        "model": "mock-llm",
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "items": [
                                                {
                                                    "op": "ADD",
                                                    "target": "topics/patterns.md",
                                                    "old": "",
                                                    "new": "- Alex consistently prefers concise replies without filler.",
                                                    "kind": "PATTERN",
                                                    "why": "Repeated across three independent conversations.",
                                                    "sources": ["E2", "E3", "E4"],
                                                },
                                                {
                                                    "op": "ADD",
                                                    "target": "topics/patterns.md",
                                                    "old": "",
                                                    "new": "- Alex only works on SQLite.",
                                                    "kind": "PATTERN",
                                                    "why": "Weak single-fact pattern that must be dropped.",
                                                    "sources": ["E6"],
                                                },
                                            ]
                                        }
                                    )
                                }
                            }
                        ],
                    }
                )
            raise AssertionError("unexpected prompt")

        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
            rc1, _ = run_distill(self.cfg, "review")
            self.assertEqual(rc1, 0)
            rc2, _ = run_distill(self.cfg, "patterns")
            self.assertEqual(rc2, 0)

        pending = newest_pending_proposal(self.cfg)
        self.assertIsNotNone(pending)
        body = pending.read_text(encoding="utf-8")
        self.assertIn("SUPERSEDED", body)
        self.assertIn("concise replies", body)
        self.assertNotIn("only works on SQLite", body)


if __name__ == "__main__":
    unittest.main()
