"""Unified command-line interface for ai-memory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ai_memory import __version__
from ai_memory.config import init_store, load_config, resolve_root
from ai_memory.distill import run_distill
from ai_memory.harvest import run_harvest
from ai_memory.indexer import index_stats, run_index
from ai_memory.publish import discover_targets, publish_all
from ai_memory.recall import run_recall
from ai_memory.review import apply_direct_edit, apply_proposal_items, newest_pending_proposal
from ai_memory.ship import run_ship
from ai_memory.sync import generate_schedule, render_status, run_nightly, run_sync, run_weekly


def _parse_int_set(raw: str | None) -> set[int]:
    if not raw:
        return set()
    return {int(part.strip().lstrip("#")) for part in raw.split(",") if part.strip()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ai-memory",
        description="Local cross-assistant shared memory, search, and human-reviewed distillation.",
    )
    parser.add_argument("--version", action="version", version=f"ai-memory {__version__}")
    parser.add_argument(
        "--dir",
        dest="store_dir",
        default=None,
        help="memory store directory (default: $AI_MEMORY_HOME or ~/AI-Memory)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="initialize a new memory store")
    p_init.add_argument("--user", default="the user", help="name used in core.md and distillation prompts")
    p_init.add_argument("--host", default="", help="host slug for inbox/shipping filenames")
    p_init.add_argument("--git", action="store_true", help="initialize a Git repository in the store")

    sub.add_parser("status", help="show git, publish, index, proposal, and sync status")

    p_pub = sub.add_parser("publish", help="publish core.md between managed markers in assistant files")
    p_pub.add_argument("--check", action="store_true", help="exit 1 if any target is out of date")
    p_pub.add_argument("--dry-run", action="store_true", help="show what would be updated without writing")

    p_idx = sub.add_parser("index", help="incrementally index assistant transcripts and memory files")
    p_idx.add_argument("--no-embed", action="store_true", help="keyword FTS5 index only (skip Ollama embeddings)")
    p_idx.add_argument("--embed-seconds", type=float, default=None, help="cap embedding runtime in seconds")
    p_idx.add_argument("--stats", action="store_true", help="print index statistics and exit")
    p_idx.add_argument("--rebuild", default=None, help="replay a local source (claude|codex|hermes|dsh|memory)")
    p_idx.add_argument("--import", dest="do_import", action="store_true", help="import shipped JSONL chunks from stdin")
    p_idx.add_argument("--provenance-v1", action="store_true", help="require provenance metadata during --import")

    p_rec = sub.add_parser("recall", help="search past AI chats and memory files")
    p_rec.add_argument("query", nargs="*", help="search query")
    p_rec.add_argument("-k", type=int, default=6, help="number of results (default: 6)")
    p_rec.add_argument("--source", default=None, help="comma-separated sources (claude,codex,hermes,dsh,memory)")
    p_rec.add_argument("--since", default=None, help="only hits on/after YYYY-MM-DD")
    p_rec.add_argument("--fast", action="store_true", help="skip QMD (use FTS5 + optional vectors)")
    p_rec.add_argument("--deep", action="store_true", help="enable QMD reranking when installed")
    p_rec.add_argument("--memory-first", action="store_true", help="reserve up to 2 slots for memory docs")
    p_rec.add_argument("--ask", action="store_true", help="answer with a local OpenAI-compatible LLM citing hits")
    p_rec.add_argument("--show", default=None, help="verify and show full text of #id@fingerprint")
    p_rec.add_argument("--local", action="store_true", help="force local index even if remote.host is configured")

    p_harv = sub.add_parser("harvest", help="collect new lines from assistant-local memory files into inbox/")
    p_harv.add_argument("--baseline", action="store_true", help="snapshot current files without creating an inbox batch")

    p_rev = sub.add_parser("review", help="review/apply proposals or run a direct citation-checked edit")
    p_rev.add_argument("--file", default=None, help="proposal file path (default: newest pending in proposals/)")
    p_rev.add_argument("--approve", default=None, help="comma-separated item numbers to apply (e.g. 1,3) or 'true' for direct edit")
    p_rev.add_argument("--all", dest="approve_all", action="store_true", help="apply all items in the proposal file")
    p_rev.add_argument("--mark-done", action="store_true", help="mark proposal file status: done after applying")
    p_rev.add_argument("--publish", action="store_true", help="run publish automatically after applying edits")
    p_rev.add_argument("--target", default=None, help="direct edit target (core.md or topics/<name>.md)")
    p_rev.add_argument("--op", choices=("ADD", "CHANGE", "REMOVE"), default="CHANGE", help="direct edit operation")
    p_rev.add_argument("--old", default="", help="exact existing line for direct CHANGE/REMOVE")
    p_rev.add_argument("--new", default="", help="new line for direct ADD/CHANGE")
    p_rev.add_argument("--cite", action="append", default=[], help="citation ref (#id@fingerprint) for direct edit")

    p_dis = sub.add_parser("distill", help="local-LLM fact extraction, proposal generation, review, and patterns")
    p_dis.add_argument("action", choices=("extract", "propose", "review", "patterns"))
    p_dis.add_argument("--max-batches", type=int, default=80)
    p_dis.add_argument("--from-date", default="")
    p_dis.add_argument("--max-items", type=int, default=12)
    p_dis.add_argument("--dry-run", action="store_true")

    p_ship = sub.add_parser("ship", help="ship local conversation chunks to a configured remote host over SSH")
    p_ship.add_argument("--dry-run", action="store_true", help="count pending chunks without sending")

    p_sync = sub.add_parser("sync", help="run hourly pipeline: harvest, optional git exchange, publish, index, ship")
    p_sync.add_argument("--scheduled", action="store_true", help="wait for active sync lock instead of exiting immediately")
    p_sync.add_argument("--no-git", action="store_true", help="skip git preflight and exchange")
    p_sync.add_argument("--no-embed", action="store_true", help="skip embeddings during sync")

    p_night = sub.add_parser("nightly", help="run scheduled nightly sync -> extract -> propose -> sync")
    p_night.add_argument("--max-batches", type=int, default=150)
    p_night.add_argument("--max-items", type=int, default=12)
    p_night.add_argument("--no-git", action="store_true")

    p_week = sub.add_parser("weekly", help="run scheduled weekly sync -> review -> patterns -> sync")
    p_week.add_argument("--no-git", action="store_true")

    p_sched = sub.add_parser("schedule", help="generate launchd, cron, or systemd templates for this store")
    p_sched.add_argument("kind", choices=("launchd", "cron", "systemd"))
    p_sched.add_argument("--with-distill", action="store_true", help="include nightly and weekly distillation schedules")
    p_sched.add_argument("--out-dir", default=None, help="write generated files into this directory instead of stdout")

    p_demo = sub.add_parser("demo", help="run the offline in-memory ferry-tracker demo")
    p_demo.add_argument("--query", default="ferry tracker cache")
    p_demo.add_argument("--approve", action="store_true")

    return parser


def main(argv: list[str] | None = None, *, home: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        try:
            import demo as offline_demo
        except ModuleNotFoundError:
            print("demo.py is only available from a source checkout — run `python3 demo.py` in the repo root.", file=sys.stderr)
            return 1

        demo_argv = ["--query", args.query] + (["--approve"] if args.approve else [])
        old_argv = sys.argv
        try:
            sys.argv = ["demo.py", *demo_argv]
            offline_demo.main()
        finally:
            sys.argv = old_argv
        return 0

    if args.command == "init":
        root = resolve_root(args.store_dir)
        cfg = init_store(root, user_name=args.user, host_name=args.host, git_init=args.git, home=home)
        print(f"Initialized AI-Memory store at {cfg.root}")
        print(f"  core:   {cfg.core_path}")
        print(f"  config: {cfg.config_path}")
        targets = discover_targets(cfg)
        if targets:
            print("Detected assistant targets:")
            for t in targets:
                print(f"  - {t.name}: {cfg.tilde(t.path)} ({t.position})")
        else:
            print("No default assistant directories detected yet. Add custom paths in config.json under `targets`.")
        print("\nNext steps:")
        print(f"  1. Edit {cfg.core_path}")
        print(f"  2. ai-memory --dir {cfg.root} publish")
        print(f"  3. ai-memory --dir {cfg.root} index --no-embed")
        print(f"  4. ai-memory --dir {cfg.root} recall \"your query\"")
        return 0

    cfg = load_config(args.store_dir, home=home)

    if args.command == "status":
        print("\n".join(render_status(cfg)))
        return 0

    if args.command == "publish":
        try:
            changed, lines = publish_all(cfg, check=args.check, dry_run=args.dry_run)
        except (FileNotFoundError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print("\n".join(lines))
        return 1 if (args.check and changed) else 0

    if args.command == "index":
        if args.stats:
            print("\n".join(index_stats(cfg)))
            return 0
        rc, lines = run_index(
            cfg,
            no_embed=args.no_embed,
            embed_seconds=args.embed_seconds,
            rebuild=args.rebuild,
            import_stream=(sys.stdin if args.do_import else None),
            provenance_v1=args.provenance_v1,
        )
        print("\n".join(lines))
        return rc

    if args.command == "recall":
        mode = "deep" if args.deep else ("fast" if args.fast else "qmd")
        sources = [s.strip() for s in args.source.split(",") if s.strip()] if args.source else None
        raw_argv = list(argv) if argv is not None else sys.argv[1:]
        rc, output = run_recall(
            cfg,
            query=" ".join(args.query),
            k=args.k,
            sources=sources,
            since=args.since,
            mode=mode,
            memory_first=args.memory_first,
            ask=args.ask,
            show=args.show,
            local=args.local,
            raw_argv=raw_argv[raw_argv.index("recall") + 1 :] if "recall" in raw_argv else None,
        )
        print(output)
        return rc

    if args.command == "harvest":
        rc, msg = run_harvest(cfg, baseline=args.baseline)
        print(msg)
        return rc

    if args.command == "review":
        if args.target:
            approved = str(args.approve or "").lower() in ("1", "true", "yes") or args.approve_all
            rc, msg = apply_direct_edit(
                cfg,
                target=args.target,
                op=args.op,
                old=args.old,
                new=args.new,
                cites=args.cite,
                approved=approved,
            )
            print(msg)
            if rc == 0 and approved and args.publish:
                _, pub_lines = publish_all(cfg)
                print("\n".join(pub_lines))
            return rc

        proposal_path = Path(args.file) if args.file else newest_pending_proposal(cfg)
        if not proposal_path or not proposal_path.exists():
            print("no pending proposal files in proposals/")
            return 0
        rc, lines = apply_proposal_items(
            cfg,
            proposal_path,
            approve_nums=_parse_int_set(args.approve),
            approve_all=args.approve_all,
            mark_done=args.mark_done,
        )
        print("\n".join(lines))
        if rc == 0 and args.publish and (args.approve or args.approve_all):
            _, pub_lines = publish_all(cfg)
            print("\n".join(pub_lines))
        return rc

    if args.command == "distill":
        rc, logs = run_distill(
            cfg,
            args.action,
            max_batches=args.max_batches,
            from_date=args.from_date,
            max_items=args.max_items,
            dry_run=args.dry_run,
        )
        print("\n".join(logs))
        return rc

    if args.command == "ship":
        rc, logs = run_ship(cfg, dry_run=args.dry_run)
        print("\n".join(logs))
        return rc

    if args.command == "sync":
        rc, logs = run_sync(cfg, scheduled=args.scheduled, no_git=args.no_git, no_embed=args.no_embed)
        print("\n".join(logs))
        return rc

    if args.command == "nightly":
        rc, logs = run_nightly(cfg, max_batches=args.max_batches, max_items=args.max_items, no_git=args.no_git)
        print("\n".join(logs))
        return rc

    if args.command == "weekly":
        rc, logs = run_weekly(cfg, no_git=args.no_git)
        print("\n".join(logs))
        return rc

    if args.command == "schedule":
        files = generate_schedule(cfg, args.kind, include_distill=args.with_distill)
        if args.out_dir:
            out_dir = Path(args.out_dir).expanduser().resolve()
            out_dir.mkdir(parents=True, exist_ok=True)
            for name, content in files.items():
                (out_dir / name).write_text(content, encoding="utf-8")
                print(f"wrote {out_dir / name}")
        else:
            for name, content in files.items():
                print(f"# --- {name} ---")
                print(content, end="")
        return 0

    return 2
