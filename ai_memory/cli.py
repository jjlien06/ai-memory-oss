"""Unified command-line interface for ai-memory."""

from __future__ import annotations

import argparse
import shlex
import sqlite3
import subprocess
import sys
from pathlib import Path

from ai_memory import __version__


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _date(raw: str) -> str:
    from datetime import date

    try:
        if date.fromisoformat(raw).isoformat() == raw:
            return raw
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected a valid date in YYYY-MM-DD format")


def _parse_int_set(raw: str | None) -> set[int]:
    if not raw:
        return set()
    try:
        return {_positive_int(part.strip().removeprefix("#")) for part in raw.split(",")}
    except (ValueError, argparse.ArgumentTypeError) as exc:
        raise ValueError("--approve expects item numbers such as 1,3") from exc


def build_parser() -> argparse.ArgumentParser:
    from ai_memory.projects import add_project_commands

    parser = argparse.ArgumentParser(
        prog="ai-memory",
        description="Share instructions across coding assistants and search your local history.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Start here
  ai-memory setup                    Choose assistants and indexing preferences
  ai-memory remember "Use UTC"       Save a searchable project note
  ai-memory recall "UTC"             Find a note and its source
  ai-memory index                    Index notes and assistant history
  ai-memory publish --dry-run        Preview changes to assistant files

Run ai-memory COMMAND --help for options.""",
    )
    parser.add_argument("--version", action="version", version=f"ai-memory {__version__}")
    parser.add_argument(
        "--dir",
        dest="store_dir",
        default=None,
        help="store path (default $AI_MEMORY_HOME or ~/AI-Memory)",
    )
    sub = parser.add_subparsers(dest="command", required=True, title="commands", metavar="COMMAND")
    add_project_commands(parser, sub)

    setup = sub.add_parser("setup", help="set up local search and connect your assistants")
    setup.add_argument("--user", help="name for a new store")
    setup.add_argument("--store-only", action="store_true", help="disable automatic chat and tool note scans")
    setup.add_argument("--yes", action="store_true", help="skip prompts and index only the store")
    setup.add_argument("--publish", action="store_true", help="publish to configured targets during unattended setup")

    auto = sub.add_parser("auto-recall", help="preview opt-in prompt context for a connected assistant")
    auto.add_argument("assistant", choices=["codex", "claude"])
    actions = auto.add_mutually_exclusive_group()
    actions.add_argument("--disable", action="store_true", help="remove this store's prompt hook")
    actions.add_argument("--test", metavar="PROMPT", help="show the context in this workspace without changing settings")
    actions.add_argument("--hook", action="store_true", help=argparse.SUPPRESS)
    auto.add_argument("--apply", action="store_true", help="save the change to this assistant's user settings")

    p_init = sub.add_parser("init", help="initialize a new memory store")
    p_init.add_argument("--user", default="the user", help="name used in core.md and distillation prompts")
    p_init.add_argument("--host", default="", help="host slug for inbox/shipping filenames")
    p_init.add_argument("--git", action="store_true", help="initialize a Git repository in the store")
    p_init.add_argument("--store-only", action="store_true", help="skip automatic transcript and assistant note collection")

    p_note = sub.add_parser("remember", help="save a searchable note without scanning assistant history")
    p_note.add_argument("text", help="one line in your own words")
    p_note.add_argument("--replaces", metavar="OLD_TEXT", help="replace one exact saved bullet and keep an undo version")
    p_note.add_argument("--core", action="store_true", help="add a shared instruction to core.md instead of topics/notes.md")

    history = sub.add_parser("history", help="inspect saved versions of memory files")
    history.add_argument("--target", help="core.md or topics/<name>.md")
    history.add_argument("--limit", type=_positive_int, default=20)
    for name in ("undo", "restore"):
        restore = sub.add_parser(name, help="undo the latest edit" if name == "undo" else "restore the version before a specific edit")
        restore.add_argument("id", nargs="?" if name == "undo" else None, help="revision ID from history")
        restore.add_argument("--target", help="restrict to a memory file")
    forget = sub.add_parser("forget", help="preview or confirm removal of a phrase from this store")
    forget.add_argument("phrase", help="literal phrase, matched without regard to case")
    forget.add_argument("--confirm", metavar="VERSION", help="apply the changes shown in this preview")

    sub.add_parser("doctor", help="check SQLite, store settings and publishing without changing your notes")
    sub.add_parser("status", help="show git, publish, index, proposal, and sync status")

    p_pub = sub.add_parser("publish", help="publish core.md between managed markers in assistant files")
    preview = p_pub.add_mutually_exclusive_group()
    preview.add_argument("--check", action="store_true", help="exit 1 if any target is out of date")
    preview.add_argument("--dry-run", action="store_true", help="show what would be updated without writing")

    p_idx = sub.add_parser("index", help="incrementally index assistant transcripts and memory files")
    p_idx.add_argument("--no-embed", action="store_true", help="keyword FTS5 index only (skip Ollama embeddings)")
    p_idx.add_argument("--embed-seconds", type=float, default=None, help="cap embedding runtime in seconds")
    p_idx.add_argument("--stats", action="store_true", help="print index statistics and exit")
    p_idx.add_argument("--rebuild", choices=("claude", "codex", "hermes", "dsh", "memory"), help="replay a local source")
    p_idx.add_argument("--import", dest="do_import", action="store_true", help="import shipped JSONL chunks from stdin")
    p_idx.add_argument("--provenance-v1", action="store_true", help="require provenance metadata during --import")

    p_rec = sub.add_parser("recall", help="search past AI chats and memory files")
    p_rec.add_argument("query", nargs="*", help="search query")
    p_rec.add_argument("-k", type=_positive_int, default=6, help="number of results (default: 6)")
    p_rec.add_argument("--source", default=None, help="comma-separated sources (claude,codex,hermes,dsh,memory)")
    p_rec.add_argument("--since", type=_date, help="only hits on/after YYYY-MM-DD")
    speed = p_rec.add_mutually_exclusive_group()
    speed.add_argument("--fast", action="store_true", help="skip QMD (use FTS5 + optional vectors)")
    speed.add_argument("--ranked", action="store_true", help="rank local keyword matches for natural language questions")
    speed.add_argument("--deep", action="store_true", help="enable QMD reranking when installed")
    p_rec.add_argument("--memory-first", action="store_true", help="reserve up to 2 slots for memory docs")
    p_rec.add_argument("--ask", action="store_true", help="answer with a local OpenAI-compatible LLM citing hits")
    p_rec.add_argument("--show", default=None, help="verify and show full text of #id@fingerprint")
    p_rec.add_argument("--local", action="store_true", help="force local index even if remote.host is configured")

    p_harv = sub.add_parser("harvest", help="collect new lines from assistant-local memory files into inbox/")
    p_harv.add_argument("--baseline", action="store_true", help="snapshot current files without creating an inbox batch")

    p_rev = sub.add_parser("review", help="review/apply proposals or run a direct citation-checked edit")
    p_rev.add_argument("--file", default=None, help="proposal file path (default: newest pending in proposals/)")
    approval = p_rev.add_mutually_exclusive_group()
    approval.add_argument("--approve", help="comma-separated item numbers to apply (e.g. 1,3) or 'true' for direct edit")
    approval.add_argument("--all", dest="approve_all", action="store_true", help="apply all items in the proposal file")
    p_rev.add_argument("--mark-done", action="store_true", help="mark proposal file status: done after applying")
    p_rev.add_argument("--publish", action="store_true", help="run publish automatically after applying edits")
    p_rev.add_argument("--target", default=None, help="direct edit target (core.md or topics/<name>.md)")
    p_rev.add_argument("--op", choices=("ADD", "CHANGE", "REMOVE"), default="CHANGE", help="direct edit operation")
    p_rev.add_argument("--old", default="", help="exact existing line for direct CHANGE/REMOVE")
    p_rev.add_argument("--new", default="", help="new line for direct ADD/CHANGE")
    p_rev.add_argument("--cite", action="append", default=[], help="citation ref (#id@fingerprint) for direct edit")

    p_dis = sub.add_parser("distill", help="local-LLM fact extraction, proposal generation, review, and patterns")
    p_dis.add_argument("action", choices=("extract", "propose", "review", "patterns"))
    p_dis.add_argument("--max-batches", type=_positive_int, default=80)
    p_dis.add_argument("--from-date", type=_date)
    p_dis.add_argument("--max-items", type=_positive_int, default=12)
    p_dis.add_argument("--dry-run", action="store_true")

    p_ship = sub.add_parser("ship", help="ship local conversation chunks to a configured remote host over SSH")
    p_ship.add_argument("--dry-run", action="store_true", help="count pending chunks without sending")

    p_sync = sub.add_parser("sync", help="run hourly pipeline: harvest, optional git exchange, publish, index, ship")
    p_sync.add_argument("--scheduled", action="store_true", help="wait for active sync lock instead of exiting immediately")
    p_sync.add_argument("--no-git", action="store_true", help="skip git preflight and exchange")
    p_sync.add_argument("--no-embed", action="store_true", help="skip embeddings during sync")

    p_night = sub.add_parser("nightly", help="run scheduled nightly sync -> extract -> propose -> sync")
    p_night.add_argument("--max-batches", type=_positive_int, default=150)
    p_night.add_argument("--max-items", type=_positive_int, default=12)
    p_night.add_argument("--no-git", action="store_true")

    p_week = sub.add_parser("weekly", help="run scheduled weekly sync -> review -> patterns -> sync")
    p_week.add_argument("--no-git", action="store_true")

    p_sched = sub.add_parser("schedule", help="generate launchd, cron, or systemd templates for this store")
    p_sched.add_argument("kind", choices=("launchd", "cron", "systemd"))
    p_sched.add_argument("--with-distill", action="store_true", help="include nightly and weekly distillation schedules")
    p_sched.add_argument("--out-dir", default=None, help="write generated files into this directory instead of stdout")

    for command in sub.choices.values():
        command.add_argument("--dir", dest="store_dir", default=argparse.SUPPRESS, help="memory store directory")
        command.add_argument("--project", default=argparse.SUPPRESS, metavar="NAME", help="use a separate project store")

    return parser


def _command(store_dir: str | None, *, absolute: bool = False) -> str:
    """Use absolute paths in assistant files, short copyable commands in the terminal."""
    launcher = Path(sys.argv[0])
    if absolute and Path(__file__).resolve().parents[1].is_file():
        command = [sys.executable, str(Path(__file__).resolve().parents[1])]
    elif launcher.suffix == ".pyz":
        command = [sys.executable, str(launcher.resolve())] if absolute else ["python3", sys.argv[0]]
    elif launcher.name == "ai-memory" and Path(__file__).resolve().parents[1].is_file():
        from shutil import which
        on_path = which("ai-memory")
        command = ["ai-memory" if on_path and launcher.samefile(on_path) else str(launcher.resolve())]
    elif launcher.name == "ai-memory" and launcher.parent.joinpath("ai_memory").is_dir():
        if absolute:
            command = [sys.executable, str(launcher.resolve())]
        else:
            command = ["./ai-memory" if launcher.parent == Path(".") else str(launcher)]
    elif launcher.name == "__main__.py":
        checkout = launcher.resolve().parents[1] / "ai-memory"
        if absolute and checkout.is_file():
            command = [sys.executable, str(checkout)]
        else:
            command = [sys.executable if absolute else "python3", "-m", "ai_memory"]
    elif absolute and launcher.name == "ai-memory" and launcher.is_file():
        command = [str(launcher.resolve())]
    else:
        command = ["ai-memory"]
    if store_dir:
        command.extend(("--dir", store_dir))
    return shlex.join(command)


def _recall_args(args: argparse.Namespace) -> list[str]:
    # Forward only recall options. A local --dir must never override the remote store.
    out = ["-k", str(args.k)]
    for flag in ("fast", "deep", "memory_first", "ask"):
        if getattr(args, flag):
            out.append("--" + flag.replace("_", "-"))
    for flag in ("source", "since", "show"):
        value = getattr(args, flag)
        if value is not None:
            out.extend(("--" + flag, value))
    if args.query:
        out.extend(["--", *args.query])
    return out


def main(argv: list[str] | None = None, *, home: Path | None = None) -> int:
    parser = build_parser()
    arguments = sys.argv[1:] if argv is None else argv
    if not arguments:
        parser.print_help()
        return 0
    args = parser.parse_args(arguments)
    try:
        return _run(args, home)
    except sqlite3.Error as exc:
        if "no such module: fts5" in str(exc).lower():
            print("error: SQLite FTS5 is unavailable. Use a Python build with FTS5 enabled.", file=sys.stderr)
        else:
            print(f"error: SQLite: {exc}", file=sys.stderr)
    except subprocess.CalledProcessError as exc:
        print(f"error: {exc.cmd[0]} failed (exit {exc.returncode}). Check permissions and configuration.", file=sys.stderr)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"error: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    return 1


def _run(args: argparse.Namespace, home: Path | None) -> int:
    from ai_memory.config import init_store, load_config, resolve_root

    if args.command == "auto-recall":
        from ai_memory.auto_recall import run

        if args.test is not None and args.apply:
            raise ValueError("Use --test without --apply to preview context.")
        return run(args, resolve_root(args.store_dir, home=home), (home or Path.home()).resolve(),
                   _command(None, absolute=True))

    cmd = _command(args.store_dir)
    if args.command in ("project", "projects") or args.project is not None:
        from ai_memory.projects import prepare_project

        result = prepare_project(args, home=home, command=_command(None, absolute=True), display_command=cmd)
        if result is not None:
            return result
        cmd += " --project " + shlex.quote(args.project)
    if args.command in ("init", "setup"):
        root = resolve_root(args.store_dir, home=home)
        # An assistant may start in another directory without the shell's AI_MEMORY_HOME.
        store_arg = None if root == ((home or Path.home()) / "AI-Memory").resolve() else str(root)
        launcher = _command(store_arg, absolute=True)
        if args.command == "setup":
            from ai_memory.setup import run_setup

            return run_setup(root, home=home, user=args.user, store_only=args.store_only,
                             yes=args.yes, publish=args.publish, command=launcher, display_command=cmd)
        from ai_memory.publish import discover_targets

        existing = (root / "core.md").is_file()
        cfg = init_store(
            root, user_name=args.user, host_name=args.host,
            git_init=args.git, store_only=args.store_only, home=home,
            command=launcher,
        )
        print(f"{'Using existing store' if existing else 'Created store'} at {cfg.root}")
        print(f"  Shared instructions   {cfg.core_path}")
        print(f"  Settings              {cfg.config_path}")
        print(f"  Index sources         {cfg.index_scope}")
        targets = discover_targets(cfg)
        if targets:
            print("\nPublish destinations (unchanged)")
            for t in targets:
                print(f"  {t.name:<22}{cfg.tilde(t.path)}")
        else:
            print("\nNo assistant targets detected. You can add paths to targets in config.json.")
        print("\nSave a note and find it")
        print(f'  {cmd} remember "Store timestamps in UTC"')
        print(f'  {cmd} recall "UTC"')
        print("\nAfter editing core.md, preview what will change")
        print(f"  {cmd} publish --dry-run")
        return 0

    cfg = load_config(args.store_dir, home=home)
    if args.command == "doctor":
        from ai_memory.doctor import diagnose

        rc, lines = diagnose(cfg, cmd)
        print("\n".join(lines))
        return rc
    if not (cfg.core_path.is_file() or cfg.config_path.is_file() or cfg.db_path.is_file()):
        raise ValueError(f"No store at {cfg.root}. Run `{cmd} setup` first.")

    if args.command == "history":
        from ai_memory.history import format_history

        print(format_history(cfg, target=args.target, limit=args.limit))
        return 0

    if args.command in ("undo", "restore"):
        from ai_memory.history import restore

        print(restore(cfg, args.id, target=args.target))
        return 0

    if args.command == "forget":
        from ai_memory.forget import run_forget

        rc, lines = run_forget(cfg, args.phrase, confirm=args.confirm)
        print("\n".join(lines))
        return rc

    if args.command == "remember":
        from ai_memory.notes import remember

        print(remember(cfg, args.text, core=args.core, replaces=args.replaces, command=cmd))
        if args.core:
            print(f"Preview publishing with `{cmd} publish --dry-run`.")
        return 0

    if args.command == "status":
        from ai_memory.sync import render_status

        print("\n".join(render_status(cfg)))
        return 0

    if args.command == "publish":
        from ai_memory.publish import publish_all

        changed, lines = publish_all(cfg, check=args.check, dry_run=args.dry_run)
        print("\n".join(lines))
        return 1 if (args.check and changed) else 0

    if args.command == "index":
        from ai_memory.indexer import index_stats, run_index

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
        from ai_memory.recall import run_recall

        mode = "ranked" if args.ranked else "deep" if args.deep else "fast" if args.fast else "qmd"
        sources = [s.strip() for s in args.source.split(",") if s.strip()] if args.source else None
        if not args.query and not args.show:
            raise ValueError('Enter a query, for example `' + cmd + ' recall "UTC"`, or use --show with a citation.')
        if args.query and args.show:
            raise ValueError("use a query or --show, not both")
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
            local=args.local or args.ranked,
            raw_argv=_recall_args(args),
        )
        if not args.show:
            body, sep, example = output.rpartition("\nai-memory recall --show ")
            if sep:
                local = " --local" if args.local or args.ranked else ""
                output = f"{body}\n{cmd} recall{local} --show {example}"
        print(output)
        return rc

    if args.command == "harvest":
        from ai_memory.harvest import run_harvest

        rc, msg = run_harvest(cfg, baseline=args.baseline)
        print(msg)
        return rc

    if args.command == "review":
        from ai_memory.publish import publish_all
        from ai_memory.review import apply_direct_edit, apply_proposal_items, newest_pending_proposal

        if args.target:
            if args.approve_all or args.file or args.mark_done:
                raise ValueError("--target cannot be combined with --all, --file or --mark-done")
            approved = str(args.approve or "").lower() in ("1", "true", "yes")
            if args.approve and not approved:
                raise ValueError("a direct edit requires --approve true, or omit --approve to preview")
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

        numbers = _parse_int_set(args.approve)
        proposal_path = Path(args.file).expanduser() if args.file else newest_pending_proposal(cfg)
        if args.file and (proposal_path is None or not proposal_path.is_file()):
            raise ValueError(f"proposal file not found: {proposal_path}")
        if not proposal_path:
            print("no pending proposal files in proposals/")
            return 0
        rc, lines = apply_proposal_items(
            cfg,
            proposal_path,
            approve_nums=numbers,
            approve_all=args.approve_all,
            mark_done=args.mark_done,
        )
        print("\n".join(lines))
        if rc == 0 and args.publish and (args.approve or args.approve_all):
            _, pub_lines = publish_all(cfg)
            print("\n".join(pub_lines))
        return rc

    if args.command == "distill":
        from ai_memory.distill import run_distill

        rc, logs = run_distill(
            cfg,
            args.action,
            max_batches=args.max_batches,
            from_date=args.from_date or "",
            max_items=args.max_items,
            dry_run=args.dry_run,
        )
        print("\n".join(logs))
        return rc

    if args.command == "ship":
        from ai_memory.ship import run_ship

        rc, logs = run_ship(cfg, dry_run=args.dry_run)
        print("\n".join(logs))
        return rc

    if args.command == "sync":
        from ai_memory.sync import run_sync

        rc, logs = run_sync(cfg, scheduled=args.scheduled, no_git=args.no_git, no_embed=args.no_embed)
        print("\n".join(logs))
        return rc

    if args.command == "nightly":
        from ai_memory.sync import run_nightly

        rc, logs = run_nightly(cfg, max_batches=args.max_batches, max_items=args.max_items, no_git=args.no_git)
        print("\n".join(logs))
        return rc

    if args.command == "weekly":
        from ai_memory.sync import run_weekly

        rc, logs = run_weekly(cfg, no_git=args.no_git)
        print("\n".join(logs))
        return rc

    if args.command == "schedule":
        from ai_memory.sync import generate_schedule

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
