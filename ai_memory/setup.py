"""Guide a first run without importing chat history or publishing by default."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from ai_memory.config import StoreConfig, atomic_write, file_lock, init_store, load_config
from ai_memory.indexer import run_index
from ai_memory.publish import Target, discover_targets, publish_all


def _confirm(question: str) -> bool | None:
    while True:
        answer = input(f"{question} [y/N] ").strip().lower()
        if not answer:
            return None
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Enter yes or no.")


def _save(cfg: StoreConfig, **preferences: object) -> None:
    """Update only explicit choices, keeping custom settings and concurrent edits intact."""
    if all(cfg.data.get(key) == value for key, value in preferences.items()):
        return
    with file_lock(cfg.state_dir / "writer.lock"):
        if load_config(cfg.root, home=cfg.home).data != cfg.data:
            raise ValueError("Settings changed during setup. Review config.json and retry.")
        path = cfg.config_path.resolve()
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw.update(preferences)
        atomic_write(path, json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
        cfg.data.update(preferences)


def _choose(cfg: StoreConfig, targets: list[Target]) -> list[Target] | None:
    """Return None to keep previous choices, or an empty list to disconnect every file."""
    offer_detection = not cfg.data["auto_detect_targets"]
    while True:
        if targets:
            for i, target in enumerate(targets, 1):
                print(f"  {i}. {target.name:<22} {cfg.tilde(target.path)}")
        else:
            print("No assistant files detected. You can add a custom instruction file.")
        if offer_detection:
            print("Type detect to look for other installed assistants.")
        if cfg.data["targets"]:
            print("Enter keeps saved destinations. Type none to disconnect all without editing their files.")
        answer = input("Choose by number (comma-separated), all, + for a custom path, or none [skip] ").strip().lower()
        if answer in ("", "skip", "n", "no"):
            return None
        if answer == "none":
            return []
        if answer in ("a", "all"):
            return targets or None
        if answer == "detect" and offer_detection:
            detected = discover_targets(replace(cfg, data={**cfg.data, "auto_detect_targets": True}))
            paths = {target.path for target in targets}
            targets.extend(target for target in detected if target.path not in paths)
            offer_detection = False
            continue
        if answer in ("+", "add"):
            raw = input("Instruction file path (absolute or ~/...) ").strip()
            if not raw:
                continue
            if not raw.startswith("~/") and not Path(raw).is_absolute():
                print("Use an absolute path or one starting with ~/.")
                continue
            path = cfg.expand_path(raw)
            if not path.parent.is_dir() or path.is_dir():
                print("Choose a file in an existing directory.")
            elif not any(t.path == path for t in targets):
                targets.append(Target(path.name, path, "top"))
            continue
        try:
            numbers = {int(part) for part in answer.replace(",", " ").split()}
        except ValueError:
            numbers = set()
        if numbers and min(numbers) >= 1 and max(numbers) <= len(targets):
            return [target for i, target in enumerate(targets, 1) if i in numbers]
        print("Choose a number from the list or press Enter to skip.")


def _connect(cfg: StoreConfig, *, yes: bool, publish: bool, detect: bool) -> None:
    print("\n2. Connect assistants")
    if yes and not publish:
        print("Skipped. No assistant files changed.")
        return
    print("Only core.md is published. Local rules outside its managed block stay in place.")
    # Discovery is only a list of candidates. The saved config always uses explicit destinations.
    candidates = replace(cfg, data={**cfg.data, "auto_detect_targets": detect})
    try:
        targets = discover_targets(candidates)
    except ValueError as exc:
        if publish or not cfg.data["targets"]:
            raise
        # A removed assistant may leave a configured path whose directory no longer exists.
        print(exc)
        answer = input("Type none to disconnect all destinations or press Enter to keep saved paths. ")
        if answer.strip().lower() == "none":
            _save(cfg, targets=[])
            print("Disconnected all destinations. Previously published instructions remain in their files.")
        return
    if not publish:
        selection = _choose(candidates, targets)
        if selection is None:
            print("Skipped. No assistant files changed.")
            return
        if not selection:
            _save(cfg, targets=[])
            print("No assistants connected. Previously published instructions remain in their files.")
            return
        targets = selection
    if not targets:
        print("No assistant files selected. Add paths under targets in config.json or rerun setup.")
        return

    # Freeze the preview so assistants discovered later are never silently added to this run.
    chosen = [{"name": t.name, "path": cfg.tilde(t.path), "position": t.position} for t in targets]
    preview = replace(cfg, data={**cfg.data, "targets": chosen, "auto_detect_targets": False})
    core = cfg.core_path.read_bytes()
    destinations = [t.path.resolve() for t in targets]
    changed, lines = publish_all(preview, dry_run=True)
    print("\n".join(lines))
    if not yes:
        if not publish and cfg.data["targets"]:
            print("Previously saved targets stay configured. Only the selected files will be updated now.")
        question = "Publish core.md?" if publish else "Save this selection and publish core.md?"
        if not _confirm(question):
            print("Skipped. No assistant files changed.")
            return
    if cfg.core_path.read_bytes() != core or destinations != [t.path.resolve() for t in targets]:
        raise ValueError("The source or destination changed after the preview. Rerun setup to review it.")
    saved = list(cfg.data["targets"])
    paths = {cfg.expand_path(spec["path"]) for spec in saved}
    saved.extend(spec for spec in chosen if cfg.expand_path(spec["path"]) not in paths)
    _save(cfg, targets=saved)
    if changed:
        _, lines = publish_all(preview)
        print("\n".join(lines))


def run_setup(
    root: Path,
    *,
    home: Path | None,
    user: str | None,
    store_only: bool,
    yes: bool,
    publish: bool,
    command: str,
    display_command: str | None = None,
) -> int:
    print(f"AI Memory setup · {root}\n\n1. Set up local search")
    existing = (root / "config.json").is_file()
    try:
        if not existing and user is None and not yes:
            user = input("What name should assistants use? (optional) ").strip()
        cfg = init_store(
            root, home=home, user_name=user or "the user", store_only=not existing,
            auto_detect_targets=False, command=command,
        )
        # Default to no new destinations even if input is interrupted or indexing fails.
        # An unattended rerun must honor a previous decision to disconnect all assistants.
        detect = not existing or cfg.data["auto_detect_targets"] or (not yes and not cfg.data["targets"])
        _save(cfg, auto_detect_targets=False)
        command = display_command or command
        if existing:
            print(f"Using existing settings for {cfg.user_name}.")
        print(f"Shared instructions live in {cfg.core_path}.")

        history = False if store_only else None
        if not yes and not store_only:
            print("Optional history search saves a local copy of chats, which can include private information.")
            if not cfg.data["store_only"]:
                print("History is enabled. Enter skips it now and keeps your settings. No disables future scans.")
            history = _confirm("Include assistant notes and chat history now and on future scans?")
        if history is not None:
            _save(cfg, store_only=not history)
        if not history and cfg.db_path.exists():
            print("Previously indexed records remain searchable.")

        # Unattended setup must not inherit an existing store's broader scan scope.
        scan = cfg if history else replace(cfg, data={**cfg.data, "store_only": True, "extra_markdown_globs": []})
        print(f"Indexing {scan.index_scope} locally…", flush=True)
        rc, lines = run_index(scan, no_embed=True)
        if rc:
            print("\n".join(lines))
            print(f"Check setup with {command} doctor")
            return rc
        _connect(cfg, yes=yes, publish=publish, detect=detect)
    except EOFError as exc:
        raise ValueError(f"Setup needs input. Use {command} setup --yes for an unattended local setup.") from exc

    print("\n3. Start using AI Memory")
    print(f'  {command} remember "Use UTC for project timestamps"')
    print(f'  {command} recall "timestamps"')
    return 0
