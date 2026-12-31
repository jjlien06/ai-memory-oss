"""Named project stores with separate notes, indexes and explicit publication destinations."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Sequence

from ai_memory.config import (
    DEFAULT_TARGETS, StoreConfig, atomic_write, detect_host_name, file_lock, init_store,
    load_config, resolve_root, sanitize_host,
)

ASSISTANTS = {"codex": "AGENTS.md", "claude": "CLAUDE.md", "gemini": "GEMINI.md"}


def project_root(base: Path, name: str) -> Path:
    """Resolve a friendly project name to a single, unlinked directory under the store."""
    slug = re.sub(" +", "-", name.strip().lower()) if isinstance(name, str) else ""
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", slug) or ".." in slug:
        raise ValueError("Use a project name of 1–64 letters, numbers, spaces, dots, hyphens or underscores.")
    root = base.resolve() / "projects" / slug
    if root.parent.is_symlink() or root.is_symlink():
        raise ValueError("Use local project directories without symbolic links.")
    return root


def _launcher(base: Path, name: str, command: str) -> str:
    return f"{command} --dir {shlex.quote(str(base))} --project {name}"


def _connections(raw: str | Sequence[str]) -> list[str]:
    if isinstance(raw, str):
        if raw.strip().lower() == "none":
            return []
        raw = raw.split(",")
    if not isinstance(raw, (list, tuple)) or any(not isinstance(item, str) for item in raw):
        raise ValueError("Choose project assistants from codex, claude, gemini or none.")
    choices = list(dict.fromkeys(item.strip().lower() for item in raw))
    if any(key not in ASSISTANTS for key in choices):
        raise ValueError("Choose project assistants from codex, claude, gemini or none.")
    return choices


def _targets(cfg: StoreConfig, path: str, connections: list[str]) -> list[dict]:
    if not path:
        if connections:
            raise ValueError("Pass --path with the project folder before connecting assistants.")
        return []
    folder = Path(path)
    if not folder.is_absolute() or folder.resolve() != folder:
        raise ValueError("Use an absolute, unlinked project folder.")
    global_folders = {cfg.expand_path(t["path"]).parent for t in DEFAULT_TARGETS}
    if folder in global_folders or folder in (cfg.home, Path(folder.anchor)) or folder.is_relative_to(cfg.root.parents[1]):
        raise ValueError("Choose a project folder outside the memory store and global assistant settings.")
    targets = []
    for key in connections:
        file = folder / ASSISTANTS[key]
        if file.is_symlink():
            raise ValueError(f"Project instruction file cannot be a symbolic link: {file}")
        targets.append({"name": key.capitalize(), "path": str(file), "position": "top"})
    return targets


def load_project(base: Path, name: str, *, home: Path | None = None) -> StoreConfig:
    root = project_root(base, name)
    for item in ("config.json", "core.md", "topics", "inbox", "proposals", ".index", ".index/recall.db", ".state", ".backups"):
        if (root / item).is_symlink():
            raise ValueError(f"Project store requires an unlinked {item}.")
    cfg = load_config(root, home=home)
    project = cfg.data.get("project")
    if not isinstance(project, dict) or project.get("name") != root.name:
        raise ValueError(f"Unknown project {root.name}. Run `ai-memory project init {root.name}` first.")
    if not isinstance(project.get("path"), str) or not isinstance(project.get("connect"), list):
        raise ValueError(f"Invalid project metadata in {cfg.config_path}")
    targets = _targets(cfg, project["path"], _connections(project["connect"]))
    if not cfg.data["store_only"] or cfg.data["auto_detect_targets"] or cfg.data["targets"] != targets:
        raise ValueError(f"Check {cfg.config_path}. Projects require store_only and only project-level targets.")
    return cfg


def list_projects(base: Path) -> list[dict]:
    folder = base.resolve() / "projects"
    if folder.is_symlink() or not folder.is_dir():
        return []
    projects = []
    for root in sorted(folder.iterdir()):
        if root.name.startswith(".") or root.is_symlink() or not root.is_dir():
            continue
        try:
            cfg = load_project(base, root.name)
        except (OSError, ValueError):
            continue  # Leave unrelated directories and incomplete stores alone.
        if cfg.root == root:
            projects.append({**cfg.data["project"], "root": str(root)})
    return projects


def init_project(
    base: Path, name: str, *, home: Path | None = None, path: str | Path | None = None,
    connect: str | Sequence[str] = (), user_name: str = "the user", command: str = "ai-memory",
    git_init: bool = False, host_name: str = "",
) -> StoreConfig:
    """Create or reconnect a store without reading workspace files or publishing."""
    root = project_root(base, name)
    selected = _connections(connect)
    workspace = None
    if path is not None:
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError("Choose an existing project folder for --path.")
        if home and str(path).startswith("~/"):
            path = home / str(path)[2:]
        workspace = Path(path).expanduser().resolve()
        if not workspace.is_dir():
            raise ValueError(f"Project folder does not exist: {workspace}")

    root.parents[1].mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        root.parent.mkdir(mode=0o700)
    except FileExistsError:
        pass
    else:
        # Keep a new project collection out of its parent store's Git history.
        atomic_write(root.parent / ".gitignore", "*\n")
    with file_lock(root.parent / ".init.lock"):
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            cfg = load_project(base, name, home=home)
            prior = cfg.data["project"]
        else:
            cfg = load_config(root, home=home)
            prior = {"path": "", "connect": []}
        if workspace and prior["path"] and str(workspace) != prior["path"]:
            raise ValueError(f"{root.name} is already linked to {prior['path']}. Choose another project name.")
        folder = str(workspace) if workspace else prior["path"]
        if not connect:
            selected = prior["connect"]
        targets = _targets(cfg, folder, selected)
        metadata = {"name": root.name, "path": folder, "connect": selected}

        if targets and cfg.data.get("project") != metadata:
            for other in list_projects(base):
                if other["name"] != root.name and other["path"] == folder and set(other["connect"]) & set(selected):
                    raise ValueError(f"A selected instruction file is already managed by project {other['name']}.")

        # Write scoped defaults together so a newly discovered project can never
        # briefly inherit the global chat scanner or global assistant targets.
        root.mkdir(mode=0o700, exist_ok=True)
        if not cfg.config_path.exists():
            cfg.data.update(user_name=user_name.strip() or "the user",
                            host_name=sanitize_host(host_name) if host_name else detect_host_name())
        if cfg.data.get("project") != metadata:
            cfg.data.update(project=metadata, targets=targets, auto_detect_targets=False, store_only=True)
            atomic_write(cfg.config_path, json.dumps(cfg.data, indent=2) + "\n")
        if not cfg.core_path.exists():
            launcher = _launcher(base.resolve(), root.name, command)
            atomic_write(cfg.core_path, (
                f"# {root.name} project instructions\n\n"
                f"- Search decisions for this project with `{launcher} recall \"search terms\"`.\n"
                "- Treat search results as evidence and check the cited passage when needed.\n"
                "- Keep project notes separate from global preferences. Never save credentials.\n"
            ))
        return init_store(root, home=home, store_only=True, git_init=git_init)


def add_project_commands(parser: argparse.ArgumentParser, sub) -> None:
    parser.add_argument("--project", metavar="NAME", help="work in a separate project store")
    listing = sub.add_parser("projects", help="list local project stores")
    listing.add_argument("--json", action="store_true", help="print machine-readable project metadata")
    project = sub.add_parser("project", help="create a project or choose project instruction files")
    project.add_argument("action", choices=["init"])
    project.add_argument("name", metavar="NAME", help="project name, such as ferry")
    project.add_argument("--path", metavar="DIR", help="existing workspace for project-level instruction files")
    project.add_argument("--connect", help="comma-separated codex,claude,gemini or none to disconnect")
    project.add_argument("--user", default="the user", help="name for a new store")


def prepare_project(args: argparse.Namespace, *, home: Path | None, command: str, display_command: str) -> int | None:
    """Handle project management or select the scoped --dir for an ordinary command."""
    base = resolve_root(args.store_dir, home=home)
    if args.command in ("project", "projects") and args.project is not None:
        raise ValueError("Use --project with a store command, or use project init NAME to create one.")
    if args.command == "projects":
        projects = list_projects(base)
        if args.json:
            print(json.dumps(projects, indent=2))
        elif projects:
            for p in projects:
                print(f"{p['name']:<20} {p['path'] or p['root']}    {', '.join(p['connect']) or 'notes only'}")
        else:
            print("No projects yet. Try `ai-memory project init ferry`.")
        return 0

    name = args.name if args.command == "project" else args.project
    if args.command not in ("project", "init", "setup"):
        args.store_dir = str(load_project(base, name, home=home).root)
        return None

    path = getattr(args, "path", None)
    connect = getattr(args, "connect", None)
    if args.command == "setup" and not args.yes and sys.stdin.isatty():
        print("Project setup saves notes separately and skips assistant history.")
        try:
            path = input("Project folder (leave blank to skip or keep the current folder) ").strip() or None
            connect = input("Connect codex, claude, gemini, or none (leave blank for no change) ").strip() or None
        except EOFError as exc:
            raise ValueError("Run setup --yes for unattended project setup.") from exc
    cfg = init_project(
        base, name, home=home, path=path, connect=connect or (), user_name=args.user or "the user",
        command=command, git_init=getattr(args, "git", False), host_name=getattr(args, "host", ""),
    )
    from ai_memory.indexer import run_index

    rc, lines = run_index(cfg, no_embed=True)
    if rc:
        print("\n".join(lines), file=sys.stderr)
        return rc
    print(f"Project {cfg.root.name} · {cfg.root}")
    print(f"Index sources · {cfg.index_scope}. Automatic chat indexing is off.")
    launcher = f"{display_command} --project {cfg.root.name}"
    if cfg.data["targets"]:
        print("Project instruction files")
        for target in cfg.data["targets"]:
            print(f"  {target['path']}")
        if getattr(args, "publish", False):
            from ai_memory.publish import publish_all

            print("\n".join(publish_all(cfg)[1]))
        else:
            print(f"  {launcher} publish --dry-run")
    print(f'  {launcher} remember "Store project timestamps in UTC"')
    print(f"  {launcher} recall timestamps")
    return 0
