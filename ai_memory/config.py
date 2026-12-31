"""Configuration, filesystem helpers, locking, redaction, and store initialization."""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

SECRET_RE = re.compile(
    r"sk-[A-Za-z0-9_-]{12,}"
    r"|(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{12,}"
    r"|(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|\b\d{3}-\d{2}-\d{4}\b"
    r"|(?i:\bbearer(?:\s*[:=]\s*|\s+)\S+)"
    r"""|(?i:password|passwd|api[_ -]?key|secret|token)["']?\s*[:=]\s*(?:"[^"\n]*"|'[^'\n]*'|\S+)"""
)
PRIVATE_KEY_RE = re.compile(
    r"(?s)-----BEGIN [^\n]*PRIVATE KEY-----.*?(?:-----END [^\n]*PRIVATE KEY-----|\Z)"
)
SENSITIVE_RE = re.compile(
    r"(?i)\b(ssn|social security|passport|routing number|account number|password|passwd)\b"
)
PRIVATE_LIFE_RE = re.compile(
    r"(?i)\b(dating|on a date|romanc\w*|romantic|crush|girlfriend|boyfriend|flirt\w*|hook ?up|breakup|"
    r"relationship with|feelings for|therap\w+|diagnos\w+|medication)\b"
)

DEFAULT_TARGETS: list[dict[str, str]] = [
    {"name": "Claude Code", "path": "~/.claude/CLAUDE.md", "position": "top"},
    {"name": "Codex", "path": "~/.codex/AGENTS.md", "position": "top"},
    {"name": "Gemini / Antigravity", "path": "~/.gemini/GEMINI.md", "position": "top"},
    {"name": "DSH", "path": "~/.dsh/soul-md/memory/global/core.md", "position": "top"},
    {"name": "Hermes", "path": "~/.hermes/SOUL.md", "position": "bottom"},
]

DEFAULT_HARVEST_SOURCES: list[dict[str, Any]] = [
    {"platform": "Claude Code", "globs": [".claude/CLAUDE.md", ".claude/projects/*/memory/*.md"]},
    {"platform": "Codex", "globs": [".codex/AGENTS.md", ".codex/memories/memory_summary.md", ".codex/memories/MEMORY.md"]},
    {"platform": "Gemini / Antigravity", "globs": [".gemini/GEMINI.md"]},
    {"platform": "Hermes", "globs": [".hermes/memories/*.md", ".hermes/profiles/*/memories/*.md"]},
    {"platform": "DSH", "globs": [".dsh/soul-md/memory/*/core.md", ".dsh/soul-md/memory/*/topics/*.md"]},
]

DEFAULT_CONFIG: dict[str, Any] = {
    "user_name": "the user",
    "host_name": "",
    "git_branch": "main",
    "max_core_chars": 6000,
    "index_mode": "auto",  # "auto" | "keyword"
    "ollama_host": "http://127.0.0.1:11434",
    "embed_model": "qwen3-embedding:0.6b",
    "embed_dims": 512,
    "llm_url": "http://127.0.0.1:11434",
    "llm_model": "",
    "llm_api_key_env": "",
    "enable_qmd": False,
    "qmd_index": "ai-memory",
    "targets": [],
    "extra_markdown_globs": [],
    "remote": {
        "host": "",
        "ssh_key": "",
        "remote_dir": "~/AI-Memory",
        "remote_bin": "ai-memory",
        "first_ts": "",
        "batch_size": 5000,
        "max_batches": 3,
    },
}

STARTER_CORE = """# Shared AI Memory (core)

Source of truth: this repository's `core.md` (published into each assistant's instruction file via `ai-memory publish`).
Keep this file compact (under ~5,000 characters) so every turn stays lean; put deeper reference notes in `topics/`.

## Profile
- Name: {user_name}
- Primary stack / environment: (fill in your OS, editors, and main languages)

## Standing rules
- Keep replies concise and direct; report verified results over guesses.
- Ask before destructive or hard-to-reverse actions (deletions, force pushes, installs).
- Never write secrets, API keys, or credentials into memory files or chat replies.

## Recall and upkeep
- Search past AI conversations and notes across tools: `ai-memory recall "question"` (`--show #id@fingerprint` for full text).
- To update shared instructions everywhere: edit `core.md` or `topics/`, then run `ai-memory publish`.
- To review extracted memory proposals: run `ai-memory review` (or inspect the newest pending file in `proposals/`).
"""

STARTER_PROJECTS = """# Projects & Repo Notes

Put repo-specific paths, build commands, and gotchas here. Read on demand.
"""

STARTER_GITIGNORE = """.index/
.state/
.backups/
__pycache__/
*.pyc
.DS_Store
"""


def redact(text: str | None) -> str:
    """Best-effort redaction of common secret/credential patterns."""
    if not text:
        return ""
    out = PRIVATE_KEY_RE.sub("[redacted]", text)
    return SECRET_RE.sub("[redacted]", out)


def sanitize_host(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")
    return slug or "host"


def detect_host_name() -> str:
    return sanitize_host(socket.gethostname().split(".")[0])


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def file_lock(path: Path, *, blocking: bool = True):
    """Advisory lock on Unix; no-op fallback if fcntl is unavailable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a", encoding="utf-8")
    try:
        if fcntl is not None:
            flags = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), flags)
        yield fh
    finally:
        try:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            fh.close()


@dataclass
class StoreConfig:
    root: Path
    home: Path = field(default_factory=Path.home)
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def core_path(self) -> Path:
        return self.root / "core.md"

    @property
    def topics_dir(self) -> Path:
        return self.root / "topics"

    @property
    def inbox_dir(self) -> Path:
        return self.root / "inbox"

    @property
    def proposals_dir(self) -> Path:
        return self.root / "proposals"

    @property
    def index_dir(self) -> Path:
        return self.root / ".index"

    @property
    def db_path(self) -> Path:
        return self.index_dir / "recall.db"

    @property
    def state_dir(self) -> Path:
        return self.root / ".state"

    @property
    def backups_dir(self) -> Path:
        return self.root / ".backups"

    @property
    def config_path(self) -> Path:
        return self.root / "config.json"

    @property
    def user_name(self) -> str:
        return str(self.data.get("user_name") or "the user").strip()

    @property
    def host_name(self) -> str:
        configured = str(self.data.get("host_name") or "").strip()
        return sanitize_host(configured) if configured else detect_host_name()

    @property
    def git_branch(self) -> str:
        return str(self.data.get("git_branch") or "main").strip()

    @property
    def max_core_chars(self) -> int:
        return int(self.data.get("max_core_chars") or 6000)

    @property
    def index_mode(self) -> str:
        mode_file = self.index_dir / "mode"
        if mode_file.exists():
            val = mode_file.read_text(encoding="utf-8").strip()
            if val:
                return val
        return str(self.data.get("index_mode") or "auto").strip()

    @property
    def ollama_host(self) -> str:
        return (os.environ.get("OLLAMA_HOST") or str(self.data.get("ollama_host") or "http://127.0.0.1:11434")).rstrip("/")

    @property
    def embed_model(self) -> str:
        if os.environ.get("AI_MEMORY_EMBED_MODEL"):
            return os.environ["AI_MEMORY_EMBED_MODEL"].strip()
        model_file = self.index_dir / "model"
        if model_file.exists():
            val = model_file.read_text(encoding="utf-8").strip()
            if val:
                return val
        return str(self.data.get("embed_model") or "qwen3-embedding:0.6b").strip()

    @property
    def embed_dims(self) -> int:
        return int(self.data.get("embed_dims") or 512)

    @property
    def llm_url(self) -> str:
        if os.environ.get("AI_MEMORY_LLM"):
            return os.environ["AI_MEMORY_LLM"].rstrip("/")
        llm_file = self.index_dir / "llm"
        if llm_file.exists():
            val = llm_file.read_text(encoding="utf-8").strip()
            if val:
                return val.rstrip("/")
        return str(self.data.get("llm_url") or "http://127.0.0.1:11434").rstrip("/")

    @property
    def llm_model(self) -> str:
        if os.environ.get("AI_MEMORY_LLM_MODEL"):
            return os.environ["AI_MEMORY_LLM_MODEL"].strip()
        return str(self.data.get("llm_model") or "").strip()

    @property
    def llm_api_key(self) -> str:
        env_name = str(self.data.get("llm_api_key_env") or "").strip()
        return os.environ.get(env_name, "").strip() if env_name else ""

    @property
    def enable_qmd(self) -> bool:
        return bool(self.data.get("enable_qmd", False))

    @property
    def qmd_index(self) -> str:
        return str(self.data.get("qmd_index") or "ai-memory").strip()

    @property
    def remote(self) -> dict[str, Any]:
        raw = dict(DEFAULT_CONFIG["remote"])
        if isinstance(self.data.get("remote"), dict):
            raw.update(self.data["remote"])
        # Back-compat with a plain .index/remote file
        rfile = self.index_dir / "remote"
        if not raw.get("host") and rfile.exists():
            raw["host"] = rfile.read_text(encoding="utf-8").strip()
        return raw

    def expand_path(self, raw: str) -> Path:
        if raw.startswith("~/"):
            return self.home / raw[2:]
        if raw == "~":
            return self.home
        p = Path(raw)
        return p if p.is_absolute() else (self.root / p)

    def tilde(self, path: str | Path) -> str:
        s = str(path)
        h = str(self.home)
        return "~" + s[len(h):] if s.startswith(h) else s


def resolve_root(explicit: str | Path | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    if os.environ.get("AI_MEMORY_HOME"):
        return Path(os.environ["AI_MEMORY_HOME"]).expanduser().resolve()
    return (Path.home() / "AI-Memory").resolve()


def load_config(root: str | Path | None = None, *, home: Path | None = None) -> StoreConfig:
    root_path = resolve_root(root)
    merged: dict[str, Any] = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg_path = root_path / "config.json"
    if cfg_path.exists():
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            for k, v in loaded.items():
                if k == "remote" and isinstance(v, dict):
                    merged["remote"].update(v)
                else:
                    merged[k] = v
    return StoreConfig(root=root_path, home=(home or Path.home()).resolve(), data=merged)


def init_store(
    root: Path,
    *,
    user_name: str = "the user",
    host_name: str = "",
    git_init: bool = False,
    home: Path | None = None,
) -> StoreConfig:
    root = root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    for sub in ("topics", "inbox", "inbox/processed", "proposals", ".index", ".state", ".backups"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    cfg_data = json.loads(json.dumps(DEFAULT_CONFIG))
    cfg_data["user_name"] = user_name.strip() or "the user"
    cfg_data["host_name"] = sanitize_host(host_name) if host_name.strip() else detect_host_name()

    cfg_path = root / "config.json"
    if not cfg_path.exists():
        atomic_write(cfg_path, json.dumps(cfg_data, indent=2) + "\n")

    core_path = root / "core.md"
    if not core_path.exists():
        atomic_write(core_path, STARTER_CORE.format(user_name=cfg_data["user_name"]))

    projects_path = root / "topics" / "projects.md"
    if not projects_path.exists():
        atomic_write(projects_path, STARTER_PROJECTS)

    gi_path = root / ".gitignore"
    if not gi_path.exists():
        atomic_write(gi_path, STARTER_GITIGNORE)

    if git_init and not (root / ".git").exists():
        branch = cfg_data["git_branch"]
        subprocess.run(["git", "init", "-b", branch], cwd=root, check=True, capture_output=True)
        subprocess.run(
            ["git", "add", "core.md", "topics/projects.md", "config.json", ".gitignore"],
            cwd=root,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=AI-Memory",
                "-c",
                "user.email=ai-memory@localhost",
                "commit",
                "-m",
                "Initialize AI-Memory store",
            ],
            cwd=root,
            check=True,
            capture_output=True,
        )

    return load_config(root, home=home)
