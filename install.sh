#!/bin/sh
# From a source checkout: sh install.sh
# From GitHub: curl -fsSL https://raw.githubusercontent.com/jjlien06/ai-memory-oss/main/install.sh | sh

# Keep the entry point last so a partial download cannot start the install.
install_ai_memory() {
    if ! command -v python3 >/dev/null 2>&1; then
        echo 'AI Memory needs Python 3.10+ with SQLite FTS5. Put python3 on PATH and retry.' >&2
        exit 1
    fi
    python3 -I - "$0" "$@" <<'PY'
import sys


def fail(message):
    raise SystemExit("AI Memory install failed. " + message)


if sys.version_info < (3, 10):
    fail("Python 3.10+ is required. Put a newer python3 on PATH and retry.")
if len(sys.argv) != 2:
    fail("Usage: sh install.sh (set AI_MEMORY_BIN_DIR to choose the destination).")
try:
    import sqlite3
    db = sqlite3.connect(":memory:")
    db.execute("CREATE VIRTUAL TABLE probe USING fts5(text)")
    db.close()
except ImportError:
    fail("Install a Python build that includes SQLite.")
except sqlite3.Error:
    fail("Use Python 3.10+ with SQLite FTS5 enabled and retry.")

import os
import shlex
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

SOURCE = "https://codeload.github.com/jjlien06/ai-memory-oss/zip/refs/heads/main"
MARKER = b"Installed by jjlien06/ai-memory-oss/install.sh"


def run(command, action):
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip().splitlines()
        fail(action + " failed. " + (detail[-1] if detail else "Check permissions and retry."))
    return result.stdout.strip()


def source_tree(work):
    # Piped installs must never run build scripts from the current directory.
    launcher = Path(sys.argv[1])
    if launcher.suffix == ".sh":
        return launcher.resolve().parent
    if not shutil.which("curl"):
        fail("Download the source ZIP from GitHub, extract it and run sh install.sh.")
    archive = work / "source.zip"
    print("Downloading AI Memory from GitHub…", flush=True)
    run(["curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
         "--output", archive, SOURCE], "GitHub download")
    with zipfile.ZipFile(archive) as source:
        source.extractall(work)
    return work / "ai-memory-oss-main"


def check_destination(target):
    if not target.is_symlink():
        if not target.exists():
            return False
        if target.is_file() and zipfile.is_zipfile(target):
            with zipfile.ZipFile(target) as current:
                if current.comment == MARKER:
                    return True
    fail(f"Refusing to replace {target}. Set AI_MEMORY_BIN_DIR to choose another directory.")


def install():
    selected = os.environ.get("AI_MEMORY_BIN_DIR") or Path.home() / ".local" / "bin"
    directory = Path(selected).expanduser().absolute()
    target = directory / "ai-memory"
    directory.mkdir(parents=True, exist_ok=True)
    updating = check_destination(target)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".ai-memory-") as tmp:
        work = Path(tmp)
        builder = source_tree(work) / "scripts" / "build_zipapp.py"
        if not builder.is_file():
            fail("Extract the full source ZIP before running sh install.sh.")
        staged = work / "ai-memory.pyz"
        run([sys.executable, "-I", builder, "--output", staged], "Building AI Memory")
        with zipfile.ZipFile(staged, "a") as app:
            app.comment = MARKER
        version = run([staged, "--version"], "Checking the new executable")
        if updating and check_destination(target):
            staged.replace(target)
        else:
            # Atomic create without clobbering a file placed here during the build.
            os.link(staged, target)

    print(f"Installed {version} at {target}")
    print("Your shell settings and assistant files are unchanged.")
    command = "ai-memory"
    on_path = shutil.which(command)
    if not on_path or not target.samefile(on_path):
        command = shlex.quote(str(target))
        if on_path:
            print(f"Your current PATH finds {on_path} first.")
        print("\nTo use the short command in this shell, run")
        print(f'  export PATH={shlex.quote(str(directory))}:"$PATH"')
    print(f"\nStart guided setup\n  {command} setup")
    print(f"\nCheck your installation\n  {command} doctor")


try:
    install()
except (OSError, RuntimeError, subprocess.SubprocessError, zipfile.BadZipFile) as exc:
    fail(str(exc))
PY
}
install_ai_memory "$@"
