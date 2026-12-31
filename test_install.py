"""Run the shell installer entirely inside an isolated home with a fake curl."""

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from ai_memory import __version__

ROOT = Path(__file__).resolve().parent
SHELL = shutil.which("sh")


@unittest.skipUnless(SHELL and os.name == "posix", "installer requires a POSIX shell")
class InstallerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        self.home = base / "Alex's files"
        self.home.mkdir()
        self.target = self.home / ".local/bin/ai-memory"
        tools = base / "tools"
        tools.mkdir()
        (tools / "python3").symlink_to(sys.executable)
        curl = tools / "curl"
        curl.write_text(
            """#!/usr/bin/env python3
import sys
from pathlib import Path
home = Path.home()
(home / "curl.args").write_text("\\n".join(sys.argv))
Path(sys.argv[sys.argv.index("--output") + 1]).write_bytes((home / "source.zip").read_bytes())
""", encoding="utf-8")
        curl.chmod(0o755)
        self.env = {"HOME": str(self.home), "PATH": str(tools), "TMPDIR": str(base)}

    def install(self, *, piped=False, success=True):
        script = ROOT / "install.sh"
        result = subprocess.run(
            [SHELL] if piped else [SHELL, str(script)],
            input=script.read_text(encoding="utf-8") if piped else None,
            env=self.env, cwd=self.home, text=True, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode == 0, success, result.stderr + result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        return result.stdout if success else result.stderr

    def test_offline_install_and_missing_path_guidance(self):
        output = self.install()
        self.assertFalse((self.home / "curl.args").exists())
        self.assertEqual(list(self.home.iterdir()), [self.home / ".local"])
        self.assertEqual(list(self.target.parent.iterdir()), [self.target])
        self.assertIn(f'export PATH={shlex.quote(str(self.target.parent))}:"$PATH"', output)
        for command in ("setup", "doctor"):
            self.assertIn(f"{shlex.quote(str(self.target))} {command}", output)
        version = subprocess.check_output([self.target, "--version"], env=self.env, cwd=self.home, text=True)
        self.assertEqual(version.strip(), f"ai-memory {__version__}")
        subprocess.run(
            [self.target, "setup", "--yes", "--store-only", "--user", "Alex"],
            env=self.env, cwd=self.home, check=True, capture_output=True, timeout=30,
        )
        self.assertTrue((self.home / "AI-Memory/core.md").is_file())
        with zipfile.ZipFile(self.target) as app:
            for module in ("setup", "projects", "history", "retrieval", "forget"):
                self.assertTrue(app.read(f"ai_memory/{module}.py"))

    def test_custom_directory_update_and_interrupted_download(self):
        directory = self.home / "my tools"
        self.env.update(AI_MEMORY_BIN_DIR=str(directory), PATH=f"{directory}:{self.env['PATH']}")
        self.assertIn("  ai-memory setup", self.install())
        self.assertNotIn("export PATH=", self.install())
        self.assertFalse(self.target.exists())
        target = directory / "ai-memory"
        before = target.read_bytes()
        (self.home / "source.zip").write_bytes(b"truncated")
        self.assertIn("install failed", self.install(piped=True, success=False))
        self.assertEqual(target.read_bytes(), before)
        self.assertEqual(list(directory.iterdir()), [target])

    def test_piped_installer_uses_github_archive_even_in_unrelated_checkout(self):
        local = self.home / "scripts"
        local.mkdir()
        (local / "build_zipapp.py").write_text("raise SystemExit('wrong builder')", encoding="utf-8")
        files = [ROOT / "scripts/build_zipapp.py", ROOT / "LICENSE"]
        for folder in ("ai_memory", "docs"):
            files.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        with zipfile.ZipFile(self.home / "source.zip", "w") as archive:
            for path in files:
                archive.write(path, f"ai-memory-oss-main/{path.relative_to(ROOT).as_posix()}")
        self.install(piped=True)
        self.assertIn(
            "https://codeload.github.com/jjlien06/ai-memory-oss/zip/refs/heads/main",
            (self.home / "curl.args").read_text(encoding="utf-8"),
        )
        self.assertTrue(os.access(self.target, os.X_OK))

    def test_existing_files_and_links_are_never_replaced(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b"keep me")
        self.assertIn("Refusing to replace", self.install(success=False))
        self.assertEqual(self.target.read_bytes(), b"keep me")
        self.target.unlink()
        self.target.symlink_to("missing-app")
        self.assertIn("Refusing to replace", self.install(success=False))
        self.assertTrue(self.target.is_symlink())

    def test_missing_python_fails_before_creating_any_files(self):
        self.env["PATH"] = str(self.home)
        self.assertIn("Python 3.10+", self.install(success=False))
        self.assertEqual(list(self.home.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
