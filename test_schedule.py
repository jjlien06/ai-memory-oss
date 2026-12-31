"""Parse generated templates without registering any background jobs."""

import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipapp
from pathlib import Path

from ai_memory.config import init_store
from ai_memory.sync import generate_schedule


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        path = self.home / "Team's notes & 80% $HOME"
        self.cfg = init_store(path, home=self.home, host_name="laptop", store_only=True)

    def test_distillation_is_opt_in(self):
        for kind in ("cron", "launchd", "systemd"):
            text = "\n".join(generate_schedule(self.cfg, kind).values())
            self.assertIn("--scheduled", text)
            self.assertNotIn("nightly", text)
            self.assertNotIn("weekly", text)

    def test_cron_quotes_arguments_and_redirection(self):
        crontab = generate_schedule(self.cfg, "cron", include_distill=True)["crontab.txt"]
        rows = crontab.splitlines()
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[2].startswith("30 4 * * 0 "))
        for name, row in zip(("sync", "nightly", "weekly"), rows):
            self.assertNotRegex(row, r"(?<!\\)%")
            argv = shlex.split(row.split(maxsplit=5)[5].replace(r"\%", "%"))
            index = argv.index("--dir")
            self.assertEqual(argv[index + 1:index + 3], [str(self.cfg.root), name])
            self.assertEqual(argv[-3:], [">>", str(self.cfg.state_dir / f"{name}.log"), "2>&1"])

    def test_launchd_escapes_xml_and_sets_weekly_time(self):
        files = generate_schedule(self.cfg, "launchd", include_distill=True)
        plist = plistlib.loads(files["com.ai-memory.weekly.plist"].encode())
        self.assertEqual(plist["ProgramArguments"][-3:], ["--dir", str(self.cfg.root), "weekly"])
        self.assertEqual(plist["StandardOutPath"], str(self.cfg.state_dir / "weekly.log"))
        self.assertEqual(plist["StartCalendarInterval"], {"Weekday": 0, "Hour": 4, "Minute": 30})

    def test_systemd_escapes_specifiers_and_includes_weekly_pair(self):
        files = generate_schedule(self.cfg, "systemd", include_distill=True)
        self.assertEqual(len(files), 6)
        self.assertIn("OnCalendar=Sun *-*-* 04:30:00", files["ai-memory-weekly.timer"])
        for name in ("sync", "nightly", "weekly"):
            unit = files[f"ai-memory-{name}.service"]
            command = unit.split("ExecStart=")[1].strip()
            self.assertIn("80%% $$HOME", command)
            argv = shlex.split(command.replace("%%", "%").replace("$$", "$"))
            index = argv.index("--dir")
            self.assertEqual(argv[index + 1:index + 3], [str(self.cfg.root), name])

    def test_launchers_work_from_an_unrelated_directory(self):
        source = Path(__file__).resolve().parent
        site = self.home / "site"
        shutil.copytree(source / "ai_memory", site / "ai_memory", ignore=shutil.ignore_patterns("__pycache__"))
        archive = self.home / "AI & Memory.pyz"
        zipapp.create_archive(site, archive, main="ai_memory.cli:main")
        # Emulate a console entry point outside site-packages without an installation.
        entry = self.home / "ai-memory"
        shutil.copyfile(site / "ai_memory" / "__main__.py", entry)
        templates = self.home / "templates"
        for launcher in (source / "ai-memory", archive, entry):
            with self.subTest(launcher=launcher):
                module_path = str(site) if launcher == entry else ""
                env = dict(os.environ, HOME=str(self.home), PYTHONPATH=module_path, PYTHONDONTWRITEBYTECODE="1")
                store = ["--dir", str(self.cfg.root)]
                subprocess.run(
                    [sys.executable, str(launcher), *store, "schedule", "launchd", "--out-dir", str(templates)],
                    env=env, cwd=self.home, check=True, capture_output=True,
                )
                plist = plistlib.loads((templates / "com.ai-memory.sync.plist").read_bytes())
                argv = plist["ProgramArguments"]
                expected = ["-m", "ai_memory"] if launcher == entry else [str(launcher)]
                self.assertEqual(argv, [sys.executable, *expected, *store, "sync", "--scheduled"])
                # Run a read-only command through exactly the launcher written to the template.
                result = subprocess.run(
                    [*argv[:-2], "status"], env=env, cwd=templates, check=True, text=True, capture_output=True
                )
                self.assertIn(str(self.cfg.root), result.stdout)
