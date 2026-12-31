# Development

Use Python 3.10 or later with SQLite FTS5. Run from the repository root.

```sh
python3 -m unittest -v
python3 scripts/check_install.py "$PWD/ai-memory"
```

The tests use temporary stores, synthetic conversations and local Git repositories. Model and SSH transports are simulated. Keep transcripts, personal memory files and indexes out of the source checkout, test fixtures and issue reports.

## Build the portable app

```sh
python3 scripts/build_zipapp.py
python3 scripts/check_install.py "$(command -v python3)" "$PWD/dist/ai-memory.pyz"
```

The build writes a self-contained Python archive, its SHA-256 checksum and `ai-memory-portable.zip` under `dist/`. Share the ZIP for a copy with setup instructions, a guide and the license. The executable needs Python and SQLite FTS5 at runtime. From the unpacked directory, check the file with `shasum -a 256 -c ai-memory.pyz.sha256` or `sha256sum -c ai-memory.pyz.sha256`.

## Verify the wheel

Use a fresh virtual environment. Run the check against the installed entry point.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip wheel --no-deps --wheel-dir dist .
python -m pip install --no-deps dist/ai_memory_local-*.whl
python scripts/check_install.py "$(command -v ai-memory)"
```

The check invokes the CLI from outside the repository. It saves notes, reopens citations, indexes a transcript, approves an edit, previews and verifies publication, inspects the backup, syncs locally and checks the generated scheduler entry point.

The [test workflow](.github/workflows/test.yml) runs on Linux and macOS and attaches the portable app, checksum and wheel to the build. It does not publish a release. See [performance measurements](docs/performance.md) for the repeatable indexing and search workload.
