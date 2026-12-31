# AI Memory

Keep one set of instructions for your coding assistants. Save a decision in plain Markdown, search for it from another tool, and open the exact passage behind a result.

[Download ZIP](https://github.com/jjlien06/ai-memory-oss/archive/refs/heads/main.zip) · [Setup and integrations](docs/guide.md) · [Benchmarks](docs/performance.md) · [MIT license](LICENSE)

**Python 3.10+ · SQLite FTS5 · macOS and Linux.** The default workflow runs offline with the Python standard library. You can use it without a model, an account or a background service.

## Get started

With [pipx](https://pipx.pypa.io/) installed, run this once to put `ai-memory` on your PATH.

```sh
pipx install https://github.com/jjlien06/ai-memory-oss/archive/refs/heads/main.zip
```

**Without an install**, unpack the [source ZIP](https://github.com/jjlien06/ai-memory-oss/archive/refs/heads/main.zip), open a terminal in that folder and use `python3 ai-memory` in place of `ai-memory`. If you have the portable ZIP, open `START-HERE.txt` and use `python3 ai-memory.pyz`. Keep the folder in place so assistants can run the commands saved during setup.

### Save your first decision

```sh
ai-memory init --user "Alex"
ai-memory remember "Store invoice timestamps in UTC."
ai-memory recall "invoice timestamps"
```

The note is now in `~/AI-Memory/topics/notes.md`. Recall shows the matching passage, its file, a dated citation and a ready-to-run command to open the full text. That citation stops resolving if the indexed passage changes.

These commands leave assistant instructions and chat history alone. To keep future indexing limited to your store and any Markdown paths you specify, start with `ai-memory init --store-only`.

### Share a rule across assistants

```sh
ai-memory remember --core "Run the integration tests before proposing a release."
ai-memory publish --dry-run
```

The preview lists the exact files, actions and backup locations. Read `~/AI-Memory/core.md`, including the starter rules, and check the destinations. Then apply the changes.

```sh
ai-memory publish
ai-memory publish --check
```

AI Memory manages one marked block in each instruction file. Local instructions outside the block stay in place. The first update to an existing file saves the original in `~/AI-Memory/.backups/`. Only `core.md` is published. Project notes and transcripts stay out of the block.

### Find a decision from an earlier chat

```sh
ai-memory index
ai-memory recall "deployment checklist" --memory-first
ai-memory recall "deployment" --source claude,codex -k 3
ai-memory doctor
```

By default, `index` scans supported local chat logs and Markdown notes. Run it again after a conversation or manual edit. `remember` and approved edits update keyword search immediately. [Choose what gets read or published](docs/guide.md#choose-what-gets-read-or-published).

| Assistant | Published instructions | Searchable local data |
| --- | --- | --- |
| Claude Code | `~/.claude/CLAUDE.md` | Project JSONL sessions and memory notes |
| Codex | `~/.codex/AGENTS.md` | Active and archived sessions, memory files |
| Gemini / Antigravity | `~/.gemini/GEMINI.md` | Antigravity brain Markdown |
| Hermes | `~/.hermes/SOUL.md` and existing profile files | Local session databases and memory notes |
| DSH | Global memory `core.md` | LCM messages and topic files |
| Other tools | Configured file paths | Configured Markdown globs |

## Keep control of your data

- **Your files are the source of truth.** Edit `core.md` and `topics/*.md` with any editor. A different store can be selected with `--dir` or `AI_MEMORY_HOME`.
- **Treat the store as private.** The local SQLite index contains conversation text. Output redaction is best effort. Changing what gets scanned does not erase previously indexed text.
- **You approve automated suggestions.** Optional distillation creates proposals. Inspect their evidence with `ai-memory review` before applying any. Publishing, Git exchange and SSH shipping have separate effects. [Read the data flow](docs/guide.md#sync-and-schedules) before scheduling sync.

## More

- [Configure search, optional models, proposals, sync and recovery](docs/guide.md)
- [Run the benchmark and compare timings](docs/performance.md)
- [Test the CLI and build a portable download](CONTRIBUTING.md)

Run `ai-memory` to see every command, or `ai-memory COMMAND --help` for its options.
