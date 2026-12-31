# AI Memory

Keep one set of instructions for your coding assistants. Save decisions in Markdown, search past conversations locally and open the exact passage behind a result.

[Download ZIP](https://github.com/jjlien06/ai-memory-oss/archive/refs/heads/main.zip) · [Setup and integrations](docs/guide.md) · [Benchmarks](docs/performance.md) · [MIT license](LICENSE)

**Python 3.10+ · SQLite FTS5 · macOS and Linux.** The default workflow runs offline with the Python standard library. You can use it without a model, an account or a background service.

## Get started

Install the current version from GitHub with one command.

```sh
curl -fsSL https://raw.githubusercontent.com/jjlien06/ai-memory-oss/main/install.sh | sh
```

The [installer](install.sh) writes one executable to `~/.local/bin` without changing your shell or assistant files. If the folder is missing from your PATH, run `export PATH="$HOME/.local/bin:$PATH"` in this terminal.

```sh
ai-memory setup
ai-memory doctor
```

Guided setup starts a new store in `~/AI-Memory`. You can opt into chat search, select detected assistants and preview changes before publishing. Press Enter at every prompt to keep your first run limited to local notes.

**Prefer a ZIP?** Unpack the [source ZIP](https://github.com/jjlien06/ai-memory-oss/archive/refs/heads/main.zip) and run `sh install.sh` in that folder to install offline. To run without installation, use `python3 ai-memory` in place of `ai-memory`. The [portable build](CONTRIBUTING.md#build-the-portable-app) uses `python3 ai-memory.pyz`. Keep the executable in place so assistants can run the commands saved during setup.

### Save your first decision

```sh
ai-memory remember "Store invoice timestamps in UTC."
ai-memory recall "invoice timestamps"
```

The note is now in `~/AI-Memory/topics/notes.md`. Recall shows the matching passage, its file, a dated citation and a ready-to-run command to open the full text. That citation stops resolving if the indexed passage changes.

For a fresh unattended setup without chat import or publication, run `ai-memory setup --yes`.

### Separate your projects

```sh
ai-memory project init atlas
ai-memory --project atlas remember "Keep staging exports for seven days."
ai-memory --project atlas recall --ranked "How long do we keep exports?"
ai-memory projects
```

Each project has its own instructions, notes, history and search index. [Connect a workspace](docs/projects.md) to publish only to its selected files.

### Fix or remove a memory

| Goal | Command |
| --- | --- |
| See recent edits | `ai-memory history` |
| Undo the last edit | `ai-memory undo` |
| Restore the whole file to its state before an edit | `ai-memory restore EDIT_ID` |
| Preview local removal of a phrase | `ai-memory forget "invoice timestamps"` |

[History](docs/history.md) keeps up to 30 versions per file. [Forget](docs/forget.md) requires a separate confirmation. It removes matching lines, passages and versions from the current store. It cannot be undone. Original chats, published copies, backups and Git history remain separate.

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

Run `ai-memory setup` and opt into chat search first. The lower-level `init` command enables chat scans by default unless you pass `--store-only`. Run `index` after a conversation or manual edit. `remember` and approved edits update keyword search immediately. [Choose what gets read or published](docs/guide.md#choose-what-gets-read-or-published).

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
- [Measure local search performance](docs/performance.md)
- [Test the CLI and build a portable download](CONTRIBUTING.md)

Run `ai-memory` to see every command, or `ai-memory COMMAND --help` for its options.
