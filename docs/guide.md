# Setup and integrations

[Quickstart](https://github.com/jjlien06/ai-memory-oss#readme) · [Performance](https://github.com/jjlien06/ai-memory-oss/blob/main/docs/performance.md)

## First run

Run `ai-memory setup` to create a library and choose what to index. On a new store, pressing Enter at each prompt keeps chat history out of search and leaves assistant files unchanged. To connect assistants, select their numbers, type `all` or use `+` to add a file. Check the destinations and confirm publication. Setup remembers the selection. Run setup again and choose `detect` to find additional assistants. To remove a destination, edit `targets` in the store's `config.json`.

Press Enter to preserve previously saved destinations, or type `none` to disconnect all. This stops future publication and silences automatic recall for those assistants. Published text and installed hook entries remain on disk. Setup will never add a newly installed assistant during a later sync. On upgrade from 0.4.0 or earlier, existing explicit destinations stay connected. Rerun setup to approve any destinations that relied on automatic discovery.

For automation, `ai-memory setup --yes` indexes just the store on this run and skips publication. Add `--store-only` to disable future automatic chat scans in an existing store. On a new store `--yes --publish` approves all detected destinations without prompting. On a previously configured store it respects the saved selection, including an empty one.

The [installer](https://github.com/jjlien06/ai-memory-oss/blob/main/install.sh) also works offline from the extracted source folder with `sh install.sh`. Set `AI_MEMORY_BIN_DIR` to change the destination. Run the installer again to update its executable. For [pipx](https://pipx.pypa.io/), use `pipx install https://github.com/jjlien06/ai-memory-oss/archive/refs/heads/main.zip` instead.

## Choose what gets read or published

The default store is `~/AI-Memory`. Use `--dir` before or after the command to override `AI_MEMORY_HOME`. A separate store changes where data lives. It still uses your home directory for assistant discovery.

```sh
export AI_MEMORY_HOME="$HOME/Work Notes"
ai-memory init --store-only
ai-memory doctor
```

Use `--store-only` when creating a store to skip automatic chat and tool-note collection in `index` and `harvest`. To change an existing store, edit its `config.json`. Repeating `init` preserves existing files. The settings below are an excerpt to merge into that file.

```json
{
  "store_only": true,
  "extra_markdown_globs": ["~/work/decisions/**/*.md"],
  "auto_detect_targets": false,
  "targets": [
    {"name": "Project rules", "path": "~/work/service/AGENTS.md", "position": "top"}
  ]
}
```

- `store_only` still includes `core.md`, `topics/*.md` and your explicit Markdown globs. It doesn't disable publishing, SSH, model calls you request, or access to old indexed data. Use a new store to start with a clean index.
- Guided setup disables `auto_detect_targets` and saves an explicit list. The lower-level `init` command still enables automatic discovery when creating a store. To disable publication, set `auto_detect_targets` to false and `targets` to an empty list.
- A relative path starts at the store. A leading `~/` starts at your home. Custom target directories must exist. Placement can be `top` or `bottom` on first insertion. An existing block keeps its position.
- A project instruction file may be tracked in a shared repository. Review the preview and your Git diff before committing it.
- If two stores publish to the same file, the later publish replaces the earlier block. Give separate projects distinct targets.

Run `ai-memory doctor` after changing settings. It probes FTS5 and checks your store and publish destinations locally. It does not verify model servers or SSH connections.

The starter instructions use the executable and custom store paths available during setup. If you move a portable app or sync between machines with different paths, edit the commands in `core.md` and regenerate any schedules. For a consistent command across computers, install the CLI on each machine with pipx.

## Automatic recall

To give [Codex](https://developers.openai.com/codex/hooks) or [Claude Code](https://code.claude.com/docs/en/hooks) relevant notes before it answers, first select that assistant in `ai-memory setup`. The following example tests a prompt locally, previews the hook and finally enables it.

```sh
ai-memory remember "Store invoice timestamps in UTC."
ai-memory auto-recall codex --test "What timezone do invoices use for timestamps?"
ai-memory auto-recall codex
ai-memory auto-recall codex --apply
```

Use `claude` for Claude Code. The command adds a two-second `UserPromptSubmit` hook to `~/.codex/hooks.json` or `~/.claude/settings.json`. It keeps other settings and hooks and rewrites the JSON formatting. Only the standard user directories are supported. Restart the assistant and approve the hook if prompted. For Codex, review the hook in `/hooks`. The assistant decides how to use the context.

**Privacy.** The hook reads the prompt on standard input, runs local keyword search and returns up to three relevant timestamped entries of up to 400 characters each from `topics/notes.md`. These excerpts become part of the assistant’s model context and may leave the device through that assistant. Keep sensitive material out of that file. Chat transcripts, other Markdown files and history snapshots are excluded. AI Memory does not persist the prompt or call a model from the hook. If no note matches, the store is busy or the event is invalid, the hook adds nothing.

A global hook applies outside workspaces linked to [projects](projects.md) in that store. To enable one project, connect the assistant with `project init atlas --path . --connect codex`, then run `ai-memory --project atlas auto-recall codex --apply`. Test from inside the linked folder. The most specific linked workspace wins. Without a matching project hook, no global notes are supplied there.

To remove a hook, use the same executable and store that installed it. Preview with `ai-memory auto-recall codex --disable`, then add `--apply`. Include `--project atlas` for the project hook. Remove hooks before moving or uninstalling the executable.

## Search and verify

`ai-memory index` updates a local SQLite FTS5 database. It uses byte offsets for append-only JSONL sessions and file metadata for unchanged Markdown. Search gives priority to passages containing all search terms before filling remaining slots with partial matches. Copied messages with identical text are collapsed.

```sh
ai-memory index --stats
ai-memory recall "release checklist" --source memory --since 2026-01-01
ai-memory recall "migration" --memory-first -k 4
ai-memory recall --ranked "Where did we store the deployment manifests?"
```

Use `--ranked` for natural-language questions. It ranks keyword matches and considers neighboring messages within a session, which can surface replies that omit a word from the question. It always runs locally, even if you configured a remote host. It skips model calls and cannot be combined with `--ask`.

Copy the entire `recall --show` command printed with a result. Quotes around the reference matter because shells may treat `#` as a comment. The fingerprint checks that the indexed passage still matches. It cannot establish whether the original statement is true.

Before local searches that include memory and before opening a citation, AI Memory checks `core.md` and regular Markdown files directly in `topics/`. It rereads changed files and drops deleted ones. If it cannot refresh, search warns about cached results, while citation checks and generated answers stop until a retry succeeds. Run `index` for new chats, external Markdown or embeddings. Use `--local` to bypass a configured SSH host.

### Correct a note

```sh
ai-memory remember "Use 14 days for invoice retention."
ai-memory remember "Use 30 days for invoice retention."
ai-memory undo --target topics/notes.md
```

When only the duration changes in a recognized setting, the second save updates the single matching timestamped note. Examples include “Keep logs for 7 days” and “Set the request timeout to 5 seconds.” Units must match. General facts, dates, identifiers and arbitrary rewordings can coexist. For other corrections, pass the exact old bullet without its Markdown prefix, for example `ai-memory remember "Ship on Fridays." --replaces "Ship on Mondays."`. If the old line is missing or duplicated, the command leaves the file alone. Use `--core` for a shared rule and review publication separately. [Undo and history](history.md) retain the previous version.

For a single instruction backed by a passage you found, use a direct edit. Replace the example reference with the one printed by your own search.

```sh
ai-memory review --target core.md --op ADD \
  --new "Store invoice timestamps in UTC." --cite "#ID@FINGERPRINT"
```

The first run validates the edit. Repeat with `--approve true` to write it. Use `--op CHANGE --old "exact existing line"` for replacements and `--op REMOVE --old "exact existing line"` for deletions. Run `publish --dry-run` before sharing changes.

## Optional models

New stores default to `"index_mode": "keyword"`. Existing stores with `"index_mode": "auto"` keep that setting. If a legacy `.index/mode` file exists, it takes priority. Models receive text from your store, so use endpoints you trust. Check `OLLAMA_HOST`, `AI_MEMORY_LLM`, `AI_MEMORY_LLM_MODEL` and `AI_MEMORY_EMBED_MODEL` for environment overrides.

**Vector search.** Start an Ollama server with an embedding model available. Merge the following settings into `config.json`.

```json
{
  "index_mode": "auto",
  "ollama_host": "http://127.0.0.1:11434",
  "embed_model": "qwen3-embedding:0.6b"
}
```

Run `ai-memory index --embed-seconds 60` to process batches and repeat to continue. The budget is checked between requests. Keyword search works if the embedding server is offline. `--no-embed` skips embedding work during a scan. NumPy is optional via the package's `vectors` extra. To use QMD in auto mode, install it separately and set `enable_qmd` to true. It receives a local Markdown export under `.index/qmd-docs/`. Use `recall --fast` to skip QMD or `--deep` to request reranking.

**Answers and proposals.** For a local OpenAI-compatible chat service, configure the base URL and the name of a loaded model that supports structured output.

```json
{
  "llm_url": "http://127.0.0.1:11434",
  "llm_model": "qwen3:8b"
}
```

`ai-memory recall --ask "How did we handle timestamps?"` asks the model to cite retrieved excerpts. If citations are invalid, the CLI falls back to search results. Supply credentials, if needed, through the environment variable named in `llm_api_key_env`. Keep the value out of the config file.

```sh
ai-memory index
ai-memory distill extract
ai-memory distill propose
ai-memory review
```

Extraction turns eligible human messages into candidates in `inbox/`. Proposals appear in `proposals/`. Review the cited excerpts before selecting item numbers. For example, `ai-memory review --approve 1,3 --mark-done` accepts items 1 and 3 and closes the entire proposal file, leaving any other suggestions unapplied. Omit `--mark-done` to keep the file pending. `distill review` looks for stale rules. `distill patterns` proposes recurring observations.

## Sync and schedules

**Read this before running sync.** `ai-memory sync` can collect notes, exchange data with Git, publish instructions, update the index and send transcript chunks over SSH in a single run. It is a write operation. Check `publish --dry-run` first. For a baseline of existing assistant notes without creating an inbox batch, run `ai-memory harvest --baseline` before the first sync.

- Git is optional. `init --git` creates a local repository. Use a **private** origin only. When an origin exists, sync may commit generated inbox and proposal files, pull with rebase and push. Commit your own changes separately. The configured branch defaults to `main`. `sync --no-git` skips Git exchange.
- SSH is a separate option. Configure it only on machines that should send conversation text to a trusted host with AI Memory installed and initialized. Check your SSH connection and host key first. A configured host also receives recall queries by default. Use `recall --local` to keep a query local. `--no-git` does not disable SSH.
- Nightly runs sync, extracts facts, proposes edits and syncs again. Weekly runs sync, reviews current notes, considers patterns and syncs again. Both require a chat model.

Example SSH settings for a sending machine, using a remote executable on PATH.

```json
{
  "remote": {
    "host": "you@workstation",
    "ssh_key": "~/.ssh/id_ed25519",
    "remote_dir": "~/AI-Memory",
    "remote_bin": "ai-memory"
  }
}
```

Preview the count with `ai-memory ship --dry-run`. Running `ai-memory ship` sends eligible user and assistant conversation chunks. Treat the receiving machine's index as private too.

Generate scheduler files only after the manual workflow works. These commands do not register a background job. Keep the executable at the same path and load the generated files using your operating system's scheduler.

```sh
ai-memory schedule launchd --out-dir ./launch-agents
ai-memory schedule systemd --out-dir ./user-timers
ai-memory schedule cron
```

Add `--with-distill` for nightly and weekly jobs. Use `ai-memory status` to see the last sync stage results.

## Troubleshooting and removal

| Symptom | Next step |
| --- | --- |
| No assistant targets | Search still works. Add a target under `targets` or start the assistant once to create its directory. |
| No results | Run `index --stats`, check `store_only`, then run `index`. Try a distinctive word from the passage. |
| A Markdown file looks stale | Run `index --rebuild memory` to force a reread. Transcript indexing assumes append-only logs. Removing a transcript does not purge the index. |
| A publish is blocked | Read the named file. Fix partial or duplicate AI-MEMORY markers, then preview again. File replacements are atomic individually. Review each destination after an interrupted publish. |
| Missing FTS5 | Use a Python 3.10+ distribution with SQLite FTS5 support and rerun `doctor`. |
| Unexpected model calls | Check `index_mode`, `.index/mode` and model environment overrides. Explicit `--ask` and distillation commands use the configured chat service. |

To remove AI Memory, unregister any scheduled jobs, then remove the marked block in each assistant file. Compare the original in `.backups/` before restoring anything so that later local edits survive. Remove the installer’s executable (normally `~/.local/bin/ai-memory`), uninstall with `pipx uninstall ai-memory-local` or remove the portable file, depending on how you installed it. Your Markdown, backups, index and any remote copies remain separate from the executable.
