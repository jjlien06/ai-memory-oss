# AI Memory

A local, zero-dependency shared memory and cross-tool search system for developers who switch between coding assistants (**Claude Code**, **Codex**, **Gemini / Antigravity**, **Hermes**, **DSH**, or custom instruction files).

Keep one human-reviewed `core.md` (and `topics/*.md`), publish it safely between managed markers into every assistant's config file, search past conversations across all your tools with verified citations, and optionally run local-LLM nightly distillation and multi-machine SSH/Git sync.

Requires only **Python 3.10+** and SQLite FTS5 (no external packages or cloud accounts required).

## Quickstart (30 seconds)

Clone and run directly (or install with `pip install -e .`):

```bash
git clone https://github.com/jjlien06/ai-memory-oss.git
cd ai-memory-oss

# 1. Scaffold ~/AI-Memory (or pass --dir /path/to/store, or set AI_MEMORY_HOME)
./ai-memory init --user "Your Name" --git

# 2. Edit ~/AI-Memory/core.md, then publish into every detected assistant config
./ai-memory publish

# 3. Incrementally index your local assistant transcripts + memory files
./ai-memory index --no-embed

# 4. Search across all your AI tools with fingerprinted citations
./ai-memory recall "what did I decide about caching"
./ai-memory recall --show "#42@0123456789abcdef"

# 5. Check overall health
./ai-memory status
```

If you install via `pip install -e .` (or `pip install -e ".[vectors]"` to add NumPy acceleration for optional Ollama embeddings), you can run `ai-memory` from anywhere.

### Agent-assisted setup

Point Claude Code, Codex, Cursor, or any coding agent at this repo and ask it to *"set up ai-memory for me."* Recommended agent sequence:

1. Run `./ai-memory init --user "<name>" --git` (never copy secrets or credentials into `core.md`).
2. Inspect `./ai-memory publish --dry-run`, add any extra tools under `targets` in `config.json`, then run `./ai-memory publish`.
3. Run `./ai-memory index --no-embed` and verify with `./ai-memory status` and a sample `./ai-memory recall` query.
4. Ask the user before enabling optional Ollama embeddings, local LLM distillation (`llm_url`/`llm_model`), a private Git remote, SSH `ship`, or background schedules (`launchd`/`systemd`/`cron`).

## How it works

```
core.md + topics/*.md   ──(publish)──▶  ~/.claude/CLAUDE.md, ~/.codex/AGENTS.md,
         ▲                              ~/.gemini/GEMINI.md, ~/.hermes/SOUL.md, ...
         │                              (managed block only; backups in .backups/)
   human review
   (ai-memory review)
         │
proposals/<date>.md     ◀──(distill)──  inbox/ (harvested tool notes + local-LLM facts)
                                              ▲
.index/recall.db        ◀──(index)────  Claude Code JSONL, Codex JSONL, Hermes SQLite,
  (FTS5 + optional                      DSH SQLite, & markdown memory files
   Ollama vectors / QMD)
```

### Core commands

| Command | What it does |
| --- | --- |
| `ai-memory init [--dir DIR] [--user NAME] [--git]` | Creates `core.md`, `topics/projects.md`, `config.json`, `.gitignore`, and state directories. |
| `ai-memory publish [--check] [--dry-run]` | Updates only the `<!-- AI-MEMORY:BEGIN ... END -->` block in every detected (or configured) assistant instruction file. Saves `.orig` backups before first write and refuses malformed/reversed/nested markers. |
| `ai-memory index [--no-embed] [--embed-seconds N] [--stats] [--rebuild SOURCE]` | Incrementally scans Claude Code, Codex, Hermes, DSH, and markdown memory files into `.index/recall.db` (SQLite FTS5 + optional Ollama embeddings). Skips automated/cron/sidechain messages. |
| `ai-memory recall QUERY [-k N] [--source ...] [--since YYYY-MM-DD] [--memory-first] [--show REF] [--ask]` | Ranks matches via BM25 (+ reciprocal-rank fusion with Ollama vectors or QMD when enabled), redacts secrets, and prints verified `#id@fingerprint` citations. `--ask` summarizes hits using a local OpenAI-compatible LLM and falls back to raw hits if citations fail validation. |
| `ai-memory harvest [--baseline]` | Crash-safe journaled diff of assistant-local memory files into `inbox/`, ignoring managed `AI-MEMORY` blocks and redacting secrets/private keys. |
| `ai-memory review [--approve 1,2 \| --all] [--mark-done] [--publish]` | Validates and atomically applies approved items from `proposals/*.md` (or direct single-line `--target`/`--old`/`--new`/`--cite` edits) with uniqueness, duplicate, secret, and number-citation checks. |
| `ai-memory status` | Shows Git branch state, `publish --check`, index counts by source, pending proposals, and sync stage health. |

### Optional: local-LLM distillation, multi-machine sync & scheduling

Nothing is ever written to `core.md` or `topics/` without explicit approval — distillation only appends numbered, cited items to `proposals/<date>.md`.

1. **Optional hybrid vector search (Ollama):**
   ```bash
   ollama pull qwen3-embedding:0.6b
   ai-memory index               # runs FTS5 + local Ollama embeddings
   ```
   *(Install `pip install -e ".[vectors]"` for NumPy acceleration; otherwise pure-Python fallback is used automatically.)*

2. **Local LLM distillation & `--ask`** (works with Ollama, `llama-server`, vLLM, or LM Studio — set `llm_url` and `llm_model` in `~/AI-Memory/config.json`):
   ```json
   {
     "llm_url": "http://127.0.0.1:11434",
     "llm_model": "qwen3:8b"
   }
   ```
   ```bash
   ai-memory distill extract     # user turns -> cited atomic facts in inbox/
   ai-memory distill propose     # inbox/ -> durable proposals in proposals/<date>.md
   ai-memory distill review      # audit core.md & topics/ for contradictions/stale lines
   ai-memory distill patterns    # induce recurring patterns (>=3 independent facts, >=2 days)
   ai-memory review --approve 1,2 --mark-done --publish
   ```
   Or run the full scheduled workflows:
   ```bash
   ai-memory sync                # harvest -> optional git exchange -> publish -> index -> optional ship
   ai-memory nightly             # sync -> distill extract -> distill propose -> sync
   ai-memory weekly              # sync -> distill review -> distill patterns -> sync
   ```
3. **Multi-machine sync (optional):**
   - Point your memory store's `origin` remote at a **private** Git repo; `ai-memory sync` only auto-commits generated `inbox/` and `proposals/` records and refuses to touch dirty or conflicted worktrees.
   - To ship conversation chunks from a laptop to a home workstation/server (which runs embeddings and nightly distillation), configure `remote` in `config.json` and run `ai-memory ship` (uses SSH with versioned `--provenance-v1` acknowledgments):
     ```json
     {
       "remote": {
         "host": "user@workstation",
         "ssh_key": "~/.ssh/id_ed25519",
         "remote_dir": "~/AI-Memory",
         "remote_bin": "ai-memory"
       }
     }
     ```
4. **Custom assistant targets & markdown folders:**
   Edit `config.json` in your store directory to add any tool's instruction file (e.g. Cursor, Windsurf, Cline) under `targets`, or extra note globs under `extra_markdown_globs`:
   ```json
   {
     "targets": [
       {"name": "Cursor", "path": "~/.cursor/rules.md", "position": "top"}
     ],
     "extra_markdown_globs": ["~/notes/**/*.md"]
   }
   ```
5. **Automated schedules (macOS, Linux, cron):**
   ```bash
   # macOS (launchd)
   ai-memory schedule launchd --with-distill --out-dir ~/Library/LaunchAgents
   launchctl load ~/Library/LaunchAgents/com.ai-memory.sync.plist

   # Linux (systemd user timer)
   ai-memory schedule systemd --with-distill --out-dir ~/.config/systemd/user
   systemctl --user enable --now ai-memory-sync.timer

   # Cron
   ai-memory schedule cron --with-distill
   ```

## Repository layout

- `ai_memory/` & `ai-memory` — the installable local CLI and full sync/distillation system (`test_ai_memory.py` tests it).
- `demo.py`, `memory.py`, `test_memory.py` — a minimal, zero-write in-memory slice illustrating the core FTS5 recall, citation-check, and marker-rendering invariants on fictional data.

## Offline in-memory demo

To inspect the core search, citation-verification, and marker-rendering invariants without touching any files on your machine, run the standalone fictional ferry-tracker demo:

```bash
python3 demo.py
python3 demo.py --approve
```

## Tests

Run the full test suite (offline, stdlib-only, uses temporary directories and fictional data):

```bash
python3 -m unittest -v
```

## Security & privacy notes

- Keep your personal memory store (`~/AI-Memory`) in a **private** Git repository — never public.
- `.index/`, `.state/`, and `.backups/` are gitignored by default so raw transcripts and local databases stay on disk.
- Secret/credential regex redaction is best-effort; always review `proposals/` before approving edits.
