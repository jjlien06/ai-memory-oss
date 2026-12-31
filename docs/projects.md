# Project memory

Give each codebase its own instructions, decisions and search results. For example, two services can keep different cache policies without either policy appearing in the other service’s search results.

```sh
ai-memory project init ferry
ai-memory --project ferry remember "Refresh arrivals every 30 seconds."
ai-memory --project ferry recall "arrivals"
ai-memory --project ferry history
```

Run `ai-memory projects` to list your projects, or `ai-memory projects --json` for a script. A name such as `"Ferry Plan"` becomes `ferry-plan`. Omit `--project` for the global store. Changing directories alone never switches stores.

## Connect a workspace

From the root of your codebase, choose which instruction files AI Memory should manage. You can run this command when creating a project or later.

```sh
ai-memory project init ferry --path . --connect codex,claude
ai-memory --project ferry remember --core "Keep incoming timestamps in UTC."
ai-memory --project ferry publish --dry-run
```

| Connection | File in the selected folder |
| --- | --- |
| `codex` | `AGENTS.md` |
| `claude` | `CLAUDE.md` |
| `gemini` | `GEMINI.md` |

Connecting a folder saves your selection. It leaves the folder untouched. Review the project’s `core.md` and the preview before running `ai-memory --project ferry publish`. This updates a managed block only in the chosen files. Check the diff before committing. Published instructions can include local paths.

To change the selection, repeat `project init` with the complete set of assistants. To stop future publishing, use `ai-memory project init ferry --connect none`. Previously published text stays in place until you edit it. Each project keeps its original workspace location. Give a different workspace its own project name.

## What stays separate

- Each store lives under `~/AI-Memory/projects/<name>/`, with its own `core.md`, `topics/`, index, proposals and backups. A custom `--dir` or `AI_MEMORY_HOME` changes the parent store.
- `remember` saves a private project note in `topics/notes.md`. Only `core.md` is published. After editing files by hand, run `ai-memory --project ferry index`.
- Project indexing defaults to local keyword search. It skips assistant chat history and automatic assistant note collection. Linking a workspace does not index its code.
- Project stores start with independent settings. They do not inherit global assistant targets, remote sync settings or extra Markdown paths. Keep this directory private when backing up your memory.

For a guided start, run `ai-memory --project ferry setup`. For scripts, `ai-memory --project ferry setup --yes` initializes local search without prompting or publishing.
