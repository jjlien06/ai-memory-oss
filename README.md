# AI Memory

A local memory system for switching between coding assistants. A developer changes a cache setting in one conversation. What should the next assistant see when it starts work?

This repository contains a runnable slice of my cross-assistant memory system. It shows how a proposed edit travels from a search result to a reviewed instruction. The example uses a fictional ferry tracker and runs entirely in memory.

```diff
- Use a 30 minute cache for the ferry tracker.
+ Use a 5 minute cache for the ferry tracker.
  Keep timestamps in UTC.
```

The old and new decisions both appear in search. The top keyword match is the old one. The new instruction takes effect only when someone approves the change against the current text.

## Replay the decision

Use Python 3.10+ with SQLite FTS5. No packages or accounts are required.

```sh
python3 demo.py
python3 demo.py --approve
python3 -m unittest -v
```

1. **Inspect the evidence.** Four messages from three assistants produce two distinct matches. Two tools recorded the same correction. Try `python3 demo.py --query harbor` to change the search. The proposal stays fixed so you can inspect its citations independently.
2. **Review the diff.** The first run leaves the 30-minute setting in place. The second accepts a five-minute setting citing message `A42`. A stale replay then fails because the original line has already changed.
3. **Preview the result.** The formatter instruction belongs to the project. Rendering a new memory block leaves the text around it intact. Neither run writes to any assistant's files.

## Where to look in the code

| Stage | Decision | Failure case |
| --- | --- | --- |
| [Index and recall](memory.py) | Store immutable message references in SQLite. Rank FTS5 matches with BM25 and use the reference to break ties. | If a reference reappears with different content, roll back the whole import including its index entries. |
| [Review](memory.py) | Require a unique old line, relevant citations and explicit approval. Check numeric literals against one cited message. | Both messages discuss the ferry cache. Only one supports the new duration. |
| [Render](memory.py) | Replace one bounded section and keep the rest of the file unchanged. | Refuse incomplete, reversed or duplicate markers. |
| [Regression tests](test_memory.py) | Reproduce failures with fictional records. | Cover stale changes, duplicate imports, malformed citations, line endings and repeated renders. |

## What runs on my machines

The full system indexes conversations and notes across Claude Code, Codex, Hermes and other assistants. It can combine keyword and local embedding results with reciprocal rank fusion. A local model extracts proposed facts with source references. Reviewed rules are distributed to per-tool configuration files across two Macs.

This version isolates the keyword search and review path. A fixed proposal replaces model inference. It adds explicit import-conflict and numeric checks for the replay. It includes no chat history, model weights, machine configuration, scheduled jobs or sync credentials.

Word overlap and matching numbers are heuristics. They cannot distinguish a suggestion from a decision, validate units or reliably detect sensitive information. The reviewer still needs to read the source.
