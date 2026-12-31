# Forget a phrase on this device

Choose a specific phrase and read the counts and file list before confirming. A preview leaves your notes and index untouched. Your shell may retain command arguments in its history.

```sh
ai-memory forget "Orchid beacon"
```

To continue, repeat the command with the exact confirmation value from the preview.

```sh
ai-memory forget "Orchid beacon" --confirm VALUE_FROM_PREVIEW
```

Use the same `--dir` or `--project` option for both commands. If a matching note, passage or revision changes, review a fresh preview. Run the first command again after removal to check for any remaining matches.

## What changes

Matching uses a **literal, case-insensitive substring** in one line or passage. Punctuation matters. Search ranking, stemming, result limits and regular expressions play no role. A phrase split across separate passages can be missed.

| Location | Effect |
| --- | --- |
| `core.md` and regular Markdown files directly in `topics/` | Removes each matching line in full and refreshes search. An isolated timestamp heading created by `remember` also goes away with its entry. |
| Local search index | Removes every matching passage, including imports, from SQLite, full-text search, embeddings and the corresponding QMD export files. Invalidates cached NumPy matrices. Unrelated stored vectors remain available. |
| Version history | Discards snapshots whose saved text or change preview contains the phrase. Forget creates no undo snapshot. A revision that also contains unrelated edits is discarded in full. |

A note can occur in all three places. The counts describe separate stored copies. The preview shows up to four short examples.

## What can reappear

The private file `.state/forgotten.sha256` stores fingerprints of removed indexed passages. The same passage, compared without regard to letter case, stays out of future imports and index rebuilds while this file remains. Keep the file private and retain it when moving this store. New words, altered spacing or different passage boundaries can produce another fingerprint. Repeating the phrase in a new context can make it searchable again.

Forget operates on **one local store**. It leaves original assistant transcripts, linked or external files, previously published instructions, proposals, inbox records, Git history, backups, external QMD databases and other machines unchanged. If shared instructions changed, preview publication separately. Review any other copies before syncing.

This is a logical removal. Filesystem snapshots and SQLite storage may retain earlier bytes. Each note is replaced atomically, but the operation spans multiple files. If interrupted, preview the phrase again and finish any remaining removal.
