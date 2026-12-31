# Undo an edit or restore a saved version

Each successful `remember` or approved review records the previous contents of each changed file. A review that changes several lines in one file creates one version. [Exact and automatic corrections](guide.md#correct-a-note) appear as `update` entries. Previews, rejected edits and duplicate notes leave history unchanged.

## Undo the last change

```sh
ai-memory history --limit 5
ai-memory undo
```

Run `undo` again to step back another edit. To work on just one document, supply its path relative to the store.

```sh
ai-memory history --target topics/notes.md
ai-memory undo --target topics/notes.md
```

Undoing the first note removes `topics/notes.md` if that operation created it. Undo refreshes local search immediately. It leaves other documents, published assistant files and proposal status alone.

## Restore an earlier version

Each history row shows an edit ID, local time, file, source of the edit and a short change summary. A plus sign marks an addition and a minus sign marks a removal. An arrow shows the old and new text.

**An ID restores the entire file as it was just before that edit.** Copy the ID from your history in place of the example below.

```sh
ai-memory restore 8acdf18a42b1
```

`ai-memory undo 8acdf18a42b1` does the same thing. To reverse a restore, run `ai-memory undo`. To redo an undo, restore the ID of the row labeled `undo`.

If you restored `core.md` and want assistants to use the change, preview the destinations before publishing.

```sh
ai-memory publish --dry-run
ai-memory publish
```

## What gets kept

- Each store keeps up to 30 versions per file, including undo and restore records. The default listing shows the 20 newest edits across all files.
- Versions live in `.state/history.sqlite3` on this device. They contain compressed copies of earlier text. Treat this database as private. Summaries use the same best-effort redaction as search.
- If you edit a file outside AI Memory, restoration stops when the current contents differ from the last recorded state. Review those changes first. Your next save through AI Memory captures that external version. Linked files are excluded.
- A confirmed `forget` removes matching saved text and preview records without recording another version. Use its preview to check the scope before confirming. Undo can never recover erased records.
