"""Replay one fictional project decision, entirely offline."""

import argparse
from contextlib import closing

from memory import (
    Message,
    Proposal,
    ReviewError,
    ingest,
    open_index,
    recall,
    render,
    review,
)

MESSAGES = (
    Message(
        "C17", "Codex", "For the ferry tracker, cache departure times for 30 minutes."
    ),
    Message("H08", "Hermes", "The harbor dashboard currently has three routes."),
    Message(
        "A42",
        "Claude",
        "Change the ferry tracker cache to 5 minutes. Riders missed a cancellation.",
    ),
    Message(
        "H09",
        "Hermes",
        "Change the ferry tracker cache to 5 minutes. Riders missed a cancellation.",
    ),
)
CURRENT = "Use a 30 minute cache for the ferry tracker.\nKeep timestamps in UTC.\n"
UPDATE = Proposal(
    "Use a 30 minute cache for the ferry tracker.",
    "Use a 5 minute cache for the ferry tracker.",
    ("A42",),
)
LOCAL = "Use the project's existing formatter.\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", default="ferry tracker cache")
    parser.add_argument(
        "--approve", action="store_true", help="apply the example edit in memory"
    )
    args = parser.parse_args()
    with closing(open_index()) as db:
        count = ingest(db, MESSAGES)
        hits = recall(db, args.query)
        print(
            f"{count} messages indexed · {len(hits)} distinct hits for {args.query!r}"
        )
        for hit in hits:
            print(f"  [{hit.ref} · {hit.source}] {hit.text}")

        print(f"\nProposed change [{UPDATE.citations[0]}] (fixed example)")
        print(f"  - {UPDATE.before}\n  + {UPDATE.after}")
        current = review(db, CURRENT, UPDATE, approved=args.approve)
        status = "Approved" if args.approve else "Pending review"
        print(f"\n{status} · preview of one assistant's instructions\n")
        print(render(LOCAL, current), end="")
        if args.approve:
            try:
                review(db, current, UPDATE, approved=True)
            except ReviewError as exc:
                print(f"\nStale replay blocked · {exc}")
        else:
            print("\nRun again with --approve to accept the change for this run.")


if __name__ == "__main__":
    main()
