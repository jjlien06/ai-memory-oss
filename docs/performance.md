# Measuring local search

The [benchmark](../scripts/benchmark.py) creates 50,000 synthetic Codex messages and 1,000 Markdown notes in a temporary home. Every thousandth message contains the word `lighthouse`. The query asks for the default six results from the 50 matching messages. Each run checks that a matching passage comes back.

```sh
python3 scripts/benchmark.py
python3 scripts/benchmark.py --messages 100000 --notes 2500 --repeats 21
```

## Results on one Mac

Apple Silicon, Python 3.10.0, SQLite 3.51.0. Median of three alternating runs per revision. For each run, unchanged scans use three samples. Each search measurement uses 11 timed samples after one warm-up. All times are elapsed milliseconds. The CLI measurement starts a fresh Python process for each query.

| Operation | [Previous revision](https://github.com/jjlien06/ai-memory-oss/commit/bf9a7f489b039b42a09c001ddc1b5927a916e39a) | 0.3.0 |
| --- | ---: | ---: |
| Initial index | 1,741.6 | 1,551.3 |
| Scan with no changes | 32.54 | 9.72 |
| Re-index after changing 100 notes | 55.39 | 34.40 |
| Recall in an existing Python process | 13.597 | 0.712 |
| Recall including CLI startup | 75.24 | 48.14 |

The earlier keyword path built a set of eligible IDs for the entire index before checking for vectors. The new path skips that work for keyword searches. An index on Markdown origins speeds up edits, and unchanged files can be skipped using metadata. `index --rebuild memory` forces a reread.

This is a selective keyword workload. Broad queries can spend much more time ranking matches. The table excludes model inference, network latency and filesystem cold starts. Run the benchmark on the target machine before estimating an interactive latency budget.

To run the same harness against the previous revision from a checkout with Git history, use a separate directory.

```sh
baseline="$(mktemp -d)"
git archive bf9a7f4 | tar -x -C "$baseline"
mkdir -p "$baseline/scripts"
cp scripts/benchmark.py "$baseline/scripts/"
python3 "$baseline/scripts/benchmark.py"
python3 scripts/benchmark.py
```
