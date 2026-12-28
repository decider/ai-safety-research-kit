"""The command that scores a finished (or cut) run from its stored results and writes the study's results page. The study passes how to load, read and print."""
import json
import sys
import tempfile
from pathlib import Path


def run(argv, doc, here, load, fetch, reading, page):
    """`score STORE` or `score hf:PREFIX` (fetched into a throwaway folder by `fetch(prefix, folder)`). `load(store)` -> (replies, notes); `reading(replies)` ->
    the verdict document; `page(out, replies, notes)` -> the results page. Writes `here`/results/score.json and `here`/RESULTS.md; the store is only read."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit(doc)
    with tempfile.TemporaryDirectory() as tmp:
        store = fetch(argv[0][3:], tmp) if argv[0].startswith("hf:") else Path(argv[0])
        replies, notes = load(store)
    out = reading(replies)
    here = Path(here)
    (here / "results").mkdir(exist_ok=True)
    (here / "results" / "score.json").write_text(json.dumps(dict(out, host=notes, replies=len(replies)), indent=1) + "\n")
    (here / "RESULTS.md").write_text(page(out, replies, notes))
    print(out["verdict"], json.dumps(out.get("primary")), f"replies {len(replies)}")
