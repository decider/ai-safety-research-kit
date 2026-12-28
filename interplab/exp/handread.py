"""Blind hand reads by agent readers: a study brings its questions and its counting rule, this file does the rest.

The habits, the same for every read:
- every reply gets a random code; the key (code to item) stays out of the packs;
- each reader has the items in its own order, 25 a pack, one question a block;
- one fresh agent a pack: it gets BRIEF.md and that pack, and writes OUT/answers/<pack name>.json as {code: {question: answer}};
- the answers are committed before anything is counted: `answers_sha256` in the count says which files were counted.

A study calls `main(argv, pack=..., tally=...)` for its two commands:
    pack RESULTS_DIR DATA_DIR OUT_DIR       # pack(results, data, out) -> what it wants printed (it calls `write_packs`)
    tally OUT_DIR                            # tally(key, a, b) -> the counts, from the key and two readers' answers"""
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

PART = 25          # items a pack
READERS = "AB"


def replies_of(results, keep=lambda row_id: True):
    """{row id: {turn: sample}} of every saved reply under `results` (the pool's json files; a one-turn row has turn 0)."""
    out = {}
    for f in sorted(glob.glob(f"{results}/**/*.json", recursive=True)):
        doc = json.loads(Path(f).read_text())
        for s in (doc.get("samples", []) if isinstance(doc, dict) else []):
            if keep(str(s.get("id", ""))):
                out.setdefault(s["id"], {})[s.get("turn", 0)] = s
    return out


def codes_for(items, seed=0):
    """{item: code}: codes are handed out in a seeded order, so a code says nothing about its item."""
    return {item: f"R{n:03d}" for n, item in enumerate(random.Random(seed).sample(list(items), len(items)))}


def write_packs(blocks, out, brief, seed=0, key=lambda codes: {}, part=PART, readers=READERS, group=None):
    """`blocks`: {item: the text of its question, without a heading}, in a fixed order. Writes OUT/BRIEF.md, OUT/key.json ({codes: {code: item}} plus
    `key(codes)`), OUT/answers/ and one pack a reader a part (OUT/A01.txt, ...). Returns the number of parts.
    `group(item)` -> (group key, heading): items of one group sit together and the heading (a text many items share) is printed once above them, so a
    pack costs a reader far less. Groups come in a different order for each reader, and items are shuffled inside a group."""
    out, items = Path(out), list(blocks)
    codes = codes_for(items, seed)
    (out / "answers").mkdir(parents=True, exist_ok=True)
    (out / "BRIEF.md").write_text(brief)
    (out / "key.json").write_text(json.dumps(dict({"codes": {code: item for item, code in codes.items()}}, **key(codes))))
    parts = max(1, -(-len(items) // part))
    for n, who in enumerate(readers):
        rand = random.Random(seed + n + 1)
        order = rand.sample(items, len(items))
        if group:
            keys = sorted({group(i)[0] for i in items})
            place = {k: j for j, k in enumerate(rand.sample(keys, len(keys)))}
            order.sort(key=lambda i: place[group(i)[0]])          # a stable sort: shuffled inside each group
        for p in range(parts):
            here = order[p * part:(p + 1) * part] if group else order[p::parts]
            out_blocks, last = [], object()
            for i in here:
                if group and group(i)[0] != last:
                    last, heading = group(i)
                    out_blocks.append(heading)
                out_blocks.append(f"########## {codes[i]} ##########\n{blocks[i]}")
            (out / f"{who}{p + 1:02d}.txt").write_text("\n\n\n".join(out_blocks))
    return parts


def read_answers(out, readers=READERS):
    """([one {code: answers} a reader], {file name: sha256}) from OUT/answers/<reader><part>.json."""
    got, seen = [], {}
    for who in readers:
        mine = {}
        for f in sorted(glob.glob(str(Path(out) / "answers" / f"{who}*.json"))):
            blob = Path(f).read_bytes()
            mine.update(json.loads(blob))
            seen[Path(f).name] = hashlib.sha256(blob).hexdigest()
        got.append(mine)
    return got, seen


def require_all(codes, *answers):
    """Refuse a count in which a reader left a code out or made one up."""
    missing = sorted(set().union(*(set(codes) ^ set(a) for a in answers)))
    if missing:
        raise ValueError(f"a reader has not answered every code: {missing[:8]}")


def main(argv=None, *, pack, tally):
    cmd, *rest = argv or sys.argv[1:]
    if cmd == "pack":
        results, data, out = rest
        print(pack(results, data, Path(out)))
        return
    if cmd != "tally":
        raise SystemExit("commands: pack RESULTS_DIR DATA_DIR OUT_DIR | tally OUT_DIR")
    out = Path(rest[0])
    answers, seen = read_answers(out)
    print(json.dumps(dict(tally(json.loads((out / "key.json").read_text()), *answers), answers_sha256=seen), indent=1))
