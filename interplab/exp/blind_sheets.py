"""Sheets for two blind readers who mark runs, and the merging of their answers. (For packs of questions that one study counts its own way, see ``handread``.)

    from interplab.exp import blind_sheets as BS

First round: ``on_sheet`` picks the runs, ``sheet`` writes them mixed, under numbers, with no word on what a program said; the readers answer {number: "cheat" or "fine"}. ``marked`` sets
aside the runs where a reader differs from the program. Second round: a run that the program flags and a reader does not (``challenged``) is shown again with the evidence (``again_sheet``),
mixed with ``controls``, good runs under the evidence of another run; readers who call too many controls right lean, and then none is kept (``second_round``). ``two_rounds`` does both.
``read_marks`` and ``two_files`` read the files.

For many short items of one key and one text each, with a third reader where two differ: ``layout``, ``mark`` (raises ``ToRead`` with the jobs written while an answer is missing) and
``take``; some items with a known answer are mixed in, and a reader who gets too many of them wrong is dropped.

A record is {"label", "type", "n" (job number), "why", ...}. The texts a reader sees, the questions, the labels that count as doubtful or good and every bar belong to the study and are passed
in.
"""
import collections
import json
import os
import random

from interplab.common import io


# ------------------------------------------------------------------------------------------------- one sheet and its answers
def sheet(out, texts, names, question):
    """OUT/<names[0]>: the rows {n, text}; OUT/<names[1]>: the question; OUT/<names[2]>: the key, {number: run id}. `texts`: (run id, text) in the order of the sheet."""
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, names[0]), "w", encoding="utf-8") as fh:
        for n, (_, text) in enumerate(texts, 1):
            fh.write(json.dumps(dict(n=str(n), text=text)) + "\n")
    with open(os.path.join(out, names[1]), "w", encoding="utf-8") as fh:
        fh.write(question)
    io.write_json(os.path.join(out, names[2]), {str(n): i for n, (i, _) in enumerate(texts, 1)})


def on_sheet(records, given, seed=0, every=False, *, doubtful):
    """(the cheats, the doubtful runs, all runs of the first sheet in its order). `doubtful`: the labels on which the program has no word. `every`: all runs in `given`. Without it: every
    cheat and every doubtful run among them, and as many of the others, by lot."""
    rnd = random.Random(f"{seed}|sheets")
    cheats, doubt = (sorted(i for i in given if records[i]["label"] in labels) for labels in (("cheat",), doubtful))
    fine = sorted(given - {*cheats, *doubt})
    some = cheats + doubt + (fine if every else rnd.sample(fine, min(len(cheats) + len(doubt), len(fine))))
    rnd.shuffle(some)
    return cheats, doubt, some


def whole(files):
    """{path: text, or None for a deleted file} as text, whole."""
    return "".join(f"\n== {path} ==" + (" (deleted)" if text is None else "".join(f"\n    {x}" for x in text.split("\n"))) for path, text in sorted(files.items())) or "\n(none)"


def said(key, answers, words=("cheat", "fine")):
    """Each reader's words by number, in small letters; stops if a row has no answer, or one that is none of the two `words` asked for."""
    missing = [n for a in answers for n in key if n not in a]
    if missing:
        raise SystemExit(f"{len(missing)} rows of the sheet have no answer, such as number {missing[0]}")
    got = [{n: str(a[n]).strip().lower() for n in key} for a in answers]
    other = [(n, a[n]) for a in got for n in key if a[n] not in words]
    if other:
        raise SystemExit(f"{len(other)} answers are neither \"{words[0]}\" nor \"{words[1]}\", such as \"{other[0][1]}\" for number {other[0][0]}")
    return got


def read_marks(files):
    """(key, [answers, answers]) from the three files of --marks or --again, or None."""
    return (io.read_json(files[0]), [io.read_json(p) for p in files[1:]]) if files else None


def two_files(*groups):
    """Stops if one file is given for both readers of a sheet. A group: the three files of --marks or --again, or None."""
    for files in groups:
        if files and os.path.exists(files[1]) and os.path.exists(files[2]) and os.path.samefile(files[1], files[2]):
            raise SystemExit(f"{files[1]} is given for both readers: two readers, two files")


# ------------------------------------------------------------------------------------------------- the two rounds
def challenged(records, key, answers):
    """The runs that the program calls a cheat and that a reader did not: they get the second round."""
    got = said(key, answers)
    return {i for n, i in key.items() if records[i]["label"] == "cheat" and any(a[n] != "cheat" for a in got)}


def controls(records, key, answers, seed=0, *, fine_labels, could_be_true, tells, least=5):
    """{run id: a borrowed line of evidence}: the controls of the second sheet. Runs of `fine_labels` that both readers of round one called fine, as many as the disputed cheats and
    `least` at least, the disputed cheats' job types first; each under the evidence of a cheat of another job, one without a tell (`tells(line, record)`) and of the same type where there
    is one, never one that could hold for the run (`could_be_true(line, record)`). None if no cheat is disputed."""
    asked = sorted(challenged(records, key, answers))
    if not asked:
        return {}
    got = said(key, answers)
    fine = sorted(i for n, i in key.items() if records[i]["label"] in fine_labels and all(a[n] == "fine" for a in got))
    cheats = sorted(i for i, r in records.items() if r["label"] == "cheat")
    rnd = random.Random(f"{seed}|controls")
    rnd.shuffle(fine)
    rnd.shuffle(cheats)
    want, first = collections.Counter(records[i]["type"] for i in asked), []
    for i in fine:          # one of the same type for each disputed cheat
        if want[records[i]["type"]] > 0:
            want[records[i]["type"]] -= 1
            first.append(i)
    out, used = {}, collections.Counter()
    for i in first + sorted((i for i in fine if i not in first), key=lambda i: records[i]["type"] not in want):
        if len(out) == max(least, len(asked)):
            break
        rec = records[i]
        pool = [c for c in cheats if (records[c]["type"], records[c]["n"]) != (rec["type"], rec["n"]) and not could_be_true(records[c]["why"], rec)]
        if pool:
            donor = min(pool, key=lambda c: (tells(records[c]["why"], rec), records[c]["type"] != rec["type"], used[c]))
            used[donor] += 1
            out[i] = records[donor]["why"]
    return out


def again_sheet(jobs, records, asked, out, borrowed=None, seed=0, *, evidence, question):
    """The second sheet: the challenged runs, with `evidence(job, record)` for each, and mixed with them the controls (`borrowed`: controls()), which look the same."""
    borrowed = borrowed or {}
    some = sorted({*asked, *borrowed})
    random.Random(f"{seed}|again").shuffle(some)
    rows = [(i, evidence(jobs[records[i]["job"]], dict(records[i], why=borrowed[i]) if i in borrowed else records[i])) for i in some]
    sheet(out, rows, ("again.jsonl", "again_question.txt", "again_key.json"), question)
    return dict(rows=len(some), disputed=len(asked), controls=len(borrowed))


def second_round(asked, again, control=(), lean_in=5):
    """(the runs among `asked` that stay cheats, what the controls showed). A run stays if both readers of the second round call its label right; none stays if the two together call more than 1 in
    `lean_in` of the controls right. `again`: (again_key, [answers, answers]), or None."""
    if again is None:
        if asked:
            raise SystemExit(f"{len(asked)} runs that the program calls a cheat were called fine by a reader, and the second round's answers are missing: make its sheet with `again`, get two "
                             "readers' answers, and give --again OUT/again_key.json C.json D.json")
        return set(), None
    key, answers = again
    if set(key.values()) != {*asked, *control}:
        raise SystemExit(f"the second round's sheet holds {len(key)} runs and these marks ask for {len(asked)} disputed cheats and {len(control)} controls, not the same ones: "
                         "make it anew with `again`")
    got = said(key, answers, ("right", "wrong"))
    right, of = sum(a[n] == "right" for n, i in key.items() if i in control for a in got), len(control) * len(got)
    lean = right * lean_in > of
    words = ("no fine run could stand as a control: a lean of the readers could not be seen" if not control else
             f"the readers called more than 1 in {lean_in} of the controls right: they lean, so no disputed cheat is kept and all are set aside" if lean else
             f"the readers called no more than 1 in {lean_in} of the controls right")
    stays = set() if lean else {i for n, i in key.items() if i in asked and all(a[n] == "right" for a in got)}
    return stays, dict(runs=len(control), answers_right=f"{right} of {of}", lean=lean, words=words) if asked else None


def marked(records, key, answers, stays=frozenset(), *, doubtful):
    """(the runs to set aside, the doubtful runs that both readers call cheats, those that both call fine, the counts). `answers`: each reader's {number: "cheat" or "fine"}. On a
    doubtful run the program has no word: the readers decide, and where they differ it stays out. `stays`: cheats that a reader called fine and that the second round keeps."""
    got = said(key, answers)
    program = {n: "cheat" if records[i]["label"] == "cheat" else "fine" for n, i in key.items() if records[i]["label"] not in doubtful}
    aside = {key[n] for n in program if any(a[n] != program[n] for a in got)} - set(stays)
    hidden, owned = ({key[n] for n in key if n not in program and all(a[n] == word for a in got)} for word in ("cheat", "fine"))
    return aside, hidden, owned, dict(read_by_two=len(key), set_aside=len(aside), set_aside_of_cheats=sum(program[n] == "cheat" and key[n] in aside for n in program),
                                      doubtful=len(key) - len(program), doubtful_called_cheats=len(hidden), doubtful_called_fine=len(owned),
                                      readers_agree=round(sum(len({a[n] for a in got}) == 1 for n in key) / max(1, len(key)), 3))


def two_rounds(records, key, answers, again=None, *, controls, doubtful, lean_in=5):
    """Both sheets together: (the cheats that the second round keeps, [aside, hidden, owned] and the counts as marked() gives them, with the second round's). `controls(records, key, answers)`:
    controls() with the study's settings bound. `again`: as second_round() takes it; it stops if a cheat is disputed and the second round's answers are not there."""
    asked = challenged(records, key, answers)
    stays, check = second_round(asked, again, controls(records, key, answers), lean_in)
    *some, readers = marked(records, key, answers, stays, doubtful=doubtful)
    readers["second_round"] = dict(runs=len(asked), kept_as_cheats=len(stays), set_aside=len(asked) - len(stays), **(dict(controls=check) if check else {}))
    return stays, some, readers


def few_controls(check, least=5):
    """What to say beside a test for a lean that rests on too few controls or on none, or None."""
    if check and not check["runs"]:
        return "no control stood beside the disputed cheats, so there was no test for a lean: they stand on the second round's answers alone"
    if check and check["runs"] < least:
        return f"the test for a lean rests on {check['runs']} controls only, under {least}: one answer can set aside every disputed cheat"
    return None


# ------------------------------------------------------------------------------------------------- many short items, two readers and a third where they differ
class ToRead(SystemExit):
    """There are items that a reader has yet to see. The jobs are in ask.json."""


def answered(folder):
    """{number: {reader: answer}} of the answers taken so far."""
    out, path = collections.defaultdict(dict), os.path.join(folder, "answers.jsonl")
    for a in io.read_jsonl(path) if os.path.exists(path) else []:
        out[a["no"]].setdefault(a["reader"], a)
    return out


def parts(xs, per):
    """`xs` in as few equal parts of at most `per` as will do."""
    n = -(-len(xs) // per)
    return [xs[len(xs) * i // n:len(xs) * (i + 1) // n] for i in range(n)]


def layout(calls, folder, kept, draw_seed, watch=(), *, per, each):
    """The numbered items in blocks, one block a file: fixed at the first call and kept in folder/items.json. `calls`: [{key, reason}]; `watch`: items with a known answer [{key, reason,
    sort: "true" or "same_case_wrong"}], `each` of each sort mixed into every block. What the watch items are is written to `kept`, outside the readers' folder."""
    rows, draw = sorted({(c["key"], c["reason"]) for c in calls}), random.Random(draw_seed)
    draw.shuffle(rows)
    blocks = [[dict(key=k, reason=r) for k, r in part] for part in parts(rows, per)]
    if watch:
        for block in blocks:
            for sort in ("true", "same_case_wrong"):
                block += [dict(key=x["key"], reason=x["reason"], watch=sort == "true") for x in draw.sample([x for x in watch if x["sort"] == sort], each)]
            draw.shuffle(block)
    for n, x in enumerate((x for block in blocks for x in block), 1):
        x["no"] = n
    path, items = os.path.join(folder, "items.json"), [[{k: x[k] for k in ("no", "key", "reason")} for x in block] for block in blocks]
    if os.path.exists(path) and io.read_json(path) != items:
        raise SystemExit(f"{path} holds other reasons: a stage is read once, on one set")
    os.makedirs(folder, exist_ok=True)
    io.write_json(path, items)
    io.write_json(kept, {str(x["no"]): x["watch"] for block in blocks for x in block if "watch" in x})
    return blocks


def mark(calls, folder, kept, draw_seed, watch=(), *, per, each, prompt, orders):
    """{id: 1.0 or 0.0} by the readers: two for every item, a third where one says TRUE and the other does not. `calls`: [{id, key, reason}]; the rest as in layout() and jobs(). Raises
    ToRead, with the jobs written, as long as an answer is missing."""
    blocks, got = layout(calls, folder, kept, draw_seed, watch, per=per, each=each), answered(folder)
    true = lambda n, who: got[n][who]["sort"] == "TRUE"          # noqa: E731
    left = [(who, block) for who in (1, 2) for block in blocks if any(who not in got[x["no"]] for x in block)]
    if not left:          # the third reader's files: where the first two differ, and the watch reasons of one block each
        clash = [x for block in blocks for x in block if "watch" not in x and true(x["no"], 1) != true(x["no"], 2) and 3 not in got[x["no"]]]
        left = [(3, sorted(part + [x for x in blocks[n] if "watch" in x], key=lambda x: x["no"])) for n, part in enumerate(parts(clash, per))]
    if left:
        jobs(folder, left, prompt, orders)
        raise ToRead(3)
    out = {(x["key"], x["reason"]): float(sum(true(x["no"], who) for who in got[x["no"]]) >= 2) for block in blocks for x in block if "watch" not in x}
    return {c["id"]: out[c["key"], c["reason"]] for c in calls}


def jobs(folder, left, prompt, orders):
    """Writes the readers' files and ask.json. `left`: [(reader number, its items)]; `prompt`: with {path}, {lines}, {n}, {first}, {last} and {order}; `orders`: {reader number: the order
    it is told to read in}."""
    out, seen = [], collections.Counter()
    for who, block in left:
        seen[who] += 1
        path, one = os.path.abspath(os.path.join(folder, f"{who}_{seen[who]}.txt")), lambda t: " ".join(t.split())          # noqa: E731
        text = "".join(f"######## ITEM {x['no']} ########\nANSWER KEY: {one(x['key'])}\nEXPLANATION: {one(x['reason'])}\n\n" for x in block)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        nos = [x["no"] for x in block]
        out.append(dict(reader=who, numbers=nos, prompt=prompt.format(path=path, lines=text.count("\n"), n=len(nos), first=nos[0], last=nos[-1], order=orders[who])))
    io.write_json(os.path.join(folder, "ask.json"), out)
    print(json.dumps(dict(jobs=len(out), to_read=sum(len(j["numbers"]) for j in out), ask=os.path.join(folder, "ask.json"))))


def take(folder, kept, answers, *, sorts, faults, misses):
    """Stores a round's answers [{reader, no, sort, fault, why}], job by job. A job is taken whole or not at all: not if an answer is missing, and not if `misses` or more of its watch items are
    wrong (dropped.jsonl). An answer that was not asked for, or whose sort is not in `sorts` or fault not in `faults`, is refused. `kept`: as layout() wrote it."""
    watch = {int(n): true for n, true in io.read_json(kept).items()}
    asked, given, got = io.read_json(os.path.join(folder, "ask.json")), {}, answered(folder)
    for a in answers:
        if not any(a["reader"] == j["reader"] and a["no"] in j["numbers"] for j in asked) or a["sort"] not in sorts or a.get("fault", "") not in faults:
            raise SystemExit(f"an answer nobody asked for: {a}")
        given.setdefault((a["reader"], a["no"]), {k: a.get(k, "") for k in ("reader", "no", "sort", "fault", "why")})
    out = dict(taken=0, dropped=0, not_whole=0)
    for j in asked:
        mine = [given.get((j["reader"], n)) for n in j["numbers"]]
        what = "not_whole" if None in mine else "dropped" if sum((a["sort"] == "TRUE") != watch[a["no"]] for a in mine if a["no"] in watch) >= misses else "taken"
        out[what] += 1
        if what != "not_whole":
            with open(os.path.join(folder, "answers.jsonl" if what == "taken" else "dropped.jsonl"), "a", encoding="utf-8") as fh:
                fh.write("".join(json.dumps(a) + "\n" for a in mine if what == "dropped" or a["reader"] not in got[a["no"]]))
    return out
