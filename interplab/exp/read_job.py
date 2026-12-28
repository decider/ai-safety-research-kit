"""A reading job: many texts go to a model on a rented machine under shuffled numbers, the machine never holds the answer key, and the answer files that come home are joined with the key.

Lays out the job folder (code and files of questions), numbers the cases, keeps the key at home, builds the start command and gathers the answers. A study keeps its own values (seeds, the
machine and its price, caps, the files its job ships) and passes them in. The launch line's prefix is `loop_make.PREFIX`; a file's checksum is `nm_orders.sha256_file`."""
import collections
import glob
import json
import os
import random
import shutil

from interplab.common import io
from interplab.host.nm_orders import sha256_file


def lines_of(rows):
    """The rows as the text of a JSON-lines file."""
    return "".join(json.dumps(x) + "\n" for x in rows)


class Pin(dict):
    """What gpu_session.prefetch_command reads: one pinned model ({repo, rev}), and how often and how long to try."""

    def model_pin(self):
        return dict(repo=self["repo"], revision=self["rev"])


def numbered(cases, letter, seed):
    """The cases in a fixed random order under numbers, so that neither the order nor the name tells the answer: [(number, case)]."""
    cases = sorted(cases, key=lambda c: c["id"])
    random.Random(seed).shuffle(cases)
    return [(f"{letter}{i:04d}", c) for i, c in enumerate(cases)]


def numbers(cases, seed, letter="c"):
    """{case id: its number}, in a seeded order."""
    return {c["id"]: n for n, c in numbered(cases, letter, seed)}


def draw(cases, n, *name, group, rnd):
    """`n` of the cases, by a seeded draw that goes round the groups, so that each gets its share. `group(case)`: the tuple it falls in; `rnd(*name)`: a seeded random.Random for that name."""
    by = collections.defaultdict(list)
    for c in sorted(cases, key=lambda c: c["id"]):
        by[group(c)].append(c)
    order = []
    for key, cs in by.items():
        rnd("draw", *name, *key).shuffle(cs)
        order += [(i, rnd("turn", *name, c["id"]).random(), c) for i, c in enumerate(cs)]
    return [c for *_, c in sorted(order, key=lambda x: x[:2])][:n]


def fill(folder, files, job_files):
    """Lays out a job's folder, flat as on the rented machine: the code (`job_files`: {path here: name there}) and the questions (`files`: {name: rows}). Gives back the sha256 of each file of questions."""
    os.makedirs(folder, exist_ok=True)
    for src, as_ in job_files.items():
        shutil.copy(src, os.path.join(folder, as_))
    for name, rows in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8") as fh:
            fh.write(lines_of(rows))
    return {n: sha256_file(os.path.join(folder, n)) for n in files}


def keep_at_home(out, ids, cases):
    """What never goes up: OUT/ids.json ({number: case id}) and OUT/cases.jsonl (the cases with their keys)."""
    io.write_json(os.path.join(out, "ids.json"), ids)
    with open(os.path.join(out, "cases.jsonl"), "w", encoding="utf-8") as fh:
        fh.write(lines_of(cases))


def start_command(folder, session, limit, files, fetch, wait, *, machine, hourly, setup, last):
    """What starts one machine on the job in FOLDER/job, whose settings lie beside it in FOLDER/settings.json. `files`: names in FOLDER/job that are shipped; the files that the settings name under
    `inputs` are uploaded. `machine`, `hourly`: the instance type and its price cap. `setup`: the host's setup line. `last`: the job's last command."""
    settings = os.path.join(folder, "settings.json")
    cmd = ["start", "--spec", settings, "--session", session, "--types", machine, "--max-hourly-usd", str(hourly), "--max-minutes", str(limit), "--wait-capacity", str(wait), "--setup", setup]
    for f in files:
        cmd += ["--file", os.path.join(folder, "job", f)]
    for f in sorted(io.read_json(settings)["inputs"]):
        cmd += ["--upload", os.path.join(folder, "job", f)]
    cmd += ["--run", "python host.py", "--run", last]
    for f in fetch:
        cmd += ["--fetch", f]
    return cmd


def start_line(out, session, limit, spent, cap, wait, job_files, config, *, hourly, fetch, command):
    """The start command of a job in OUT/m1. It stops if the job has run, could cost more than its cap, or was made from other files. `limit`: {wall, limit}, minutes of the job's own work and of the
    rental. `command(folder, session, limit, files, fetch, wait)`: what builds the line."""
    worst = limit["limit"] / 60 * hourly
    if spent:
        raise SystemExit("it has run")
    if worst > cap:
        raise SystemExit(f"it could reach {worst:.2f} of {cap} USD")
    folder = os.path.join(out, "m1")
    other = [src for src, name in job_files.items() if sha256_file(src) != sha256_file(os.path.join(folder, "job", name))]
    C = io.read_json(os.path.join(folder, "settings.json"))
    if other or C["wall_minutes"] != limit["wall"] or any(sha256_file(os.path.join(folder, "job", n)) != s for n, s in C["inputs"].items()):
        raise SystemExit(f"{folder} was made from other code or files than this: {other}. Make it anew")
    return command(folder, session, limit["limit"], [*job_files.values(), config], fetch, wait)


def rows(folder, task):
    """All answers of a task that came home: every `reads_<task>__<number>.jsonl` of the folder."""
    out = []
    for f in sorted(glob.glob(os.path.join(folder, f"reads_{task}__[0-9]*.jsonl"))):
        out += list(io.read_jsonl(f))
    return out


def home(out, folders, end_note):
    """What the machines brought home, as if one had read it all: OUT/home. A file's number begins with its machine's. `end_note`: the file the job writes when it ends; its ok, stopped and
    error are printed, machine by machine."""
    os.makedirs(os.path.join(out, "home"), exist_ok=True)
    for m, folder in enumerate(folders, 1):
        for f in glob.glob(os.path.join(folder, "reads_*__[0-9]*.jsonl")):
            task_, _, n = os.path.basename(f).rpartition("__")
            shutil.copy(f, os.path.join(out, "home", f"{task_}__{m}{n}"))
        path = os.path.join(folder, end_note)
        end = io.read_json(path) if os.path.exists(path) else dict(error="it left no end note: its job was cut off")
        print(f"machine {m}:", json.dumps({k: end.get(k) for k in ("ok", "stopped", "error") if k in end}))
