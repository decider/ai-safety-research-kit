"""What every training loop's `make` does: write a machine's job folder and settings, check a pinned input, splice files into a launch line, price a rental and read the command line.

A loop keeps only its own values (seeds, copies, limits, prices, the files its job ships) and calls these; `main` gives its `make` the commands `files`, `price` and `launch`."""
import argparse
import json
import os
import shlex

from interplab.common import io, project
from interplab.host.nm_orders import sha256_file

_P = project.current()          # the project's own names for the launcher and its settings
PREFIX = f"{_P.env('SINGLE_LAUNCH_POST')}=1 {_P.env('NOTEBOOK_SILENT_MINUTES')}=6 PYTHONPATH=. python -m {_P.module('core.launch')} "          # one launch request; a notebook silent 6 minutes ends it


def job_folder(out, which="a"):
    """The job folder of machine `which` under a loop's data folder."""
    return os.path.join(out, f"job_{which}")


def write_settings(C, here, folder, which="a"):
    """The settings, twice the same: `settings_{which}.json` in the loop's folder `here` (committed) and `loop_config.json` in the job folder. Returns C."""
    os.makedirs(folder, exist_ok=True)
    for path in (os.path.join(here, f"settings_{which}.json"), os.path.join(folder, "loop_config.json")):
        io.write_json(path, C)
    return C


def pinned_input(folder, name, fetch, sha256):
    """`fetch(folder)` puts the file into the job folder and returns its path; anything but the planned bytes stops. Returns {name: sha256}, a job's `inputs`."""
    os.makedirs(folder, exist_ok=True)
    got = sha256_file(fetch(folder))
    if got != sha256:
        raise SystemExit(f"the {name.split('.')[0]} is not the planned one: {got}")
    return {name: got}


def ship(cmd, files):
    """The launch line `cmd` (a list) with these repository files shipped ahead of the ones it already names."""
    at = cmd.index("--file")
    return cmd[:at] + [x for f in files for x in ("--file", f)] + cmd[at:]


def fetch(cmd, patterns):
    """The launch line `cmd` with these file patterns brought back too."""
    return cmd + [x for p in patterns for x in ("--fetch", p)]


def price(hourly, limit, parts=None, likely=None, machines=None, extra=0):
    """Minutes and USD of a rental. `likely` minutes, or the sum of `parts`; with `machines` the USD are for all of them; `extra`: minutes some of them take on top."""
    likely = sum(parts.values()) if likely is None else likely
    n = 1 if machines is None else machines
    out = dict(parts=parts) if parts is not None else {}
    if machines is not None:
        out["machines"] = machines
    out.update(likely_minutes=likely, likely_usd=round((n * likely + extra) / 60 * hourly, 2), limit_minutes=limit, limit_usd=round(n * limit / 60 * hourly, 2))
    return out


def main(argv, doc, files, price, launch, job, machines=None, options=None, prefix=PREFIX):
    """`files`, `price` or `launch`. One machine: `files()`, `job()`, `launch()`. Several (`machines`, their names): each takes the name; `files` without --machine does all,
    `launch` needs one. `options`: {flag: argparse arguments} a loop adds, handed to `files` by name. `prefix`: what stands before the launch line."""
    ap = argparse.ArgumentParser(description=doc.split("\n")[0])
    ap.add_argument("cmd", choices=["files", "price", "launch"])
    if machines is not None:
        ap.add_argument("--machine", choices=sorted(machines))
    names = [ap.add_argument(flag, **kw).dest for flag, kw in (options or {}).items()]
    a = ap.parse_args(argv)
    if a.cmd == "price":
        print(json.dumps(price(), indent=1))
        return
    which = () if machines is None else (a.machine,)
    if a.cmd == "files":
        for m in [()] if machines is None else [(x,) for x in ([a.machine] if a.machine else machines)]:
            C = files(*m, **{n: getattr(a, n) for n in names})
            print(json.dumps(dict(job=job(*m), seed=C["seed"], copies=[t["name"] for t in C["tracks"]])))
    elif machines is not None and not a.machine:
        ap.error("give --machine")
    else:
        print(prefix + shlex.join(launch(*which)))
