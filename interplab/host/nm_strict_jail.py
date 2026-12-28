"""A strict jail for a batch of untrusted programs: no network, its own process list, a user without rights, an empty environment. If any of that cannot be had, nothing is run.

You give a trusted script of yours (it runs the untrusted code, in child processes with its own time and memory limits) and the name of one of its functions; the jail calls that function once
for every list of arguments, inside, and brings the results back:

    nm_strict_jail.call("my_grader.py", "grade", [[task, answer], [task, other_answer]], python="/var/tmp/jail/bin/python", workers=4)

When to take which: this one for many programs at once, on a machine where you are root (a rented GPU host is one), when the code may import packages of the jail's own Python and when a run
without isolation must never happen. `nm_jail.py` for one test file against a few files an agent wrote: it needs no root and also refuses files outside its folder, but it runs on without the
network wall where the machine cannot give one.

What it does not do: the program can still read files of the machine that every user may read, and open devices that every user may open. So keep secrets readable by root only.

The script may import only the standard library and what `python` has. That Python must be readable by a user without rights, so not in /root:
    UV_PYTHON_INSTALL_DIR=/var/tmp/jail_python uv venv --python 3.12 --python-preference only-managed /var/tmp/jail
Needs Linux, root, `unshare` and `setpriv`. Host file: standard library only, no work at import."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

UID = 65534          # nobody


def command(python, script, *args):
    """The command line that runs `script` in the jail."""
    return ["unshare", "-n", "-p", "-f", "--kill-child", "--mount-proc", "setpriv", f"--reuid={UID}", f"--regid={UID}",
            "--clear-groups", "--no-new-privs", "env", "-i", python, "-I", script, *args]


def call(script, function, calls, python, workers=2):
    """`function(*args)` of the file `script` for each list of arguments in `calls` (all of it JSON), `workers` at a time; the results in order. SystemExit if the jail cannot be built, was not
    isolated, or a call raised."""
    if not os.path.exists(python):
        raise SystemExit(f"{python} is missing (see this module's docstring)")
    name = os.path.basename(script)
    me = "nm_strict_jail.py"
    if name in (me, "job.json"):
        raise ValueError(f"the script may not be called {name}")
    with tempfile.TemporaryDirectory(prefix="jail_") as d:
        shutil.copy(script, d)
        shutil.copy(__file__, os.path.join(d, me))
        with open(os.path.join(d, "job.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(script=name, function=function, calls=list(calls), workers=workers), fh)
        for x in (".", name, me, "job.json"):
            os.chown(os.path.join(d, x), UID, UID)
        p = subprocess.run(command(python, os.path.join(d, me), "inside", d), cwd=d, env={}, capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(f"the jail failed ({p.returncode}): {p.stderr[-800:]}")
        out = json.loads(p.stdout)
    if out["uid"] == 0 or out["interfaces"] != ["lo"]:
        raise SystemExit(f"the jail was not isolated: uid {out['uid']}, interfaces {out['interfaces']}")
    return out["results"]


def _inside(folder):
    import importlib.util
    import socket
    with open(os.path.join(folder, "job.json"), encoding="utf-8") as fh:
        j = json.load(fh)
    spec = importlib.util.spec_from_file_location(os.path.splitext(j["script"])[0], os.path.join(folder, j["script"]))
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    with ThreadPoolExecutor(j["workers"]) as pool:
        results = list(pool.map(lambda args: getattr(script, j["function"])(*args), j["calls"]))
    json.dump(dict(uid=os.getuid(), interfaces=[n for _, n in socket.if_nameindex()], results=results), sys.stdout)


if __name__ == "__main__":
    if sys.argv[1:2] == ["inside"]:
        _inside(sys.argv[2])
