"""A run-scoped, persisted count of instance allocations, written BEFORE each launch request.

One file (``launch_limit.json`` in a pool's work dir) is shared by two layers, so the guarantee holds at every place an instance can be created:

- the pool (``Pool(max_launches=N)``): ``allocations``, one for each worker start and each re-launch inside a worker's host session;
- the POST itself (``lambda_session.Launcher.try_launch``, found through the env var ``ENV``): ``posts``, one for each request that could create
  an instance, including a second request to another region after a refusal and a controller retry after a timeout.

Each layer refuses once its count has reached ``max_launches``. The file is changed under an exclusive lock (the pool and the launch process
are different processes) and written with fsync and an atomic replace. It fails closed: a file that cannot be read or is not valid means no
launch, never a fresh count. A missing file is a run that has not started (count 0). Nothing here talks to a provider or the network."""
import contextlib
import fcntl
import json
import os
import time

from interplab.common import project

ENV = project.current().env("LAUNCH_LIMIT_FILE")      # the name this project writes; it is read under either prefix (common/env.py)
FILE = "launch_limit.json"
SCHEMA = "launch_limit.v1"


class LaunchLimit(RuntimeError):
    """The run has made its allowed allocations, or the counter cannot be trusted: no launch."""


def fresh(max_launches=None):
    return dict(schema=SCHEMA, max_launches=max_launches, allocations=0, posts=0, reserved=[], log=[])


def _valid(st):
    def count(v):
        return type(v) is int and v >= 0
    return (isinstance(st, dict) and st.get("schema") == SCHEMA and (st.get("max_launches") is None or (type(st["max_launches"]) is int and st["max_launches"] >= 1))
            and count(st.get("allocations")) and count(st.get("posts")) and isinstance(st.get("reserved"), list)
            and all(isinstance(w, str) for w in st["reserved"]) and isinstance(st.get("log"), list))


def load(path):
    """The state in ``path``: a fresh one when the file is not there; ``LaunchLimit`` when it cannot be read or is not valid."""
    try:
        with open(path) as fh:
            st = json.load(fh)
    except FileNotFoundError:
        return fresh()
    except (OSError, ValueError) as e:
        raise LaunchLimit(f"launch counter {path} cannot be read ({type(e).__name__}); no launch") from None
    if not _valid(st):
        raise LaunchLimit(f"launch counter {path} is not valid; no launch")
    return st


def _write(path, st, now):
    st["updated"] = round(now(), 3)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(st, fh, indent=1, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    fd = os.open(os.path.dirname(os.path.abspath(path)) or ".", os.O_RDONLY)      # the rename itself must survive a crash too
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextlib.contextmanager
def locked(path):
    """An exclusive lock for a read-change-write of the counter (another process may be taking a POST slot at the same moment)."""
    with open(path + ".lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def limit_of(st, pool_max=None):
    """The smaller of the pool's own limit and the one in the file (a restart with a larger number does not raise it)."""
    values = [v for v in (pool_max, st.get("max_launches")) if v is not None]
    return min(values) if values else None


def start(path, max_launches, now=time.time):
    """Write the limit into the file (a fresh file when none is there). A file that is not valid is left as it is: every layer then refuses."""
    with locked(path):
        st = load(path)
        st["max_launches"] = limit_of(st, max_launches)
        _write(path, st, now)
        return st


def take_slot(path, who, why, max_launches, *, reserve, now=time.time):
    """Count one allocation for worker ``who`` and write it down, or raise ``LaunchLimit``. ``reserve``: a slot held for a worker whose own
    launch is the next thing it does; that launch then consumes the slot instead of counting again."""
    with locked(path):
        st = load(path)
        if not reserve and who in st["reserved"]:
            st["reserved"].remove(who)
            st["log"].append(dict(worker=who, event="launch", at=round(now(), 3), why=why))
            st["max_launches"] = limit_of(st, max_launches)
            _write(path, st, now)
            return st["allocations"]
        limit = limit_of(st, max_launches)
        if limit is not None and st["allocations"] >= limit:
            raise LaunchLimit(f"launch limit reached: {st['allocations']} of {limit} allowed instance allocations already made; "
                              f"no replacement host ({who}: {why}; see {FILE})")
        st["allocations"] += 1
        if reserve:
            st["reserved"].append(who)
        st["max_launches"] = limit
        st["log"].append(dict(worker=who, event="reserve" if reserve else "launch", at=round(now(), 3), why=why))
        _write(path, st, now)
        return st["allocations"]


def take_post(path, who, *, now=time.time):
    """Count one launch request, before it is made. Fails closed: a missing file, one that is not valid, or one with no limit means no request."""
    with locked(path):
        if not os.path.exists(path):
            raise LaunchLimit(f"launch counter {path} is missing although {ENV} is set; no launch request")
        st = load(path)
        limit = st.get("max_launches")
        if limit is None:
            raise LaunchLimit(f"launch counter {path} has no limit although {ENV} is set; no launch request")
        if st["posts"] >= limit:
            raise LaunchLimit(f"launch limit reached: {st['posts']} of {limit} allowed launch requests already made; no second request ({who}; see {FILE})")
        st["posts"] += 1
        st["log"].append(dict(worker=who, event="post", at=round(now(), 3)))
        _write(path, st, now)
        return st["posts"]
