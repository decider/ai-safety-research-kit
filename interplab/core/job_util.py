"""How a job folder is packed: the job's last command, ``runner.py``, and the standard-library helpers in ``nm_orders.py``.

A job folder is flat: on the host ``runner.py`` imports ``nm_orders`` by its bare name. Every packager that needs ``runner.py`` calls :func:`copy_runner`, which
copies both. A project with its own ``runner.py`` names it in its profile (``extras``: ``runner_file``). This module itself is not uploaded.

A project may keep a pointer (a few lines that lead to a file of this package) under an old path. A pointer cannot run on a host, so whatever copies files into a
job passes each one through :func:`shipped`.
"""
import ast
import importlib.util
import os
import shutil

from interplab.common import project

ROOT = project.current().root()
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _runner():
    own = project.current().extra("runner_file")
    return own() if own else os.path.join(PKG, "core", "job", "runner.py")


RUNNER_FILES = (_runner(), os.path.join(PKG, "host", "nm_orders.py"))


def pointer_target(path):
    """The file a pointer leads to, or None when ``path`` is an ordinary file. A pointer ends by putting another module in its own place in ``sys.modules``;
    one whose target cannot be found raises, so it is never sent."""
    path = str(path)
    if not path.endswith(".py") or not os.path.isfile(path) or os.path.getsize(path) > 2000:
        return None
    with open(path) as fh:
        text = fh.read()
    if "sys.modules[__name__]" not in text:
        return None
    tree = ast.parse(text)
    if not any(isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "sys.modules[__name__]" for n in ast.walk(tree)):        # also under "else:"
        return None
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "interplab":
            spec = importlib.util.find_spec(f"{node.module}.{node.names[0].name}")
            if spec and spec.origin and os.path.isfile(spec.origin):
                return spec.origin
    raise ValueError(f"{path} points to another file that cannot be found; it cannot be sent to a host")


def shipped(path):
    """The file to send for ``path``: the real one when ``path`` is a pointer, else ``path``."""
    return pointer_target(path) or str(path)


def copy_runner(job):
    """Copy ``runner.py`` and ``nm_orders.py`` into the job directory ``job``; returns their paths there."""
    out = []
    for src in RUNNER_FILES:
        shutil.copy(src, job)
        out.append(os.path.join(job, os.path.basename(src)))
    return out
