"""Host side: make the shipped package importable. A host module does ``import nm_pkg`` before ``import <package>``.

The archive beside this file is unpacked into a folder named by its sha256, and that folder goes on sys.path, so
``__file__``, data files and child processes (``PYTHONPATH=nm_pkg.PATH``) work as in a checkout. The host imports
handler modules afresh for every study, so this runs again each time: if the archive changed, every module of the old
package is dropped, so a warm host never runs stale code. Shipped flat beside the archive (``host_archive.files``); standard library only, never imported off a host.
"""
import hashlib
import importlib
import os
import shutil
import sys
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "shared_pkg.zip"), "rb") as fh:
    SHA256 = hashlib.sha256(fh.read()).hexdigest()
ROOT = os.path.join(HERE, "_shared_pkg")
PATH = os.path.join(ROOT, SHA256[:16])

with zipfile.ZipFile(os.path.join(HERE, "shared_pkg.zip")) as z:
    TOPS = sorted({n.split("/")[0] for n in z.namelist()})
    if not os.path.isdir(PATH):
        os.makedirs(ROOT, exist_ok=True)
        tmp = tempfile.mkdtemp(dir=ROOT)
        z.extractall(tmp)
        try:
            os.rename(tmp, PATH)
        except OSError:          # another process unpacked the same archive first
            shutil.rmtree(tmp, ignore_errors=True)

if sys.path[:1] != [PATH]:
    sys.path[:] = [PATH] + [p for p in sys.path if os.path.dirname(p) != ROOT]
    for name in [n for n in sys.modules if n.split(".")[0] in TOPS]:
        del sys.modules[name]
    importlib.invalidate_caches()
