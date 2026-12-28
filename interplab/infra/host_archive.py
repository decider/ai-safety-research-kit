"""The package as one archive for GPU hosts. The same sources give the same bytes, so its sha256 is a pin.

``files()`` returns the two files a host needs: the archive (only the sub-folders in ``HOST_PART``; the whole package
does not fit in the boot bundle) and ``nm_pkg.py``, which unpacks it on the host. A host module then does
``import nm_pkg`` before ``import interplab...``.
"""
import hashlib
import os
import tempfile
import zipfile
from pathlib import Path

NAME = "shared_pkg.zip"
KEEP = (".py", ".json")
PACKAGE = Path(__file__).resolve().parents[1]
HOST_PART = ("host", "common", "config")
SENDER_ONLY = {f"common/{n}.py" for n in ("hostcfg", "live_lock", "llm", "no_batches", "outgoing", "paid", "pytest_guards", "watch")} | {"doctor.py"}
# used only on the machine that sends the work (a host holds no key and calls no model API); left out so the boot bundle stays under its limit
SHIM = Path(__file__).resolve().with_name("nm_pkg.py")


def pack(package_dir, out_dir, only=()) -> Path:
    """``<out_dir>/shared_pkg.zip`` holding ``<package name>/...``. Sorted names, fixed times, stored (not compressed):
    the launch bundle compresses it anyway, and the key scan of the job files can still read the text. ``only``:
    the sub-folders a host needs (the whole kit does not fit in the boot bundle)."""
    src, out = Path(package_dir), Path(out_dir) / NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix in KEEP and "__pycache__" not in p.parts
                   and (not only or len(p.relative_to(src).parts) == 1 or p.relative_to(src).parts[0] in only)
                   and not (only and p.relative_to(src).as_posix() in SENDER_ONLY))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for p in files:
            info = zipfile.ZipInfo(f"{src.name}/{p.relative_to(src).as_posix()}", date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            z.writestr(info, p.read_bytes())
    return out


def files(package_dir=PACKAGE, out_root=None) -> list:
    """[archive, shim] for a job's host files. The archive is built under a folder named by the sources' sha256 (safe
    for several drivers at once; written whole, then renamed into place)."""
    out_root = Path(out_root or Path(tempfile.gettempdir()) / f"interplab_host_{os.getuid()}")
    out_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=out_root))
    built = pack(package_dir, stage, only=HOST_PART)
    target = out_root / hashlib.sha256(built.read_bytes()).hexdigest()[:16] / NAME
    target.parent.mkdir(exist_ok=True)
    os.replace(built, target)
    stage.rmdir()
    return [str(target), str(SHIM)]
