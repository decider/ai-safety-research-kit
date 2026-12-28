"""Test helper: check an archive that must be good once per process, and skip the check for a copy with exactly the same content.

Tests that change one value in a copied archive first show that the copy was good. The copies are the same bytes, so checking each one
again only costs time. A copy that differs in any path or byte is checked in full."""
import hashlib
from pathlib import Path

SEEN = set()


def content_hash(root):
    """One sha256 over every path below ``root`` and every file's bytes."""
    h, root = hashlib.sha256(), Path(root)
    for path in sorted(root.rglob("*")):
        data = path.read_bytes() if path.is_file() else None
        h.update(repr((path.relative_to(root).as_posix(), None if data is None else hashlib.sha256(data).hexdigest())).encode())
    return h.hexdigest()


def good(root, check):
    """``check(root)`` must pass; it is run unless this same ``check`` has passed on the same content before. A failed check is never remembered."""
    key = (check, content_hash(root))
    if key not in SEEN:
        check(root)
        SEEN.add(key)
