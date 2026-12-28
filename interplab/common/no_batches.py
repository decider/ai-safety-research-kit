"""The Batches API is off: direct Messages calls through a bounded pool only (a batch can stall a study for hours). Every code path
that could create or collect a batch calls :func:`check` first, so it fails loudly.

The one way around it: the user asks for Batches by name, and the session that runs the work sets ``INTERPLAB_OWNER_ALLOWS_BATCHES=1``
itself. A project that brings its own settings prefix has its own name for this switch, and only that name counts there.
Nothing here sets it, and no default turns it on.
"""
import os

from interplab.common import project

OVERRIDE = "OWNER_ALLOWS_BATCHES"


class BatchesBanned(RuntimeError):
    """A Batches API path was used without the user's by-name override."""


def override_env():
    """The one variable that lifts the ban: the project's own name, never the other prefix."""
    return project.current().env(OVERRIDE)


def allowed():
    return os.environ.get(override_env()) == "1"


def check(where):
    if not allowed():
        raise BatchesBanned(f"{where}: the Batches API is off here. Use direct Messages calls with a bounded pool. Only the "
                            f"user can lift this, by name, with {override_env()}=1 in the session that runs the work.")
