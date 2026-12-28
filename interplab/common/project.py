"""What a project that uses this package tells it: its private values, its own parts, and how strict the checks on a launch are.

``current()`` gives the profile in force, read again at every call. A project that keeps its own profile names it once, as
``use("package.module:NAME")``, before anything here is imported (its ``__init__`` is a good place). With none, the kit's own
profile holds: the user's ``settings.json`` (``common/settings.py``) and the parts in this package.

Code entries are a callable or "module:name" text, loaded on first use; a missing or broken entry raises, it never means "skip the check".
"""
from dataclasses import dataclass
import functools
import importlib
import importlib.util
import os
import sys


def load(entry):
    """The callable an entry names."""
    if callable(entry):
        return entry
    module, sep, name = str(entry).partition(":")
    if not (module and sep and name):
        raise ValueError(f"profile entry is not \"module:name\": {entry!r}")
    found = getattr(importlib.import_module(module), name)
    if not callable(found):
        raise TypeError(f"profile entry {entry!r} is not callable")
    return found


@dataclass(frozen=True, kw_only=True)
class Profile:
    # the launcher's fields. No default on anything a check depends on.
    dataset: str                  # the private dataset the raw output is backed up to
    run_prefix: str               # folder of that dataset for runs, with {track}, ending in "/"
    ledger: str                   # the ledger file, relative to the project folder
    ledger_row: str               # the start of the one in-flight ledger line a run needs, with {track}
    max_cap_usd: float            # the ceiling: a run above either needs the user's words in its ledger line
    max_limit_min: float
    board: object                 # () -> bool: the shared GPU board is on
    # the GPU pool's fields (infra: gpu_pool, gpu_transport, lambda_session). None of them has a default.
    max_instances: int            # GPU instances on the account at once, every session counted
    ssh_key_name: object          # the key's name in the cloud account, or () -> name
    gpu_types: tuple              # instance types a plain launch tries, in order
    launch_types_env: str         # the environment variable that hands a run's own type list to lambda_backend
    handshake: object             # class: orders up, indexed and verified results down
    launch_refused: object        # class: the error of a launch refused before anything was rented
    lambda_backend: object        # (cfg, files, root, allow, wait_capacity, hourly_usd, max_usd=) -> a paid backend
    local_backend: object         # (cfg, files, root, python=, hourly_usd=, env=) -> a host on this machine, for tests
    fake_lambda_backend: object   # the same, looking like a rented host
    host_files: object            # () -> [path]: the files every GPU host gets
    early_dir: object             # (session) -> the folder its side fetcher fills
    telemetry_write: object       # (path, dict): appends one line to a log
    host_parts: object            # (name) -> callable: the pieces shared_host needs
    code_problems: object         # (cfg or None, [(name, bytes)]) -> why code may not go to a live host; empty: it may
    board_claims: object          # (live instance rows) -> count with other sessions' claims, or None; the entry None: no board
    shared_take: object           # (run args, cfg, files, one worker's USD, log=) -> take(worker id), or None; the entry None: no board
    board_attach: object          # (shared host): before a study attaches to a host this session offered; the entry None: no board
    # how the project runs this code
    package: str                  # the import name its command lines use: ``python -m <package>.exp``. A project's own name must lead to the same modules
    env_prefix: str               # its settings are named <env_prefix>TEST, <env_prefix>DEADLINE_UNIX, ...
    strict: bool                  # the kit's extra stops: a typed --experimental, the ledger gate, test runs marked apart, a key scan of every launch command, no verdict without a lock
    host_config: object           # () -> path of the host config, the one file of named values every GPU host reads
    build_cfg: object             # (host modules, overrides, test=) -> the host config of one run
    extras: object                # (name) -> callable: this project's additions to the study commands (board, launcher), or None
    studies: str = "neurons/studies"             # the study folders, relative to the project's package folder
    run_id_env: str = "FACTORY_RUN_ID"
    approved_refs: tuple = ("origin/main",)      # a paid run's commit must be on one of these
    live_runs: int = 1                           # shared runs live at once, small ones included, each with its own ledger row
    in_a_row: int = 1                            # shared runs one after another on one GPU
    small_max_expected_usd: float = None         # small runs; any of these six unset: none allowed
    small_max_usd: float = None                  # the worst case
    small_day_usd: float = None
    small_ledger: str = None                     # relative to the project folder
    small_marker: str = None
    small_by: str = None                         # the one session that launches them

    def __post_init__(self):
        if type(self.max_instances) is not int or self.max_instances < 1:
            raise ValueError("profile: max_instances must be a whole number of at least 1")
        if type(self.live_runs) is not int or not 1 <= self.live_runs <= self.max_instances:
            raise ValueError("profile: live_runs must be a whole number from 1 to max_instances")
        if type(self.in_a_row) is not int or self.in_a_row < 1:
            raise ValueError("profile: in_a_row must be a whole number of at least 1")

    def hook(self, name):
        """The callable of a code entry. A missing or broken one raises."""
        return load(getattr(self, name))

    def board_hook(self, name):
        """The same for the board entries, which may say None: this project has no board."""
        if name not in ("board_claims", "shared_take", "board_attach"):
            raise ValueError(f"{name!r} is not a board entry")
        return None if getattr(self, name) is None else self.hook(name)

    def home(self):
        """The folder of this project's own import package."""
        return os.path.abspath(next(iter(importlib.util.find_spec(self.package).submodule_search_locations)))

    def root(self):
        """The folder that holds it. Every child process starts here, so ``python -m <package>...`` finds the project; runs/ and paths kept in records are relative to it."""
        return os.path.dirname(self.home())

    def studies_dir(self):
        return os.path.normpath(os.path.join(self.home(), self.studies))

    def module(self, name):
        """The module name for ``python -m`` in this project: module("infra.lambda_session")."""
        return f"{self.package}.{name}"

    def env(self, name):
        """The name this project gives a setting: env("TEST")."""
        return self.env_prefix + name

    def extra(self, name):
        """This project's own addition of that name, or None when it has none."""
        return None if self.extras is None else self.hook("extras")(name)

    def prefix(self, track, run_id):
        return self.run_prefix.format(track=track) + run_id

    def row(self, track):
        return self.ledger_row.format(track=track)


_ENTRY = None


def use(entry):
    """Name the project's profile ("module:NAME"), read at each ``current()``. A second, different name is refused: half the code would follow the first."""
    global _ENTRY
    if _ENTRY not in (None, entry):
        raise RuntimeError(f"a profile is already in use ({_ENTRY}); {entry} came second")
    if _ENTRY is None and "interplab.infra.gpu_transport" in sys.modules:
        raise RuntimeError(f"the profile {entry} came too late: the launch code is already loaded with the kit's own limits. Import your project first")
    _ENTRY = entry


def current():
    """The profile in force."""
    if _ENTRY is None:
        return kit()
    module, _, name = _ENTRY.partition(":")
    found = getattr(importlib.import_module(module), name)
    if not isinstance(found, Profile):
        raise TypeError(f"{_ENTRY} is not a Profile")
    return found


def kit():
    """The kit's own profile, with the limit that settings.json holds now."""
    from interplab.common import settings
    return _kit(settings.max_gpu_instances())


@functools.lru_cache(maxsize=None)
def _kit(max_instances):
    back, session, smoke = "interplab.infra.backends:", "interplab.infra.gpu_session:", "interplab.smoke."
    return Profile(dataset="", run_prefix="studies/{track}/", ledger="ledger/BUDGET.md", ledger_row="", max_cap_usd=0.0, max_limit_min=0.0, board=no_board,
                   max_instances=max_instances, ssh_key_name="interplab.infra.lambda_session:resolve_ssh_key", gpu_types=(), launch_types_env="INTERPLAB_LAUNCH_TYPES",
                   handshake=session + "Handshake", launch_refused=back + "LaunchRefused", lambda_backend=back + "LambdaWaitBackend", local_backend=back + "LocalBackend",
                   fake_lambda_backend=smoke + "fake_lambda:FakeLambdaBackend", host_files=back + "host_files", early_dir=back + "early_dir",
                   telemetry_write="interplab.common.telemetry:_write", host_parts="interplab.infra.backends:host_part", code_problems=session + "code_problems",
                   board_claims=None, shared_take=None, board_attach=None, package="interplab", env_prefix="INTERPLAB_", strict=True,
                   host_config="interplab.common.hostcfg:host_config", build_cfg="interplab.common.hostcfg:build_cfg", extras=None,
                   studies="../studies", run_id_env="INTERPLAB_RUN_ID")


def no_board():
    return False
