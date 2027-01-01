"""Two separate checks before a study starts on a backend (docs/LOCAL_MAC.md):

- **Can it ever run there?** Wrong machine, model, precision or sampling settings, or a context that cannot fit this Mac's
  GPU limit. Waiting does not help: change the study or the backend.
- **Is it ready right now?** Packages, disk space for the files still to download, free memory, another local run, and for a
  cloud GPU the reservation and the provider's key.

``validate SPEC --backend B`` prints both. ``run`` and ``chain`` refuse a local-engine study on either, before the lock is
written and before the weights are downloaded. Nothing here starts a run, rents a GPU or sends a token.
"""
from __future__ import annotations

import fnmatch
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from interplab.common import env as cenv
from interplab.exp import mlx_engine as E
from interplab.exp.spec import Problem

GIB = 2 ** 30
WORK_BYTES = int(1.5 * GIB)        # room beside weights and context (an allowance, not a measurement; E.CACHE_BYTES is part of it)
DISK_SPARE = 3 * 10 ** 9           # the kit's rule: keep more than 3 GB of disk free
PACKAGES = ("mlx", "mlx-lm", "transformers")
INSTALL = 'uv pip install "mlx==0.33.0" "mlx-lm==0.32.2"'
OPTIONAL = ("generation_config.json", "chat_template.jinja")      # files a repository may lack; other settings apply then


# ------------------------------------------------------------------------------------------------ facts
def _output(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def free_memory(total, vm_stat):
    """The bytes no app holds: ``total`` minus what Activity Monitor calls "Memory Used" (app memory, wired and
    compressed), from the output of ``vm_stat``. None when it cannot be read."""
    page = re.search(r"page size of (\d+) bytes", vm_stat or "")
    n = {name: int(v) for name, v in re.findall(r"^([^:\n]+):\s+(\d+)\.?$", vm_stat or "", re.M)}
    try:
        used = n["Anonymous pages"] - n["Pages purgeable"] + n["Pages wired down"] + n["Pages occupied by compressor"]
    except KeyError:
        return None
    return total - used * int(page[1]) if page else None


def machine():
    """What this machine is. ``gpu_limit``: the bytes macOS lets the GPU keep in memory, None without MLX or Metal."""
    mac, limit = sys.platform == "darwin", None
    total = int((mac and _output("/usr/sbin/sysctl", "-n", "hw.memsize"))
                or os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    try:
        import mlx.core as mx
        if mx.metal.is_available():
            limit = int(mx.device_info()["max_recommended_working_set_size"])
    except Exception:   # noqa: BLE001  not installed, or no usable GPU: ``packages`` and ``gpu_limit`` None say so
        pass
    return dict(apple_silicon=mac and platform.machine() == "arm64",
                chip=(mac and _output("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")) or platform.machine(),
                os=f"macOS {platform.mac_ver()[0]}" if mac else platform.system(), memory_gb=round(total / GIB, 1),
                free_memory=free_memory(total, _output("/usr/bin/vm_stat")) if mac else None, gpu_limit=limit,
                on_battery=mac and "Battery Power" in (_output("/usr/bin/pmset", "-g", "batt") or ""))


def packages():
    """{package: installed version or None}."""
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def not_installed(have=None):
    """What a Mac study still needs installed, or None."""
    gone = [name for name, v in (have or packages()).items() if v is None]
    return f"not installed: {', '.join(gone)}. Run: {INSTALL} (needs Apple silicon and macOS 15 or newer)" if gone else None


def unsure_files(pin):
    """Which of the ``OPTIONAL`` files the repository may have and the local copy lacks. The Hub is asked once per model: the
    file is then fetched, or the cache remembers that there is none. Without a network the names stay."""
    from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache

    def unsure():
        return [n for n in OPTIONAL if try_to_load_from_cache(pin["repo"], n, revision=pin["revision"]) is None]
    if unsure():
        try:             # a quick question first: without a network, a download would be tried again for 20 seconds
            HfApi().model_info(pin["repo"], revision=pin["revision"], token=False, timeout=5)
        except Exception:   # noqa: BLE001
            return unsure()
        for name in unsure():
            try:
                hf_hub_download(pin["repo"], name, revision=pin["revision"], token=False)
            except Exception:   # noqa: BLE001  "no such file" is an answer too, and the cache keeps it
                pass
    return unsure()


def model_files(pin):
    """``dict(config, generation, chat, weight_bytes, to_download, unsure)`` of a pinned model. From the local cache when it
    holds every file the engine needs, else from the Hub's public listing (then only the small config files are fetched).
    ``unsure``: see ``unsure_files``."""
    folder, unsure = E.local_snapshot(pin), []
    if folder:
        unsure = unsure_files(pin)
        sizes = {p.name: p.stat().st_size for p in Path(folder).iterdir() if p.exists()}
        missing = 0
    else:
        from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache
        listing = HfApi().model_info(pin["repo"], revision=pin["revision"], files_metadata=True, token=False).siblings
        sizes = {f.rfilename: int(f.size or 0) for f in listing if any(fnmatch.fnmatch(f.rfilename, p) for p in E.FILES)}
        missing = sum(n for name, n in sizes.items()
                      if not isinstance(try_to_load_from_cache(pin["repo"], name, revision=pin["revision"]), str))
        for name in ("config.json", "generation_config.json", "tokenizer_config.json", "chat_template.jinja"):
            if name in sizes:
                folder = os.path.dirname(hf_hub_download(pin["repo"], name, revision=pin["revision"], token=False))
        if not folder or "config.json" not in sizes:
            raise FileNotFoundError("the repository has no config.json")
    return dict(config=E.read_json(folder, "config.json"), generation=E.read_json(folder, "generation_config.json"),
                chat=E.chat_template(folder),
                weight_bytes=sum(n for name, n in sizes.items() if name.endswith(".safetensors")), to_download=missing,
                unsure=unsure)


def cache_bytes_per_token(config):
    """The bytes one token of context takes in the key-value cache: a key and a value per layer, cache head and dimension,
    in the model's own number format (2 bytes; 4 for fp32)."""
    heads = config["num_attention_heads"]
    dim = config.get("head_dim") or config["hidden_size"] // heads
    width = 4 if (config.get("dtype") or config.get("torch_dtype")) == "float32" else 2
    return 2 * config["num_hidden_layers"] * (config.get("num_key_value_heads") or heads) * dim * width


def disk_free():
    from huggingface_hub.constants import HF_HUB_CACHE
    path = os.path.abspath(HF_HUB_CACHE)
    while not os.path.exists(path):
        path = os.path.dirname(path)
    return shutil.disk_usage(path).free


# ------------------------------------------------------------------------------------------------ the two checks
def _gib(n):
    return f"{n / GIB:.1f} GiB"


def _model_checks(pin, context, here, never, now, facts, thinking=None):
    """The checks that need the model's files: what it is, and whether its weights and context fit. ``thinking``: the
    study's ``enable_thinking``, None when no op sets it. False when there were no files to check."""
    try:
        m = model_files(dict(repo=pin.repo, revision=pin.revision))
    except Exception as e:   # noqa: BLE001  offline, a wrong revision, a private repo: say which
        name = f"{pin.repo}@{pin.revision[:12]}"
        if type(e).__name__ in ("RepositoryNotFoundError", "RevisionNotFoundError"):
            never.append(f"the Hugging Face Hub has no public {name}: check repo and revision")
        else:
            now.append(f"{name} is not complete in the local cache, and the Hugging Face Hub gave no file list: "
                       f"{type(e).__name__}: {str(e)[:200]}")
        return False
    config, kind = m["config"], E.precision_of(m["config"])
    if kind != pin.precision:
        never.append(f"the spec says {pin.precision}, but the files of {pin.repo} are {kind}")
    try:
        if E.unsupported(config):
            raise ValueError(E.unsupported(config))
        top_k, stop = E.sampling_of(config, m["generation"])
        facts.append(f"sampling: top_k {top_k}, top_p {E.TOP_P}, stop tokens {stop}, from " + (
            "its generation_config.json" if m["generation"] else "the engine's defaults for this kind of model" + (
                ". Not checked, for lack of a network: whether the repository has a generation_config.json that says otherwise"
                if "generation_config.json" in m["unsure"] else "")))
    except ValueError as e:
        never.append(f"{pin.repo}: {e}")
    if not m["chat"] and "chat_template.jinja" in m["unsure"]:
        now.append(f"the local copy of {pin.repo} has no chat template, and the Hub could not be asked whether the repository has "
                   "one: check again with a network connection")
    elif not m["chat"]:
        never.append(f"{pin.repo} has no chat template, so it cannot read a chat prompt: take an instruction-tuned model")
    elif E.thinking_problem(m["chat"], thinking):
        never.append(f"{pin.repo}: {E.thinking_problem(m['chat'], thinking)}")
    if context > (config.get("max_position_embeddings") or context):
        never.append(f"generation.max_model_len {context} is over the model's own limit of {config['max_position_embeddings']} tokens")
    if m["to_download"]:
        free = disk_free()
        facts.append(f"to download: {m['to_download'] / 1e9:.2f} GB; free disk {free / 1e9:.0f} GB")
        if free < m["to_download"] + DISK_SPARE:
            now.append(f"not enough disk: {m['to_download'] / 1e9:.1f} GB to download plus {DISK_SPARE / 1e9:.0f} GB to spare, and "
                       f"{free / 1e9:.1f} GB is free")
    else:
        facts.append("to download: nothing, the pinned files are in the local cache")
    try:
        per_token = cache_bytes_per_token(config)
    except KeyError as e:
        never.append(f"config.json has no {e}: the memory the model needs cannot be worked out")
        return True
    need = m["weight_bytes"] + per_token * context + WORK_BYTES
    facts.append(f"memory: about {_gib(need)} = weights {_gib(m['weight_bytes'])} + context of {context} tokens "
                 f"{_gib(per_token * context)} + {_gib(WORK_BYTES)} to work in")
    limit, free = here["gpu_limit"], here["free_memory"]
    if limit and need > limit:
        fits = (limit - m["weight_bytes"] - WORK_BYTES) // per_token
        never.append(f"it needs about {_gib(need)}, and this Mac's GPU may use {_gib(limit)}: " + (
            f"lower generation.max_model_len to {fits} or less, or take a smaller model" if fits > 0 else "take a smaller model"))
    elif free is not None and need > free and not cenv.on("ALLOW_LOW_MEMORY"):
        now.append(f"not enough free memory: it needs about {_gib(need)}, and {_gib(free)} is free. Close some apps, or give `run` "
                   "--allow-low-memory: macOS then makes room by moving other apps' memory to disk, and all gets slower")
    return True


def check(spec, backend="local"):
    """``dict(can_ever=[why not], right_now=[why not], facts=[lines])`` for this study on this backend. None in place of a
    list: not checked, or nothing found while a part could not be checked."""
    from interplab.common.design import is_test
    never, now, facts = [], [], []
    out = dict(can_ever=never, right_now=now, facts=facts)
    if not spec.engine:
        return _without_engine(spec, backend, out)
    if backend != "local":
        never.append(f"models.run names engine {spec.engine!r}, which runs on this Mac only: use --backend local (for a cloud "
                     "GPU, name the original model and no engine)")
        return dict(out, right_now=None)
    pin, context = spec.models["run"], spec.generation.max_model_len if spec.generation else None
    if not context:                # `interactive` skips the design rules, which ask for it too
        never.append("generation.max_model_len is not set: it bounds the memory the model needs")
        return dict(out, right_now=None)
    here, have = machine(), packages()
    if not_installed(have):
        now.append(not_installed(have))
    facts.append(f"machine: {here['chip']}, {here['os']}, {here['memory_gb']:g} GiB of memory; GPU limit "
                 f"{_gib(here['gpu_limit']) if here['gpu_limit'] else 'not known'}; free now "
                 f"{_gib(here['free_memory']) if here['free_memory'] is not None else 'not known'}")
    facts.append("packages: " + ", ".join(f"{k} {v or 'missing'}" for k, v in have.items()))
    if is_test():        # the tiny test model: its size does not matter, and a Linux machine can run it too
        from interplab.smoke.common import TINY
        facts.append("INTERPLAB_TEST=1: the tiny test model stands in for the study's model")
        if not E.local_snapshot(dict(repo=TINY["repo"], revision=TINY["rev"])):
            now.append("the tiny test model is not in the local cache: run `python -m interplab.doctor --fetch-tiny`")
        return out
    facts.append(f"model: {pin.repo}@{pin.revision[:12]}, {pin.precision}")
    if not here["apple_silicon"]:
        never.append(f"engine {spec.engine!r} needs a Mac with Apple silicon and an arm64 Python; this is {here['os']} on "
                     f"{platform.machine()}")
    elif have["mlx"] and not here["gpu_limit"]:
        never.append("MLX finds no Metal GPU on this machine (a sandbox hides it too: then use a plain terminal)")
    if here["on_battery"]:
        facts.append("power: on battery, so macOS may put this Mac to sleep in the middle of a run. Plug it in for a long one")
    seen = False
    if have["transformers"]:       # it brings huggingface_hub, which reads the cache
        thinking = next((o.args["enable_thinking"] for o in spec.ops if o.args.get("enable_thinking") is not None), None)
        seen = _model_checks(pin, int(context), here, never, now, facts, thinking)
    if not never and not (seen and here["gpu_limit"]):     # its files, or how much memory the GPU may use, are still unknown
        out["can_ever"] = None
    lock = E.GpuLock()
    busy = lock.take("a check")
    lock.release()
    if busy:
        now.append(busy)
    return out


def _without_engine(spec, backend, out):
    """A torch study. For a rented GPU these are the gates of a paid launch: whether the job fits that GPU is for the design
    rules and the author to say. On this machine nothing is checked."""
    if backend != "lambda":
        out["facts"].append("this study names no local engine: torch runs it on this machine's processor, with the tiny test model "
                            "(INTERPLAB_TEST=1) or, with --real-model, the study's own")
        return dict(out, can_ever=None, right_now=None)
    from interplab.exp import cli
    problem = cli.ledger_problem(spec, backend)
    if problem:
        out["right_now"].append(problem)
    if not os.environ.get("LAMBDA_CLOUD_API"):
        out["right_now"].append("LAMBDA_CLOUD_API is not set: renting a GPU needs the provider's API key")
    out["facts"] += [f"worst case {spec.worst_case_usd():.2f} USD of a {spec.cap_usd:.2f} USD cap",
                     "the design rules passed. Not checked: whether the model fits the GPU's memory, and whether a GPU is free at "
                     "this moment (`run` waits for one, --wait-capacity)"]
    return dict(out, can_ever=None)


def problems(spec, backend="local"):
    """Why a study on a local engine may not start, each as a ``Problem`` named after its check; [] for a torch study."""
    if not spec.engine:
        return []
    c = check(spec, backend)
    return [Problem("can_ever_run", m, "a job this backend can never finish") for m in c["can_ever"] or ()] + \
           [Problem("ready_right_now", m, "a run that stops halfway for lack of room or a package") for m in c["right_now"] or ()]


def render(c, backend):
    """What ``validate --backend`` prints."""
    lines = []
    for title, key in ((f"Can --backend {backend} ever run this study?", "can_ever"), ("Is it ready right now?", "right_now")):
        lines += [f"{title} {'not checked' if c[key] is None else 'no' if c[key] else 'yes'}"] + [f"  - {m}" for m in c[key] or ()]
    return "\n".join(lines + [f"  ({f})" for f in c["facts"]])
