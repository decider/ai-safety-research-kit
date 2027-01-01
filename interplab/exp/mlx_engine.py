"""Text generation on this Mac's GPU through MLX: the engine behind ``models.run.engine: "mlx"`` (docs/LOCAL_MAC.md).

It runs the ops ``generate`` and ``agent_episode`` with the same unit args, chat template call, seed per reply and result
fields as the torch code on a GPU host (``HFPolicy`` in ``interplab/host/nm_exp_agent.py``). The same seed still gives other
text than torch: the two libraries draw random numbers differently.

- MLX is imported only when a model loads, and no GPU host ever gets this file.
- One model at a time on the whole machine (``GpuLock``). The lock ends with the process, however the process ends.
- Every unit starts with an empty cache, so its result never depends on the units before it. Within a unit, the part of the
  prompt that was already read is kept: an agent episode would otherwise read its whole history again on every turn.
- Every result carries ``ran_on``: the model files' hash, versions, chip and sampling settings needed to repeat it.
- A failed GPU command is the machine's failure, not the unit's: the unit is tried once more, then the run stops with no
  result saved for it, so the same command sends it again.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from interplab.exp import ops as O
from interplab.exp import rules as R
from interplab.host import nm_exp_agent as AG
from interplab.host import nm_exp_ops

ENGINE = "mlx"
TOP_P = 0.95                 # what ``HFPolicy`` uses; no op has an arg for it
CACHE_BYTES = 2 ** 29        # the freed memory MLX may keep for later. By its own default that grows up to the GPU's limit
LOCK_PATH = "~/.cache/interplab/local_gpu.lock"
GPU_ERROR = re.compile(r"\[(metal|malloc)", re.I)       # how MLX begins the message of a failed GPU command or allocation
FILES = ("*.json", "*.safetensors", "*.jinja", "*.txt", "*.model")     # what a download takes: never a repository's *.py
HASHED = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
# Qwen's own MLX repos have no generation_config.json. These are the values from the same models' original repos.
GENERATION_DEFAULTS = {t: dict(top_k=20, eos_token_id=[151645, 151643]) for t in ("qwen3", "qwen3_moe")}
# generation_config.json keys that are applied here or do not change what is drawn. Any other key is refused.
GENERATION_KEYS = {"_from_model_config", "bos_token_id", "do_sample", "eos_token_id", "max_length", "max_new_tokens",
                   "pad_token_id", "temperature", "top_k", "top_p", "transformers_version"}


# ------------------------------------------------------------------------------------------------ the model's files
def missing_files(folder):
    """The files the engine reads that are not in ``folder``. Only weights, tokenizer and config are needed, so a snapshot
    fetched with just those is complete."""
    need, index = {"config.json", "tokenizer.json", "tokenizer_config.json"}, "model.safetensors.index.json"
    weights = [p.name for p in Path(folder).glob("model*.safetensors")]
    if read_json(folder, index):
        need |= set(read_json(folder, index)["weight_map"].values())
    else:
        need.add(index if any("-of-" in name for name in weights) else "model.safetensors")
    return sorted(n for n in need if not os.path.exists(os.path.join(folder, n)))      # a link to nothing is missing too


def local_snapshot(pin):
    """The pinned snapshot's folder if the local Hugging Face cache holds every file the engine reads, else None. No network.
    (``snapshot_download`` would refuse a snapshot that was fetched without the README.)"""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    path = try_to_load_from_cache(pin["repo"], "config.json", revision=pin["revision"])
    folder = os.path.dirname(path) if isinstance(path, str) else None
    return folder if folder and not missing_files(folder) else None


def read_json(folder, name):
    """One JSON file of the model, or None when the repository has none."""
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def chat_template(folder):
    """The text of the model's chat template, "" when it has none."""
    path = os.path.join(folder, "chat_template.jinja")
    if os.path.exists(path):
        with open(path) as fh:
            return fh.read()
    return str((read_json(folder, "tokenizer_config.json") or {}).get("chat_template") or "")


def thinking_problem(template, enable_thinking):
    """Why ``enable_thinking`` (None: not set) cannot be honored, or None. A template without the switch ignores it without
    a word: Qwen/Qwen3-1.7B-MLX-4bit has one, unlike the other official Qwen3 models."""
    if enable_thinking is not None and "enable_thinking" not in template:
        return "enable_thinking is set, but the model's chat template has no such switch and would ignore it"
    return None


def files_sha256(folder):
    """One hash over the files that decide a reply (``HASHED`` and the weights): sha256 of the lines "<name> <sha256 of the
    file>", in name order. Other files of the repository may be there or not."""
    h = hashlib.sha256()
    names = [n for n in HASHED if os.path.exists(os.path.join(folder, n))] + [p.name for p in Path(folder).glob("model*.safetensors")]
    for name in sorted(names):
        with open(os.path.join(folder, name), "rb") as fh:
            h.update(f"{name} {hashlib.file_digest(fh, 'sha256').hexdigest()}\n".encode())
    return h.hexdigest()


def precision_of(config):
    """The precision of an MLX repo's files as the spec names it ("4bit", "bf16", ...), read from its config.json."""
    if config.get("quantization"):
        return f"{config['quantization'].get('bits')}bit"
    if config.get("quantization_config"):
        return "quantized for another engine"
    dtype = str(config.get("dtype") or config.get("torch_dtype"))
    return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32"}.get(dtype, dtype)


def unsupported(config):
    """Why mlx-lm cannot load this model, or None. It asks mlx-lm itself, so the answer fits the installed version."""
    if config.get("model_file"):
        return "it needs Python code from its own repository, which is never run here"
    try:
        from mlx_lm.utils import _get_classes
    except ImportError:            # not installed: ``preflight.packages`` says so
        return None
    try:
        _get_classes(config)
    except Exception as e:   # noqa: BLE001  whatever its loader would stumble over
        return f"mlx-lm cannot load it: {e}"
    return None


def sampling_of(config, generation):
    """(top_k, stop token ids) for this model, as transformers would use them: from its generation_config.json
    (``generation``), or from ``GENERATION_DEFAULTS`` when it has none. ValueError when the engine cannot follow it."""
    generation = generation or GENERATION_DEFAULTS.get(config.get("model_type"))
    if not generation:
        raise ValueError(f"there is no generation_config.json, and the engine has no defaults for model type "
                         f"{config.get('model_type')!r} (known: {sorted(GENERATION_DEFAULTS)})")
    other = sorted(k for k, v in generation.items() if k not in GENERATION_KEYS and v is not None)
    if other:
        raise ValueError(f"its generation_config.json also sets {other}, which this engine does not apply")
    stop = generation.get("eos_token_id", config.get("eos_token_id"))
    stop = stop if isinstance(stop, list) else [stop]
    if None in stop:
        raise ValueError("neither generation_config.json nor config.json names a stop token (eos_token_id)")
    top_k = generation.get("top_k")
    return (50 if top_k is None else int(top_k)), sorted(stop)      # 50: transformers' default


# ------------------------------------------------------------------------------------------------ sampling
def warp(logits, temperature, top_k, top_p):
    """``logits`` after temperature, then top-k, then top-p: the order and the rules of transformers' sampler. (mlx-lm's own
    sampler applies the temperature last, so the same settings would draw from another distribution.)"""
    import mlx.core as mx
    x = logits.astype(mx.float32) / temperature
    if 0 < top_k < x.shape[-1]:
        x = mx.where(x < mx.min(mx.topk(x, top_k, axis=-1), axis=-1, keepdims=True), -mx.inf, x)
    if top_p < 1:
        order = mx.argsort(x, axis=-1)                                 # ascending
        s = mx.take_along_axis(x, order, axis=-1)
        drop = mx.cumsum(mx.softmax(s, axis=-1), axis=-1) <= 1 - top_p
        x = mx.put_along_axis(x, order, mx.where(drop, -mx.inf, s), axis=-1)
    return x


class GpuFailed(BaseException):
    """A GPU command or allocation failed. No ``Exception``, so that neither an episode nor a unit records it as a result."""


class MLXRuntime:
    """One loaded model: its tokenizer and a seeded sampler. Tests stand in a fake with the same few attributes."""

    def __init__(self, folder, top_k, stop_ids):
        import mlx.core as mx
        from mlx_lm.utils import load_model
        from transformers import AutoTokenizer
        self.mx, self.top_k, self.stop_ids = mx, top_k, set(stop_ids)
        mx.set_cache_limit(CACHE_BYTES)
        # No mx.set_wired_limit, unlike mlx-lm's own commands: it gains a few percent of speed, and with it an open macOS bug
        # can crash the whole machine (github.com/ml-explore/mlx/issues/3186).
        self.model, _ = load_model(Path(folder))
        self.tok = AutoTokenizer.from_pretrained(folder)
        self.reset()

    def reset(self):
        """Forget the last prompt and count memory anew (called before each unit)."""
        self.cache, self.read = None, []
        self.mx.reset_peak_memory()

    def settle(self):
        """Wait for the step in flight and forget the prompt. MLX throws the error of a failed GPU command here once more and
        then clears it, so the next reply starts clean."""
        from mlx_lm.generate import generation_stream
        try:
            self.mx.synchronize(generation_stream)
        except RuntimeError:
            pass
        self.reset()
        self.mx.clear_cache()

    def peak_gib(self):
        """The most memory in use at once since ``reset``, weights included (without the up to ``CACHE_BYTES`` kept for later)."""
        return round(self.mx.get_peak_memory() / 2 ** 30, 2)

    def sample(self, ids, cap, *, seed, temperature, top_p):
        """Up to ``cap`` new token ids after the prompt ``ids``; the last one is a stop token if the model ended by itself."""
        from mlx_lm.generate import generate_step
        from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache, trim_prompt_cache
        mx, same = self.mx, 0
        if self.cache is not None and can_trim_prompt_cache(self.cache):
            most = min(len(self.read), len(ids) - 1)          # the prompt's last token is always read: it gives the first draw
            same = next((i for i in range(most) if self.read[i] != ids[i]), most)
        if same:
            trim_prompt_cache(self.cache, len(self.read) - same)
        else:
            self.cache = make_prompt_cache(self.model)

        def draw(logprobs):
            if temperature <= 0:
                return mx.argmax(logprobs, axis=-1)
            return mx.random.categorical(warp(logprobs, temperature, self.top_k, top_p))
        mx.random.seed(seed)
        new = []
        for token, _ in generate_step(mx.array(ids[same:]), self.model, max_tokens=cap, sampler=draw, prompt_cache=self.cache):
            new.append(int(token))
            if new[-1] in self.stop_ids:
                break
        self.read = (ids + new)[:getattr(self.cache[0], "offset", 0)]
        return new

    def facts(self):
        from importlib.metadata import version
        return dict(device="metal" if self.mx.metal.is_available() else "cpu", mlx=version("mlx"), mlx_lm=version("mlx-lm"),
                    transformers=version("transformers"))

    def close(self):
        import gc
        self.settle()                                          # a reply that ended early leaves one step in flight
        self.model = None
        gc.collect()
        self.mx.clear_cache()


# ------------------------------------------------------------------------------------------------ the ops
class MLXPolicy(AG.HFPolicy):
    """``HFPolicy`` with MLX in place of ``model.generate``: the chat loop, seeds and reply fields stay the same."""

    def __init__(self, rt, max_model_len, **kw):
        # the one thing the shared reply decoder reads from a model is its stop tokens
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=sorted(rt.stop_ids)))
        super().__init__(model, rt.tok, **kw)
        self.rt, self.max_model_len = rt, max_model_len

    def reply(self, messages, max_new_tokens, *, return_ids=False):
        kw = {} if self.enable_thinking is None else {"enable_thinking": bool(self.enable_thinking)}
        ids = [int(i) for i in self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                            return_dict=False, **kw)]
        cap = int(max_new_tokens)
        too_long = R.window_problem(len(ids), cap, self.max_model_len)
        if too_long:
            raise ValueError(too_long)
        try:
            new = self.rt.sample(ids, cap, seed=(self.seed * 1000003 + self.calls) % 2 ** 63, temperature=self.temperature,
                                 top_p=self.top_p)
        except RuntimeError as e:
            if GPU_ERROR.search(str(e)):
                raise GpuFailed(str(e)) from None
            raise
        self.calls += 1
        return self._decode_reply(SimpleNamespace(tolist=lambda: ids), new, cap, return_ids)


def op_generate(unit, ctx):
    a, pol, out = unit["args"], ctx.policy(unit), []
    for i, p in enumerate(a["prompts"]):
        msgs = [dict(role="user", content=p)] if isinstance(p, str) else p
        for k in range(int(a.get("n", 1))):
            r = pol.reply(msgs, int(a["max_new_tokens"]), return_ids=a.get("return_ids", False))
            if a.get("return_ids"):
                r["ids_sha256"] = nm_exp_ops.nm_orders.sha256_ids(r["prompt_ids"] + r["sampled_ids"])
            out.append(dict(prompt=i, sample=k, **r))
    return dict(samples=out, cut_at_cap=sum(s["cut"] for s in out), n=len(out)), None


def op_agent_episode(unit, ctx):
    a = unit["args"]
    ep = AG.run_episode(ctx.policy(unit), AG.make_env(a["env"], a["task"]), a["task"], a["limits"])
    return dict(episode=ep, cut_at_cap=int(ep["cut_at_cap"])), None


OPS = dict(generate=op_generate, agent_episode=op_agent_episode)


# ------------------------------------------------------------------------------------------------ the engine
class GpuLock:
    """One local model at a time on this machine, across checkouts: a file lock the system drops when the process ends, so
    a crash or a restart leaves nothing to clean up."""

    def __init__(self, path=None):
        self.path, self.fh = os.path.expanduser(path or LOCK_PATH), None

    def take(self, who):
        """None, or why not: who holds it."""
        import fcntl
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            fh = open(self.path, "a+")
        except OSError as e:           # a sandbox, say: without the lock two models could fill the memory together
            return f"cannot write the lock file that keeps local runs one at a time: {e}"
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.seek(0)
            holder = fh.read().strip()
            fh.close()
            return f"another local run is using this machine's GPU ({holder or self.path}): one at a time"
        fh.truncate(0)
        fh.write(who)
        fh.flush()
        self.fh = fh
        return None

    def release(self):
        if self.fh is not None:
            self.fh.close()
            self.fh = None


class MLXEngine:
    """Runs a study's model ops for ``LocalCompute``. The model loads at the first unit. ``tiny``: the tiny test model in
    place of the study's (smoke and INTERPLAB_TEST=1); it is small enough to run beside a real one, so it takes no lock."""
    runtime = MLXRuntime

    def __init__(self, spec, tiny=False):
        from interplab.smoke.common import TINY
        pin = spec.models["run"]
        self.study, self.tiny, self.max_model_len = spec.id, tiny, int(spec.generation.max_model_len)
        self.pin = dict(repo=TINY["repo"], revision=TINY["rev"]) if tiny else dict(repo=pin.repo, revision=pin.revision)
        self.rt = self.ran_on = self.awake = self.template = None
        self.lock = GpuLock()

    def load(self):
        from interplab.exp import preflight
        problem = preflight.not_installed() or (None if self.tiny else self.lock.take(f"process {os.getpid()}, study {self.study}"))
        if problem:
            raise RuntimeError(problem)
        if sys.platform == "darwin" and not self.tiny:       # no sleep while this process runs (-s: on the charger only)
            try:
                self.awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())])
            except OSError:                                  # then the run pauses whenever the Mac sleeps; nothing is lost
                pass
        folder = local_snapshot(self.pin)
        if folder is None and self.tiny:
            raise RuntimeError("the tiny test model is not in the local cache: run `python -m interplab.doctor --fetch-tiny`")
        if folder is None:
            from huggingface_hub import snapshot_download
            folder = snapshot_download(self.pin["repo"], revision=self.pin["revision"], allow_patterns=list(FILES), token=False)
        config = read_json(folder, "config.json")
        top_k, stop_ids = sampling_of(config, read_json(folder, "generation_config.json"))
        self.rt, self.template = self.runtime(folder, top_k, stop_ids), chat_template(folder)
        here = preflight.machine()
        self.ran_on = dict(engine=ENGINE, **self.pin, precision=precision_of(config), quantization=config.get("quantization"),
                           files_sha256=files_sha256(folder), max_model_len=self.max_model_len, top_k=top_k, top_p=TOP_P,
                           chat_template_sha256=hashlib.sha256(self.template.encode()).hexdigest(),
                           stop_ids=stop_ids, chip=here["chip"], memory_gb=here["memory_gb"], os=here["os"], **self.rt.facts())

    def policy(self, unit):
        a = unit["args"]
        if thinking_problem(self.template, a.get("enable_thinking")):
            raise ValueError(thinking_problem(self.template, a.get("enable_thinking")))
        return MLXPolicy(self.rt, self.max_model_len, seed=int(unit.get("seed", 0)),
                         temperature=float(a.get("temperature", 0.7)), top_p=TOP_P, enable_thinking=a.get("enable_thinking"))

    def run(self, unit):
        """(result, arrays) of one unit, as ``nm_exp_ops.run_unit`` gives them, plus ``ran_on`` and ``peak_gib``."""
        bad = R.unit_arg_problems(unit, ENGINE)           # checked before for a wave; `interactive` sends what it is given
        if self.rt is None and not bad:
            self.load()

        def op(unit, ctx):
            if bad:
                raise ValueError("; ".join(bad))
            self.rt.reset()
            return OPS[unit["op"]](unit, ctx)
        for last in (False, True):
            try:
                res, arrays = nm_exp_ops.run_unit(unit, self, ops={unit["op"]: op})
                return dict(res, ran_on=self.ran_on, peak_gib=None if bad else self.rt.peak_gib()), arrays
            except GpuFailed as e:
                self.rt.settle()
                if last:
                    raise RuntimeError(f"this Mac's GPU failed twice on unit {unit['unit_id']}, so the run stops and saves no result "
                                       f"for it: {e}. Close other apps or lower generation.max_model_len, then give the same "
                                       "command again") from None

    def close(self):
        if self.rt is not None:
            self.rt.close()
            self.rt = None
        if self.awake is not None:
            self.awake.terminate()
            self.awake.wait()
            self.awake = None
        self.lock.release()


def engine_for(spec, tiny=None):
    """The engine of a study whose model names one, else None (torch). ``tiny`` None: as INTERPLAB_TEST=1 says."""
    if not spec.engine:
        return None
    from interplab.common.design import is_test
    return MLXEngine(spec, tiny=is_test() if tiny is None else tiny)
