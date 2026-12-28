"""The draw engine: many chat replies from a pinned vLLM server on the GPU host, one seed a row, every reply kept with its
exact token ids so that a later pass can replay it.

``run_units(units, ctx, emit)`` is a batch op of ``nm_exp_ops``. One unit's ``args``:

    rows              [{id, messages (or prompt_ids), seed, followups (optional), adapter (optional)}]
    max_new_tokens    the cap of one reply
    temperature       required: a comparison must use the same one
    top_p, top_k      default 0.95 and 20
    thinking          default true: the chat template's ``enable_thinking``
    gen               the server's settings, equal in every unit of a job (below)
    stage             "install" or "start", with no rows: written when that step is done

``messages`` may hold scripted turns. Each entry of ``followups`` (a user text or a message) is one more sampled turn after
the model's last reply, whose answer text goes into the history. A turn that is cut or has no answer ends its row.
A row may carry ``prompt_ids`` (token ids) instead of ``messages``: they are sent as they are, with no chat template, so a draw
can start inside a thought. Such a row takes no followups, and its ``thinking`` holds only what the model added.

``gen``: ``backend`` "vllm"; ``vllm_pip`` (pinned packages); ``vllm`` (gpu_memory_utilization, max_model_len, max_num_seqs,
enforce_eager, and optionally kv_cache_dtype, enable_prefix_caching, inproc_engine, dtype, idle_s); ``install_timeout_s``;
``vllm_start_timeout_s``; and optionally ``max_in_flight``, ``stall_s``, ``admit_until_min``, ``ready_within_min``, ``min_tok_s``
(two gates, below), ``stop_tokens``, ``lora``,
``server_hook`` (both: see ``nm_draw_server``) and ``server_hook_args`` (the hook finds them in its ``cfg``). Any other name is
refused, so a check or an edit that this engine does not have is never dropped in silence. Backend "hf" (the small test model)
works under INTERPLAB_TEST=1 only.

What it guarantees:

- **One server start a job.** Later orders use the same server. After a failed start, a dead server or ``close`` no draw unit
  starts another: each try would pay the install and the start again.
- **The card is free when it should be.** A loaded model is dropped before the server starts, and ``close(ctx)`` stops the
  server before another op needs the card. Put the draws before the replays.
- **Results land early.** A unit is written as soon as its last row ends. Stage units give install and start a result of
  their own, so a pool's stall limit sees progress.
- **Limits hold.** At the job's deadline, and ``admit_until_min`` minutes after the engine was ready when that is set, every
  open unit is written with what it has, ``deadline_cut`` true and its open rows in ``rows_cut``. A STOP file (a pool cancel)
  writes nothing more. No reply for ``stall_s`` seconds is an error. A reply without a stop token at its end is ``cut``.
- **Two gates, off unless named.** ``ready_within_min``: install plus start must end this many minutes after they began, else
  the start fails; it only shortens the two timeouts. ``min_tok_s``: when a steady read of the speed is below it, drawing ends:
  open units are written as at the deadline with ``gate_stopped``, and so are the units of later orders. The steady read counts
  reply tokens a second while rows are waiting, from the ``SPEED_WARM``-th reply of an order on, over ``SPEED_WINDOW_S``.

``ctx`` needs ``out_dir``, ``code_dir``, ``pin`` and ``_tok``; it may have ``time_left()``, ``status()``, ``write()``,
``_model``, ``_hooks``, ``cache`` and ``free_model()``, a hook that replaces ``free_gpu``. Host file: no work at import, no credentials.
"""
import gc
import json
import os
import re
import signal
import subprocess
import sys
import time

if __package__:
    from . import nm_exp_agent as AG      # relative, so the host file check sees no package import
    from . import nm_orders as O
else:
    import nm_exp_agent as AG
    import nm_orders as O

SERVER_FILE = "nm_draw_server.py"
HOME = "draw_vllm"                                # the server's folder in the job's output folder
STOP_TOKENS = ("<|im_end|>", "<|endoftext|>")     # the engine keeps the end token in the ids it returns
SAMPLING = dict(top_p=0.95, top_k=20)             # temperature has no default: the unit must name it
MAX_IN_FLIGHT = 64
STALL_S = 900.0
MIN_LEFT_S = 120.0                                # with less than this to the deadline, open units are written as cut
SPEED_WARM, SPEED_WINDOW_S = 64, 60.0             # replies skipped while an order ramps up; the least time a steady read covers
TURN_SEED_STEP = 1_000_003                        # a row's n-th turn uses its seed plus n times this
LOG_LINES, LOG_CHARS = 200, 20000                 # of the server's own output, kept when a start fails
GEN_KEYS = frozenset(("backend", "vllm_pip", "vllm", "install_timeout_s", "vllm_start_timeout_s", "max_in_flight", "stall_s",
                      "admit_until_min", "ready_within_min", "min_tok_s", "stop_tokens", "lora", "server_hook", "server_hook_args"))
LORA_KEYS = frozenset(("max_lora_rank", "max_loras", "max_cpu_loras", "adapters"))
PROGRESS_BARS = ("it/s]", "s/it]", "Completed |")  # hundreds of such lines would push the error out of a log's tail


# ------------------------------------------------------------------------------------------------ the card and the logs
def card_memory():
    """{used_gb, total_gb} of the whole card from ``nvidia-smi`` (every process), or None on a host without one."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        used, total = (float(x) for x in r.stdout.strip().splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return dict(used_gb=round(used / 1024, 2), total_gb=round(total / 1024, 2))


def wait_free(limit_s=180, used_gb=3.0, sleep=time.sleep, clock=time.time, memory=card_memory):
    """Wait until the card holds under ``used_gb`` GB, at most ``limit_s`` seconds: a stopped server can keep it for a
    moment. Returns (seconds waited, last used GB or None)."""
    t0, used = clock(), None
    while clock() - t0 < limit_s:
        used = (memory() or {}).get("used_gb")
        if used is None or used < used_gb:
            break
        sleep(3)
    return round(clock() - t0, 1), used


def free_gpu(ctx):
    """Drop the job's loaded model and its hooks so that vLLM, another process, gets the card; they load again on next use.
    Moving the weights to the meta device frees them even if a stray reference keeps the model object alive."""
    import torch
    hooks, model, cache = getattr(ctx, "_hooks", None), getattr(ctx, "_model", None), getattr(ctx, "cache", None)
    for h in list(getattr(hooks, "_handles", None) or []):
        h.remove()
    ctx._hooks = ctx._model = None
    if model is not None and cache is not None and getattr(cache, "model", None) is model:
        cache.release("free_gpu")                 # a shared host's cache must not hand the emptied model on
    if model is not None:
        try:
            model.to("meta")
        except Exception:   # noqa: BLE001  the collection below still frees what it can
            pass
    del hooks, model, cache
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def log_tail(path, lines=LOG_LINES, chars=LOG_CHARS):
    """The end of a log without blank lines and progress bars ('' when there is no such file)."""
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        fh.seek(max(0, fh.tell() - chars * 8))
        text = fh.read().decode("utf-8", "replace")
    kept = [x for x in text.splitlines() if x.strip() and not any(p in x for p in PROGRESS_BARS)]
    return "\n".join(kept[-lines:])[-chars:]


def start_error(log):
    """The error text of a failed install or start: the steps in short, then the end of the server's own output."""
    text = "the generation backend did not start: " + json.dumps([{k: v for k, v in e.items() if k != "log_tail"} for e in log])[-1500:]
    for e in log:
        if e.get("log_tail"):
            text += f"\n--- {e['step']}: last lines of its log ---\n{e['log_tail']}"
    return text


# ------------------------------------------------------------------------------------------------ backends
PART_RE = re.compile(r"(Loading weights took|Model loading took|Graph capturing finished in|init engine \([^)]*\) took|torch\.compile takes)[^\n]{0,80}")


def start_parts(path):
    """What vLLM's own log says each part of a start took (weights, graphs, the whole engine), so a slow start can be read after the host is gone."""
    try:
        with open(path, errors="replace") as fh:
            return [m.group(0).strip() for m in PART_RE.finditer(fh.read(4_000_000))][:12]
    except OSError:
        return []


class Server:
    """``nm_draw_server.py`` in its own virtual environment; requests and replies are files. ``steps`` gets one entry a step."""

    def __init__(self, ctx, gen, steps, tag):
        self.ctx, self.gen, self.steps, self.tag = ctx, dict(gen), steps, tag
        self.home = os.path.join(ctx.out_dir, HOME)
        self.dir = os.path.join(self.home, tag)   # a folder a start: an old stop file never reaches a new server
        os.makedirs(self.dir, exist_ok=True)
        self.python = os.path.join(self.home, "venv", "bin", "python")
        self.proc, self.seq, self.waiting = None, 0, {}

    def _step(self, name, t0, ok, **more):
        self.steps.append(dict(step=name, ok=ok, seconds=round(time.time() - t0, 1), **more))
        return ok

    def install(self):
        """Make the environment and install the pinned packages, once a job. True when it is there."""
        done = os.path.join(self.home, "installed.json")
        if os.path.exists(done):
            return True
        t0, log = time.time(), os.path.join(self.home, "install.log")
        venv = os.path.join(self.home, "venv")
        with open(log, "a") as fh:
            kw = dict(check=True, stdout=fh, stderr=subprocess.STDOUT)
            try:
                subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", venv], timeout=300, **kw)
                subprocess.run([self.python, "-m", "pip", "install", "-q", *self.gen["vllm_pip"]],
                               timeout=float(self.gen["install_timeout_s"]), **kw)
            except (subprocess.SubprocessError, OSError) as e:
                return self._step("vllm_install", t0, False, error=repr(e)[:400], log_tail=log_tail(log))
        O.atomic_json(done, dict(seconds=round(time.time() - t0, 1), pip=self.gen["vllm_pip"]))
        return self._step("vllm_install", t0, True)

    def start(self, pin):
        """Start the process and wait for ``ready.json``. True when it serves; a failed one is stopped."""
        t0 = time.time()
        cfg = dict(repo=pin["repo"], revision=pin["revision"], tokenizer_repo=pin.get("tokenizer_repo") or pin["repo"],
                   tokenizer_revision=pin["tokenizer_revision"], **self.gen["vllm"])
        cfg.update({k: self.gen[k] for k in ("lora", "server_hook", "server_hook_args") if self.gen.get(k)})
        O.atomic_json(os.path.join(self.dir, "config.json"), cfg)
        log = os.path.join(self.dir, "server.log")
        env = dict(os.environ, USE_TF="0", USE_FLAX="0", USE_TORCH="1", TRANSFORMERS_NO_TF="1")
        try:
            with open(log, "a") as fh:
                self.proc = subprocess.Popen([self.python, os.path.join(self.ctx.code_dir, SERVER_FILE), self.dir], stdout=fh,
                                             stderr=subprocess.STDOUT, cwd=self.dir, start_new_session=True, env=env)
        except OSError as e:
            return self._step("vllm_start", t0, False, error=repr(e)[:400])
        while time.time() - t0 < float(self.gen["vllm_start_timeout_s"]):
            if os.path.exists(os.path.join(self.dir, "ready.json")):
                return self._step("vllm_start", t0, True, parts=start_parts(log))
            if self.proc.poll() is not None:
                break
            time.sleep(2)
        self._step("vllm_start", t0, False, rc=self.proc.poll(), card=card_memory(), log_tail=log_tail(log))
        self._keep_failure()
        self.stop()
        return False

    def _keep_failure(self):
        """The failed start as a result file, so it can be read after the host is gone. It never fails the order."""
        try:
            self.ctx.write("vllm-start-failure-" + re.sub(r"[^A-Za-z0-9-]", "-", self.tag) + ".json", dict(steps=self.steps))
        except Exception:   # noqa: BLE001  a diagnostic only
            pass

    def submit(self, key, ids, seed, max_tokens, sampling):
        rid = f"r{self.seq}"
        folder = os.path.join(self.dir, "q")
        os.makedirs(folder, exist_ok=True)
        tmp = os.path.join(folder, f".{self.seq}.json")      # the server skips names that start with a dot
        with open(tmp, "w") as fh:
            json.dump(dict(id=rid, ids=list(ids), seed=int(seed), sampling=dict(sampling, max_tokens=int(max_tokens))), fh)
        os.replace(tmp, os.path.join(folder, f"{self.seq}.json"))
        self.waiting[rid] = key
        self.seq += 1

    def dead(self):
        """The exit code of a server that ended on its own, else None."""
        return None if self.proc is None else self.proc.poll()

    def poll(self, timeout=0.5):
        """[(key, reply ids, hit the cap)] of the replies that came in; waits ``timeout`` seconds when there are none."""
        if self.dead() is not None:
            raise RuntimeError(f"the vLLM server exited with code {self.dead()}")
        out = []
        for rid in list(self.waiting):
            path = os.path.join(self.dir, "a", f"{rid}.json")
            if os.path.exists(path):
                with open(path) as fh:
                    doc = json.load(fh)
                out.append((self.waiting.pop(rid), doc["ids"], doc["finish_reason"] == "length"))
        if not out:
            time.sleep(float(timeout))
        return out

    def stop(self):
        O.atomic_json(os.path.join(self.dir, "stop.json"), {})
        if self.proc is None:
            return
        try:
            self.proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            pass
        try:                                      # always: the engine's child can outlive its parent and keep the card
            os.killpg(self.proc.pid, signal.SIGKILL)
        except OSError:
            if self.proc.poll() is None:
                self.proc.kill()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            pass


class HFBackend:
    """Tests only: the small model through transformers' ``generate``, one request a poll."""

    def __init__(self, model, tok):
        self.model, self.tok, self.pending = model, tok, []

    def submit(self, key, ids, seed, max_tokens, sampling):
        self.pending.append((key, ids, seed, max_tokens, sampling))

    def dead(self):
        return None

    def poll(self, timeout=0.0):
        if not self.pending:
            return []
        import torch
        key, ids, seed, cap, sp = self.pending.pop(0)
        torch.manual_seed(int(seed))
        x = torch.tensor([ids])
        with torch.no_grad():
            y = self.model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=int(cap), do_sample=True,
                                    temperature=sp["temperature"], top_p=sp["top_p"], top_k=sp["top_k"],
                                    pad_token_id=self.tok.eos_token_id)
        new = [int(t) for t in y[0, len(ids):]]
        return [(key, new, len(new) >= int(cap) and new[-1] != self.tok.eos_token_id)]

    def stop(self):
        pass


# ------------------------------------------------------------------------------------------------ prompts and replies
def tokenizer(ctx):
    """The pinned tokenizer, without loading the model."""
    if ctx._tok is None:
        from transformers import AutoTokenizer
        ctx._tok = AutoTokenizer.from_pretrained(ctx.pin["tokenizer_repo"], revision=ctx.pin["tokenizer_revision"])
    return ctx._tok


def render(tok, messages, thinking=True):
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=thinking, tokenize=True)
    ids = ids["input_ids"] if hasattr(ids, "keys") else ids
    return [int(i) for i in ids]


def sample_doc(row, ids, hit_cap, seed, tok, stop_tokens):
    """One reply, in the form ``generate`` gives its own: text, thinking, exact ids and where each part starts and ends."""
    ids = [int(t) for t in ids]
    eos = tok.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    at = AG._reply_offsets(tok, row["ids"], ids, eos)

    def part(name):
        lo, hi = at[f"{name}_start"], at[f"{name}_end"]
        return "" if lo is None else tok.decode(ids[lo:hi], skip_special_tokens=False).strip()

    ended = bool(ids) and tok.decode([ids[-1]], skip_special_tokens=False) in stop_tokens    # an aborted reply has no end token
    full = len(ids) >= row["cap"] and not eos & set(ids[-1:])
    return dict(text=part("answer"), thinking=part("think"), tokens=len(ids), cut=bool(hit_cap or full or not ended),
                prompt_ids=list(row["ids"]), sampled_ids=ids, max_new_tokens=row["cap"], **at, prompt=row["index"], sample=0,
                id=row["id"], turn=len(row["samples"]), seed=seed, ids_sha256=O.sha256_ids(row["ids"] + ids))


# ------------------------------------------------------------------------------------------------ the op
def raw_ids(tok, row):
    """A row's own ``prompt_ids``, checked and otherwise untouched."""
    ids = row["prompt_ids"]
    if row.get("messages") is not None or row.get("followups"):
        raise ValueError(f"row {row.get('id')!r} names prompt_ids, so it takes no messages and no followups")
    if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < len(tok) for i in ids):
        raise ValueError(f"row {row.get('id')!r}: prompt_ids must be a non-empty list of token ids in the tokenizer's range")
    return list(ids)


def plan(units, tok):
    """(the shared ``gen``, one state a row), with everything checked before any server starts."""
    gen = dict(units[0]["args"]["gen"])
    unknown = sorted(set(gen) - GEN_KEYS) + [f"lora.{k}" for k in sorted(set(gen.get("lora") or {}) - LORA_KEYS)]
    if unknown:
        raise ValueError(f"draw: gen has settings this engine does not know: {unknown}")
    for key in ("admit_until_min", "ready_within_min", "min_tok_s"):
        value = gen.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0):
            raise ValueError(f"draw: gen.{key} must be a positive number")
    adapters = set((gen.get("lora") or {}).get("adapters") or {})
    limit = int((gen.get("vllm") or {}).get("max_model_len", 16384))
    rows, seen = [], set()
    for u in units:
        a = u["args"]
        if a["gen"] != units[0]["args"]["gen"]:
            raise ValueError("draw units of one order share one server: their gen blocks differ")
        if a.get("stage") is not None:
            if a["stage"] not in ("install", "start") or a["rows"]:
                raise ValueError("draw: a stage unit names 'install' or 'start' and has no rows")
            continue
        if "temperature" not in a:
            raise ValueError("draw: name the temperature (a comparison must use the same one)")
        cap, thinking = int(a["max_new_tokens"]), bool(a.get("thinking", True))
        if not 1 <= cap < limit or not a["rows"]:
            raise ValueError("draw needs rows and a max_new_tokens under the server's max_model_len")
        sampling = dict({k: a.get(k, v) for k, v in SAMPLING.items()}, temperature=float(a["temperature"]))
        for i, r in enumerate(a["rows"]):
            if (u["unit_id"], r["id"]) in seen or type(r.get("seed")) is not int:
                raise ValueError(f"row {r.get('id')!r} of {u['unit_id']}: ids must differ and every row needs a whole-number seed")
            seen.add((u["unit_id"], r["id"]))
            if r.get("adapter") and r["adapter"] not in adapters:
                raise ValueError(f"row {r['id']!r}: gen.lora has no adapter {r['adapter']!r}")
            ids = render(tok, r["messages"], thinking) if r.get("prompt_ids") is None else raw_ids(tok, r)
            if len(ids) + cap > limit:
                raise ValueError(f"row {r['id']!r}: prompt and cap do not fit max_model_len {limit}")
            rows.append(dict(key=f"{u['unit_id']}-{i}", unit=u, index=i, id=r["id"], seed=r["seed"], ids=ids, cap=cap, limit=limit,
                             messages=list(r.get("messages") or []), followups=list(r.get("followups") or []), thinking=thinking,
                             sampling=dict(sampling, **(dict(adapter=r["adapter"]) if r.get("adapter") else {})),
                             samples=[], done=False))
    return gen, rows


def close(ctx, why="the server was stopped because another op needed the card"):
    """Stop the job's server, if one is up, and wait for the card. After it no draw unit can start a server again."""
    st = getattr(ctx, "draw_engine", None)
    if not st or st["srv"] is None:
        return
    srv, st["srv"] = st["srv"], None
    st["failed"] = st["failed"] or why
    srv.stop()
    if st["real"]:
        wait_free()


def _fail(st, why):
    st["failed"] = why
    raise RuntimeError(why)


def _open_server(ctx, gen, tok, tag, stage_done):
    """The job's one server, started at the first call. ``stage_done(name, info)`` is called after the install and the start."""
    st = getattr(ctx, "draw_engine", None)
    if st is not None:
        if st["failed"]:
            raise RuntimeError("draw: no second server start in this job. " + st["failed"])
        if st["gen"] != gen:
            raise ValueError("draw: this job's server was started with another gen block")
        if st["srv"].dead() is not None:
            _fail(st, f"draw: the server died (exit {st['srv'].dead()}); no second start")
        st["srv"].waiting = {}                    # replies to rows that an earlier order gave up on are ignored
        for name in ("install", "start"):
            stage_done(name, st["info"])
        return st
    backend = gen.get("backend", "vllm")
    if backend not in ("vllm", "hf"):
        raise ValueError("draw: gen.backend must be 'vllm'")
    if backend == "hf" and "1" not in (os.environ.get("INTERPLAB_TEST"), os.environ.get("FACTORY_TEST")):
        raise ValueError("draw: backend 'hf' is for tests only")
    st = ctx.draw_engine = dict(srv=None, gen=dict(gen), real=backend == "vllm", failed=None, info={}, ready_at=None,
                                gate=None, speed=dict(tokens=0, busy_s=0.0, tok_s=None))
    if not st["real"]:
        st.update(srv=HFBackend(ctx.model, tok), ready_at=time.time())
        for name in ("install", "start"):
            stage_done(name, st["info"])
        return st
    if getattr(ctx, "_model", None) is not None:
        (getattr(ctx, "free_model", None) or (lambda: free_gpu(ctx)))()
    wait_free()
    steps, t0 = [], time.time()
    srv = Server(ctx, gen, steps, tag)
    within = gen.get("ready_within_min")
    ready_by = None if within is None else t0 + 60.0 * within
    late = "" if within is None else f"draw: the engine was not ready within {within:g} min. "
    for name, step, limit in (("install", srv.install, "install_timeout_s"),
                              ("start", lambda: srv.start(ctx.pin), "vllm_start_timeout_s")):
        if ready_by is not None:                  # a step's own timeout may not pass what is left of the gate
            srv.gen[limit] = min(float(srv.gen[limit]), max(1.0, ready_by - time.time()))
        try:
            ok = step()
        except Exception as e:   # noqa: BLE001  any failure of a step ends the job's one try
            srv.stop()
            _fail(st, f"draw: server {name} failed: {type(e).__name__}: {e}"[:3000])
        if not ok:
            _fail(st, (late if ready_by is not None and time.time() >= ready_by else "") + start_error(steps))
        st["info"] = dict(server_seconds=round(time.time() - t0, 1), vllm_log=list(steps))
        stage_done(name, st["info"])
    if ready_by is not None and time.time() > ready_by:
        srv.stop()
        wait_free()
        _fail(st, late.strip())
    st.update(srv=srv, ready_at=time.time())
    return st


def run_units(units, ctx, emit):
    """Draw every row of ``units`` and ``emit(unit, result)`` each unit as it ends. See the module doc."""
    tok = tokenizer(ctx)
    gen, rows = plan(units, tok)
    stages = {u["args"]["stage"]: u for u in units if u["args"].get("stage")}
    draws = [u for u in units if not u["args"].get("stage")]
    of_unit = {u["unit_id"]: [r for r in rows if r["unit"] is u] for u in draws}
    stop_tokens = tuple(gen.get("stop_tokens") or STOP_TOKENS)
    written = set()

    def write(u, result):
        written.add(u["unit_id"])
        emit(u, result)

    def stage_done(name, info):
        u = stages.get(name)
        if u is not None and u["unit_id"] not in written:
            write(u, dict(stage=name, **info))

    def finish(u, deadline_cut=False):
        mine = of_unit[u["unit_id"]]
        samples = [dict(s, **({} if r["done"] else {"row_incomplete": True})) for r in mine for s in r["samples"]]
        write(u, dict(samples=samples, cut_at_cap=sum(s["cut"] for s in samples), n=len(samples), n_rows=len(mine),
                      engine=gen.get("backend", "vllm"), deadline_cut=deadline_cut, rows_cut=[r["id"] for r in mine if not r["done"]],
                      **(dict(gate_stopped=st["gate"]) if st["gate"] else {}),
                      **(dict(tok_s_steady=st["speed"]["tok_s"]) if st["speed"]["tok_s"] is not None else {})))

    def cut_all():
        for u in draws:
            if u["unit_id"] not in written:
                finish(u, deadline_cut=True)                              # recorded as cut, so the pool does not send it again

    tag = "draw-" + re.sub(r"[^A-Za-z0-9-]", "-", units[0]["unit_id"])[:40] + f"-{time.time_ns()}"
    st = _open_server(ctx, gen, tok, tag, stage_done)
    srv, waiting, live = st["srv"], list(rows), {}
    most_open, stall_s = int(gen.get("max_in_flight", MAX_IN_FLIGHT)), float(gen.get("stall_s", STALL_S))
    until = gen.get("admit_until_min")
    until = None if until is None else st["ready_at"] + 60.0 * until      # from the job's one start, so every order shares it

    def submit(row):
        seed = row["seed"] + TURN_SEED_STEP * len(row["samples"])
        live[row["key"]] = (row, seed)
        srv.submit(row["key"], row["ids"], seed, row["cap"], row["sampling"])

    def time_up():
        return (hasattr(ctx, "time_left") and ctx.time_left() < MIN_LEFT_S) or (until is not None and time.time() >= until)

    def next_turn(row, sample):
        """Queue the row's next turn. False when the row has ended."""
        if len(row["samples"]) > len(row["followups"]) or sample["cut"] or not sample["text"]:
            return False
        ask = row["followups"][len(row["samples"]) - 1]
        row["messages"] += [dict(role="assistant", content=sample["text"]),
                            dict(role="user", content=ask) if isinstance(ask, str) else dict(ask)]
        ids = render(tok, row["messages"], row["thinking"])
        if len(ids) + row["cap"] > row["limit"]:
            sample["no_next_turn"] = "the next prompt does not fit max_model_len"
            return False
        row["ids"] = ids
        submit(row)
        return True

    speed, floor, replies, mark = st["speed"], gen.get("min_tok_s"), 0, None       # mark: when the steady clock last ran

    def read_speed(got, now):
        """Count these replies toward the steady speed. True when the speed is now known and below ``min_tok_s``."""
        nonlocal replies, mark
        since, mark = mark, None
        replies += len(got)
        if waiting and replies >= SPEED_WARM:                             # a full queue: replies that end now show the engine's pace
            mark = now
            if since is not None:
                speed["busy_s"] += now - since
                speed["tokens"] += sum(len(ids) for _, ids, _ in got)
        if speed["tok_s"] is None and speed["busy_s"] >= SPEED_WINDOW_S:  # read once a job
            speed["tok_s"] = round(speed["tokens"] / speed["busy_s"], 1)
            if floor is not None and speed["tok_s"] < floor:
                st["gate"] = dict(why="draws too slow", tok_s=speed["tok_s"], floor=floor)
        return st["gate"] is not None

    if st["gate"]:
        cut_all()                                                         # an earlier order failed the speed gate
        return
    try:
        last = time.time()
        while waiting or live:
            if os.path.exists(os.path.join(ctx.out_dir, O.CUT_NAME)):
                return                                                    # a pool cancel: nothing more is written
            if time_up():
                cut_all()
                return
            while waiting and len(live) < most_open:
                submit(waiting.pop(0))
            got = srv.poll(0.5)
            if not got:
                if time.time() - last > stall_s:
                    raise RuntimeError(f"draw: no reply for {stall_s:.0f} s with {len(live)} rows open")
                continue
            last = time.time()
            too_slow = read_speed(got, last)
            for key, ids, hit_cap in got:
                row, seed = live.pop(key)
                sample = sample_doc(row, ids, hit_cap, seed, tok, stop_tokens)
                row["samples"].append(sample)
                if next_turn(row, sample):
                    continue
                row["done"] = True
                if all(r["done"] for r in of_unit[row["unit"]["unit_id"]]):
                    finish(row["unit"])
            if too_slow:
                cut_all()
                return
            if hasattr(ctx, "status"):
                ctx.status(stage="draw", rows_done=sum(r["done"] for r in rows), rows=len(rows), open=len(live))
    except Exception as e:
        close(ctx, f"the server failed while drawing: {type(e).__name__}: {e}"[:3000])
        raise
