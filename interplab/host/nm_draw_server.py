"""The vLLM process of the draw engine (``nm_draw``): one model, loaded once, answering one request file at a time.

    python nm_draw_server.py DIR

It runs with the python of its own virtual environment, so vLLM's package pins never touch the job's torch or
transformers. ``DIR/config.json`` holds the pinned model (repo, revision) and the engine settings. When the engine is up
it writes ``DIR/ready.json``. Then:

- each request is a file ``DIR/q/<number>.json``: {id, ids, seed, sampling}. It joins the running batch at once;
- each reply is a file ``DIR/a/<id>.json``: {id, ids, finish_reason}, written the moment that request finishes;
- ``DIR/heartbeat.json`` is renewed twice a minute; SIGUSR1 writes a stack dump to ``DIR/stacks.txt``;
- it ends on ``DIR/stop.json``, or after ``idle_s`` seconds with nothing to do.

``lora`` in the config ({max_lora_rank, max_loras, max_cpu_loras (optional), adapters: {name: folder}}) serves LoRA
adapters: a request whose ``sampling`` names an ``adapter`` uses it, any other request uses the base model.

``server_hook`` in the config names a module beside this file. It may define ``before_engine(cfg)`` and
``after_engine(engine, lora, directory, cfg)``, which returns None or a dict of facts for ``ready.json``. A ``control`` key
in that dict is taken out and called as ``control(engine, live)`` before new requests are admitted. A hook that raises
stops the server before ``ready.json``, so a failed check is a failed start.

Host file: vLLM is imported only when the engine is built; no credentials (the weights are public and pinned).
"""
import faulthandler
import importlib
import json
import os
import signal
import sys
import threading
import time

NO_OTHER_FRAMEWORKS = dict(USE_TF="0", USE_FLAX="0", USE_TORCH="1", TRANSFORMERS_NO_TF="1")    # some images ship a TensorFlow that breaks the import


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def heartbeat(directory, state, every_s=30):
    while True:
        write_json(os.path.join(directory, "heartbeat.json"), dict(state, t=time.time()))
        time.sleep(every_s)


def lora_setup(cfg):
    """({engine settings}, {adapter name: LoRARequest}); two empty dicts without a ``lora`` block. Ids follow the sorted
    names, so a name keeps its id on every start."""
    block = cfg.get("lora") or {}
    if not block:
        return {}, {}
    from vllm.lora.request import LoRARequest
    extra = dict(enable_lora=True, max_lora_rank=int(block["max_lora_rank"]), max_loras=int(block.get("max_loras", 2)))
    if block.get("max_cpu_loras") is not None:
        extra["max_cpu_loras"] = int(block["max_cpu_loras"])
    return extra, {name: LoRARequest(name, i + 1, path) for i, (name, path) in enumerate(sorted(block["adapters"].items()))}


def engine_args(cfg):
    """The keyword arguments of vLLM's ``EngineArgs``. Requests carry token ids, so the tokenizer never touches a prompt."""
    return dict(model=cfg["repo"], revision=cfg["revision"], tokenizer=cfg.get("tokenizer_repo") or cfg["repo"],
                tokenizer_revision=cfg["tokenizer_revision"], dtype=cfg.get("dtype", "bfloat16"), seed=0,
                gpu_memory_utilization=cfg["gpu_memory_utilization"], max_model_len=cfg["max_model_len"],
                max_num_seqs=cfg["max_num_seqs"], enforce_eager=cfg["enforce_eager"],
                kv_cache_dtype=cfg.get("kv_cache_dtype", "auto"),
                enable_prefix_caching=bool(cfg.get("enable_prefix_caching", True)))


def build_engine(cfg):
    if cfg.get("inproc_engine"):        # the engine core in this process; off by default
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import EngineArgs, LLMEngine
    extra, lora = lora_setup(cfg)
    return LLMEngine.from_engine_args(EngineArgs(**engine_args(cfg), **extra)), lora


def sampling_params(sampling, seed):
    from vllm import SamplingParams
    return SamplingParams(n=1, temperature=sampling["temperature"], top_p=sampling["top_p"], top_k=sampling["top_k"],
                          max_tokens=sampling["max_tokens"], seed=int(seed))


def stream_loop(engine, directory, make_params, state, idle_s=3600.0, sleep=time.sleep, clock=time.time, max_loops=None,
                control=None, lora=None):
    """Admit request files, step the engine, write each reply as it finishes. ``engine`` needs ``add_request``, ``step``
    and ``has_unfinished_requests`` (vLLM's ``LLMEngine``; tests pass a stand-in). ``control(engine, live)``, when given,
    runs before new requests are admitted; ``live`` is the set of open request ids. Returns the number of replies."""
    questions, answers = os.path.join(directory, "q"), os.path.join(directory, "a")
    os.makedirs(questions, exist_ok=True)
    os.makedirs(answers, exist_ok=True)
    seen, live = set(), set()
    n_in = n_out = tokens = loops = 0
    t0 = last = clock()
    while max_loops is None or loops < max_loops:
        loops += 1
        if os.path.exists(os.path.join(directory, "stop.json")):
            break
        if control is not None:
            control(engine, live)
        new = sorted((f for f in os.listdir(questions) if f.endswith(".json") and not f.startswith(".") and f not in seen),
                     key=lambda f: int(f.split(".")[0]))
        for name in new:
            seen.add(name)
            with open(os.path.join(questions, name)) as fh:
                body = json.load(fh)
            adapter = body["sampling"].get("adapter")
            kw = dict(lora_request=(lora or {})[adapter]) if adapter else {}      # an unknown name raises
            engine.add_request(str(body["id"]), dict(prompt_token_ids=list(body["ids"])),
                               make_params(body["sampling"], body["seed"]), **kw)
            live.add(str(body["id"]))
            n_in += 1
        if engine.has_unfinished_requests():
            for out in engine.step():
                if not out.finished:
                    continue
                live.discard(str(out.request_id))
                first = out.outputs[0]
                ids = [int(t) for t in first.token_ids]
                write_json(os.path.join(answers, f"{out.request_id}.json"),
                           dict(id=out.request_id, ids=ids, finish_reason=first.finish_reason))
                n_out += 1
                tokens += len(ids)
            last = clock()
        else:
            if clock() - last > float(idle_s):
                break
            sleep(0.02)
        state.update(phase="streaming", submitted=n_in, finished=n_out, running=len(live), new_tokens=tokens,
                     tok_per_s_finished=round(tokens / max(clock() - t0, 1e-6), 1))
    return n_out


def serve(directory, build=build_engine, make_params=sampling_params):
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    for key, value in NO_OTHER_FRAMEWORKS.items():
        os.environ.setdefault(key, value)
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, file=open(os.path.join(directory, "stacks.txt"), "a"), all_threads=True)
    state = dict(phase="loading")
    threading.Thread(target=heartbeat, args=(directory, state), daemon=True).start()
    with open(os.path.join(directory, "config.json")) as fh:
        cfg = json.load(fh)
    hook = importlib.import_module(cfg["server_hook"]) if cfg.get("server_hook") else None
    if hasattr(hook, "before_engine"):
        hook.before_engine(cfg)
    t0 = time.time()
    engine, lora = build(cfg)
    ready, control = dict(load_s=round(time.time() - t0, 1)), None
    if hasattr(hook, "after_engine"):
        state.update(phase="server_hook")
        facts = dict(hook.after_engine(engine, lora, directory, cfg) or {})
        control = facts.pop("control", None)
        ready.update(facts)
    write_json(os.path.join(directory, "ready.json"), ready)
    stream_loop(engine, directory, make_params, state, idle_s=float(cfg.get("idle_s", 3600)), control=control, lora=lora)
    return 0


def main(argv):
    if len(argv) != 2:
        raise SystemExit("usage: python nm_draw_server.py DIR")
    return serve(argv[1])


if __name__ == "__main__":
    sys.exit(main(sys.argv))
