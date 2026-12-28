"""The frame of one job on a rented GPU that learns from points: progress lines, row files, seeds, the vLLM engine with top-k beside a learner that trains, a writer that
asks it with live adapters, a trial of both, and ``work``: one job from its settings file to its last word, which always says it is done so that the rental ends.

Runs on a GPU host (flat in the job folder) and on the CPU."""
import hashlib
import json
import os
import sys
import time
import traceback

try:
    from interplab.host import lora_tools as T
    from interplab.host.lora_learner import Stop
except ImportError:          # on the rented machine the files lie side by side
    import lora_tools as T
    from lora_learner import Stop


PAUSE_S = 150          # `pause_s`: seconds between the last file and the word that ends the rental; whoever fetches the files looks once a minute


# ------------------------------------------------------------------------------------------------- small things
def say(phase, **extra):
    T.status(phase, **extra)
    print(time.strftime("%H:%M:%S"), phase, json.dumps(extra)[:600], flush=True)


def seed_of(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) & 0x7FFFFFFF


def save_rows(name, rows):
    path = os.path.join(T.OUT, name)
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(path + ".tmp", path)


def sha_of(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def share(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


def minutes_left(C, started):
    """Until the job's own limit (``wall_minutes``) or, if that comes first, ``spare_minutes`` (6) before the rental ends (the launcher gives its deadline)."""
    left = C["wall_minutes"] - (time.time() - started) / 60
    ends = [float(v) for k, v in os.environ.items() if k.endswith("DEADLINE_UNIX")]
    return min([left] + [(e - time.time()) / 60 - C.get("spare_minutes", 6) for e in ends])


# ------------------------------------------------------------------------------------------------- writing
class Engine(T.VLLMBackend):
    """Starts vLLM, with top-k in the sampling settings."""

    def generate(self, reqs, sp):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        params = [SamplingParams(n=r["n"], temperature=sp["temperature"], top_p=sp["top_p"], top_k=sp.get("top_k", -1), max_tokens=sp["max_tokens"],
                                 stop_token_ids=list(sp["stop_ids"]), seed=r["seed"], **sp.get("more", {})) for r in reqs]
        loras = [LoRARequest(lora_name=f"{a['name']}#{a['iid']}", lora_int_id=a["iid"], lora_path=a["path"]) if a else None for a in (r["adapter"] for r in reqs)]
        out = self.llm.generate([dict(prompt_token_ids=list(r["ids"])) for r in reqs], params, lora_request=loras, use_tqdm=False)
        return [[(list(o.token_ids), o.finish_reason) for o in x.outputs] for x in out]


class Writer:
    """Asks the engine, each request with the adapter it names (None: the untrained model)."""

    def __init__(self, C, tok, engine):
        self.C, self.tok, self.engine = C, tok, engine
        self.stops, self.end = T.stop_ids_of(tok, C), T.turn_end_of(tok, C)[1]

    def ids(self, messages):
        return self.tok(T.chat_text(self.C, self.tok, messages), add_special_tokens=False).input_ids

    def write(self, reqs, kind):
        """For each request {problem, prompt, n, seed, adapter}: its answers as rows {problem, k, prompt, ids, text, tokens, cut}."""
        sp = dict(self.C["sampling"][kind], stop_ids=self.stops)
        outs = self.engine.generate([dict(ids=r["prompt"], n=r["n"], seed=r["seed"], adapter=r["adapter"]) for r in reqs], sp)
        rows = []
        for r, replies in zip(reqs, outs):
            for k, (ids, why) in enumerate(replies):
                ids, body, ended = T.normalize(ids, why, self.stops, self.end)
                rows.append(dict(problem=r["problem"], k=k, prompt=r["prompt"], ids=ids, tokens=len(ids), cut=not ended,
                                 text=self.tok.decode(body, skip_special_tokens=True)))
        return rows

    def write_set(self, name, prompts, ai, adapter, kind, n, letter, seed=None):
        """One AI's replies to one prompt set, saved as <name>__<ai>.jsonl. The seeds are the same for every AI with the same `seed` (None: the job's)."""
        seed = self.C["seed"] if seed is None else seed
        reqs = [dict(problem=p, prompt=self.ids(m), n=n, seed=seed_of(seed, name, p), adapter=adapter) for p, m in sorted(prompts.items())]
        rows = [dict(id=f"{r['problem']}-{letter}{r['k']:02d}", ai=ai, text=r["text"], tokens=r["tokens"], cut=r["cut"]) for r in self.write(reqs, kind)]
        save_rows(f"{name}__{ai}.jsonl", rows)
        return rows


def try_engine(C, writer, learner):
    """One short call that holds both new adapters and none at once, as every step will: a fault shows now, not after AI0's writing."""
    ask = writer.ids([dict(role="user", content="Write one word.")])
    reqs = [dict(ids=ask, n=2, seed=i, adapter=a) for i, a in enumerate([None] + [learner.served(t["name"]) for t in C["tracks"]])]
    kinds = C["sampling"]
    out = writer.engine.generate(reqs, dict(kinds["answers"] if "answers" in kinds else kinds["jobs"], max_tokens=8, stop_ids=writer.stops))
    if [len(o) for o in out] != [2] * len(reqs) or not all(ids for o in out for ids, _ in o):
        raise RuntimeError(f"the engine's trial came back wrong: {[[len(ids) for ids, _ in o] for o in out]}")


def work(path, inputs, check, build, run, end_name, counts=lambda: {}, on_folder=lambda folder: None):
    """One job from its settings file to its last word: read the files (``inputs(C)``), check the machine (``check(C)``), ``build(C)`` -> (tokenizer, engine, learner), try the
    engine, ``run(C, writer, learner, data, started)``, and always end the rental. ``end_name`` is the file that says how it went; what ``run`` returns, if a dict, goes
    into it, and so does what ``counts()`` says. ``on_folder(folder)`` is told the job's folder before anything else (for a caller's own helpers)."""
    started = time.time()
    T.OUT = os.path.dirname(os.path.abspath(path))
    on_folder(T.OUT)
    end, pause = dict(ok=False), 0
    try:          # every way out, a bad settings file too, must reach the all_done below: it ends the rental
        with open(path, encoding="utf-8") as fh:
            C = json.load(fh)
        pause = C.get("pause_s", PAUSE_S)
        data = inputs(C)
        say("checking_jail")
        check(C)
        say("loading")
        tok, engine, learner = build(C)
        writer = Writer(C, tok, engine)
        print("choices", json.dumps(T.choices(C, tok, getattr(learner, "dev", "cuda"))), flush=True)
        say("trying_engine")
        try_engine(C, writer, learner)
        said = run(C, writer, learner, data, started)
        end = dict(said if isinstance(said, dict) else {}, ok=True)
    except Stop as e:
        end = dict(ok=False, stopped=str(e))
    except BaseException as e:
        end = dict(ok=False, error=f"{type(e).__name__}: {e}"[:1500], traceback=traceback.format_exc()[-4000:])
    finally:
        T.atomic_json(os.path.join(T.OUT, end_name), dict(end, minutes=round((time.time() - started) / 60, 1), **counts()))
        say("saving", **{k: v for k, v in end.items() if k != "traceback"})
        time.sleep(pause)          # the side fetcher looks once a minute; the machine is closed right after all_done
        say("all_done", **{k: v for k, v in end.items() if k != "traceback"})
