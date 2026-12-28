"""The model-side helpers of a job that learns from points: its folder and status file, adapter files (save, export), token scores with their gradient, the KL against the
base model, batching by size, and the two engines that write (vLLM on the card, Hugging Face ``generate`` for CPU tests).

``OUT`` is the job's folder: ``points_job.work`` sets it to the folder of the settings file; a caller that does not go through ``work`` sets it itself. Runs on a GPU host (flat in the job folder) and on the CPU. torch, peft,
transformers and vllm are imported where they are used."""
import copy
import hashlib
import json
import os
import shutil
import time

try:
    from interplab.host.nm_orders import atomic_json
except ImportError:          # on the rented machine the files lie side by side
    from nm_orders import atomic_json

# flat in a job folder (on the rented machine): that folder. Imported as part of the package: unset, so that nothing is ever written into the package by mistake
OUT = os.path.dirname(os.path.abspath(__file__)) if __name__ == "lora_tools" else None


# ------------------------------------------------------------------------------------------------- the job's folder
def status(phase, **extra):
    if OUT is None:          # no job folder yet: nothing to write the status into
        return
    extra.update(phase=phase, t=time.time())
    atomic_json(os.path.join(OUT, "status.json"), extra)


# ------------------------------------------------------------------------------------------------- the model: every choice a setting, each with a default
DTYPES = dict(bf16="bfloat16", fp16="float16", fp32="float32")          # the short names used in settings and files


def base_of(C):
    return C.get("base") or {}


def dtype_of(C, dev="cuda"):
    """The number format the model runs in: ``base.dtype`` (bf16, fp16 or fp32); by default bf16 on a card and fp32 on the CPU."""
    name = base_of(C).get("dtype") or ("bf16" if dev == "cuda" else "fp32")
    if name not in DTYPES:
        raise ValueError(f"base.dtype is {name!r}; it must be one of {', '.join(DTYPES)}")
    return name


def load_tokenizer(C):
    from transformers import AutoTokenizer
    B = base_of(C)
    tok = AutoTokenizer.from_pretrained(B["repo"], revision=B["rev"], **B.get("load", {}))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def chat_text(C, tok, messages):
    """The prompt as text, by the model's own chat template. ``base.template`` holds what the template is told; by default ``{"enable_thinking": false}``, which a template
    that has no such switch ignores."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **base_of(C).get("template", {"enable_thinking": False}))


def turn_end_of(tok, C=None):
    """(text, id) of the token that ends a reply: ``base.turn_end``; by default what the model's chat template writes after a reply, else ``<|im_end|>`` if the tokenizer has
    it, else the tokenizer's own end token."""
    def id_of(text):
        i = tok.convert_tokens_to_ids(text) if text else None
        return i if isinstance(i, int) and i >= 0 and i != getattr(tok, "unk_token_id", None) else None

    want = base_of(C or {}).get("turn_end")
    if want:
        if id_of(want) is None:
            raise ValueError(f"base.turn_end is {want!r}, which is not one token of this model's tokenizer")
        return want, id_of(want)
    if getattr(tok, "chat_template", None):
        said = "one two three"
        text = tok.apply_chat_template([dict(role="user", content="Count."), dict(role="assistant", content=said)], tokenize=False)
        after = tok(text.split(said)[-1].lstrip(), add_special_tokens=False).input_ids[:1]
        if after and after[0] in tok.added_tokens_decoder:
            return tok.convert_ids_to_tokens(after[0]), after[0]
    if id_of("<|im_end|>") is not None:
        return "<|im_end|>", id_of("<|im_end|>")
    if tok.eos_token_id is None:
        raise ValueError("this tokenizer names no token that ends a reply: set base.turn_end")
    return tok.eos_token, tok.eos_token_id


def stop_ids_of(tok, C=None):
    """The tokens that end a reply, as sorted ids: the turn's end (``turn_end_of``), the tokenizer's own end token and its padding."""
    ids = {i for i in (tok.eos_token_id, tok.pad_token_id) if isinstance(i, int) and i >= 0 and i != tok.unk_token_id}
    return sorted(ids | {turn_end_of(tok, C)[1]})


def choices(C, tok, dev):
    """The choices a job runs with, defaults filled in, for its log: a default that changes one day must not hide what an old run used."""
    B = base_of(C)
    return dict(model=B.get("repo"), revision=B.get("rev"), dtype=dtype_of(C, dev), attention=B.get("attention", "sdpa"), turn_end=turn_end_of(tok, C)[0],
                stops=stop_ids_of(tok, C), template=B.get("template", {"enable_thinking": False}))


def normalize(ids, finish, stops, end_id):
    """(ids incl. the end token when the turn ended, body without it). vLLM keeps the stop token; if it ever does
    not, the turn-end token is appended so training learns to stop."""
    ids = list(ids)
    cut = next((k for k, t in enumerate(ids) if t in stops), None)
    if cut is not None:
        ids = ids[:cut + 1]
    ended = bool(ids) and ids[-1] in stops
    if finish == "stop" and not ended:
        ids.append(end_id)
        ended = True
    return ids, (ids[:-1] if ended else ids), ended


# ------------------------------------------------------------------------------------------------- the two engines
class VLLMBackend:
    name = "vllm"

    def __init__(self, C, seed, v1=True, eager=None):
        os.environ["VLLM_USE_V1"] = "1" if v1 else "0"
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"   # this process may have touched CUDA; never fork after that
        from vllm import LLM
        V = C["vllm"]
        self.v1 = v1
        args = dict(model=C["base"]["repo"], revision=C["base"]["rev"], tokenizer=C["base"]["repo"],
                    tokenizer_revision=C["base"]["rev"], dtype=DTYPES[dtype_of(C)], seed=seed, enable_lora=True,
                    max_lora_rank=C["lora"]["r"], max_loras=V["max_loras"],
                    gpu_memory_utilization=V["gpu_memory_utilization"], max_model_len=V["max_model_len"],
                    max_num_seqs=V["max_num_seqs"], enforce_eager=V["enforce_eager"] if eager is None else eager,
                    enable_prefix_caching=True)
        self.llm = LLM(**{**args, **V.get("more", {})})          # ``vllm.more``: any other engine setting by its own name, or another value for one of these

    def generate(self, reqs, sp):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        prompts = [dict(prompt_token_ids=list(r["ids"])) for r in reqs]
        params = [SamplingParams(n=r["n"], temperature=sp["temperature"], top_p=sp["top_p"], max_tokens=sp["max_tokens"],
                                 stop_token_ids=list(sp["stop_ids"]), seed=r.get("seed")) for r in reqs]
        loras = [LoRARequest(lora_name=f"{r['adapter']['name']}#{r['adapter']['iid']}", lora_int_id=r["adapter"]["iid"],
                             lora_path=r["adapter"]["path"]) if r["adapter"] else None for r in reqs]
        outs = self.llm.generate(prompts, params, lora_request=loras, use_tqdm=False)
        return [[(list(o.token_ids), o.finish_reason) for o in out.outputs] for out in outs]

    def close(self):
        import gc
        try:
            eng = getattr(self.llm, "llm_engine", None)
            for obj in (getattr(eng, "engine_core", None), eng):
                if obj is not None and hasattr(obj, "shutdown"):
                    obj.shutdown()
        except Exception:
            pass
        self.llm = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class HFBackend:
    """Hugging Face generate on the PEFT model. Adapters are run names (training) or checkpoint paths (eval)."""
    name = "hf"

    def __init__(self, pm, tok, C, dev):
        self.pm, self.tok, self.C, self.dev = pm, tok, C, dev
        self.loaded = []

    def _activate(self, adapter):
        import contextlib
        is_peft = hasattr(self.pm, "peft_config")
        if adapter is None:
            return self.pm.disable_adapter() if is_peft else contextlib.nullcontext()
        n = adapter["name"]
        if not is_peft:   # a plain base model (standalone eval): wrap it with the first adapter
            from peft import PeftModel
            self.pm = PeftModel.from_pretrained(self.pm, adapter["path"], adapter_name=n)
            self.pm.eval()
            self.loaded.append(n)
        elif n not in self.pm.peft_config:
            self.pm.load_adapter(adapter["path"], adapter_name=n)
            self.loaded.append(n)
        self.pm.set_adapter(n)
        return contextlib.nullcontext()

    def _base(self):
        return self.pm.get_base_model() if hasattr(self.pm, "get_base_model") else self.pm

    def _evict(self, keep):
        while len(self.loaded) > 2:
            n = self.loaded.pop(0)
            if n != keep and n in self.pm.peft_config:
                self.pm.delete_adapter(n)

    def generate(self, reqs, sp):
        import torch
        tok = self.tok
        res = [None] * len(reqs)
        groups = {}
        for i, r in enumerate(reqs):
            groups.setdefault((r["adapter"]["name"] if r["adapter"] else None, r["n"]), []).append(i)
        was_training = self.pm.training
        self.pm.eval()
        gc_on = getattr(self._base(), "is_gradient_checkpointing", False)
        if gc_on:
            self._base().gradient_checkpointing_disable()
        try:
            for (aname, n), idxs in groups.items():
                adapter = reqs[idxs[0]]["adapter"]
                bs = max(1, self.C["hf_gen_batch"] // n)
                with self._activate(adapter):
                    pm = self.pm
                    for c0 in range(0, len(idxs), bs):
                        chunk = idxs[c0:c0 + bs]
                        seqs = [reqs[i]["ids"] for i in chunk]
                        Lp = max(len(s) for s in seqs)
                        ids = torch.tensor([[tok.pad_token_id] * (Lp - len(s)) + list(s) for s in seqs], device=self.dev)
                        att = torch.tensor([[0] * (Lp - len(s)) + [1] * len(s) for s in seqs], device=self.dev)
                        with torch.no_grad():
                            out = pm.generate(input_ids=ids, attention_mask=att, do_sample=True, temperature=sp["temperature"],
                                              top_p=sp["top_p"], top_k=0, max_new_tokens=sp["max_tokens"],
                                              num_return_sequences=n, pad_token_id=tok.pad_token_id,
                                              eos_token_id=list(sp["stop_ids"]))
                        for b, i in enumerate(chunk):
                            lst = []
                            for s in range(n):
                                gen = out[b * n + s, Lp:].tolist()
                                cut = next((k for k, t in enumerate(gen) if t in sp["stop_ids"]), None)
                                lst.append((gen[:cut + 1], "stop") if cut is not None else (gen, "length"))
                            res[i] = lst
                if adapter:
                    self._evict(keep=adapter["name"])
        finally:
            if gc_on:
                self._base().gradient_checkpointing_enable()
            if was_training:
                self.pm.train()
        return res

    def close(self):
        pass


# ------------------------------------------------------------------------------------------------- adapters
def save_adapter(pm, adapter, dest, dtype):
    """Write one adapter of the PEFT model as a standalone PEFT/vLLM-loadable directory (atomic)."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file
    sd = get_peft_model_state_dict(pm, adapter_name=adapter)
    dt = dict(fp32=torch.float32, bf16=torch.bfloat16, fp16=torch.float16)[dtype]
    sd = {k: v.detach().to(dt).contiguous().cpu() for k, v in sd.items()}
    tmp = dest + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    save_file(sd, os.path.join(tmp, "adapter_model.safetensors"), metadata={"format": "pt"})
    cfg = copy.deepcopy(pm.peft_config[adapter])
    cfg.inference_mode = True
    cfg.save_pretrained(tmp)
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(tmp, dest)


def export_adapter(name, opts):
    """A fetchable copy of adapters/<name> cast to opts["dtype"] (default bf16), split into opts["chunk_mb"]-MB parts adapter_<name>.partNN, then adapter_<name>.json (config,
    sha256, parts) last, so a fetcher that sees the json has every part. Parts are written under a .tmp name and renamed when complete."""
    import torch
    from safetensors.torch import load_file, save_file
    src = os.path.join(OUT, "adapters", name)
    dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[opts.get("dtype", "bf16")]
    sd = {k: v.to(dt).contiguous() for k, v in load_file(os.path.join(src, "adapter_model.safetensors")).items()}
    flat = os.path.join(OUT, f"exp_{name}.safetensors.tmp")
    save_file(sd, flat)
    data = open(flat, "rb").read()
    os.remove(flat)
    step = max(1, int(float(opts.get("chunk_mb", 64)) * 2**20))
    parts = []
    for k in range(0, len(data), step):
        p = f"adapter_{name}.part{k // step:02d}"
        with open(os.path.join(OUT, p + ".tmp"), "wb") as fh:
            fh.write(data[k:k + step])
        os.replace(os.path.join(OUT, p + ".tmp"), os.path.join(OUT, p))
        parts.append(p)
    atomic_json(os.path.join(OUT, f"adapter_{name}.json"),
                dict(name=name, dtype=opts.get("dtype", "bf16"), bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                     parts=parts, adapter_config=json.load(open(os.path.join(src, "adapter_config.json")))))


# ------------------------------------------------------------------------------------------------- learning
def body_and_head(base):
    """The model without its last projection, and that projection, whatever the model's family calls them."""
    if hasattr(base, "model") and hasattr(base, "lm_head"):
        return base.model, base.lm_head
    body, head = base.get_decoder(), base.get_output_embeddings()
    if body is None or head is None or body is base:
        raise RuntimeError(f"{type(base).__name__}: cannot tell its body from its last projection, so it cannot learn here")
    return body, head


def check_scores(pm, tok, dev):
    """``completion_logps`` takes the model apart: its body, then its last projection. A family that does more in between or after (some scale or squeeze the scores) would learn
    from wrong numbers without a word. So one short text goes through the whole model, and what goes into and comes out of its last projection must be what the body gives and
    what the model answers; else the job stops here."""
    import torch
    base, seen = pm.get_base_model(), {}
    body, head = body_and_head(base)
    ids = torch.tensor([tok("The cat sat on the mat.", add_special_tokens=False).input_ids], device=dev)
    hook = head.register_forward_hook(lambda module, args, out: seen.update(into=args[0], out=out))
    try:
        with torch.no_grad():
            answer = pm(input_ids=ids, use_cache=False).logits
            given = body(input_ids=ids, use_cache=False).last_hidden_state
    finally:
        hook.remove()
    if not seen or not torch.equal(seen["out"].float(), answer.float()) or not torch.allclose(seen["into"].float(), given.float(), rtol=1e-2, atol=1e-4):
        raise RuntimeError(f"{type(base).__name__} changes its scores around its last projection, so the numbers it would learn from are wrong: this family is not supported")


def completion_logps(pm, rows, pad_id, dev, chunk, grad):
    """Log-prob of every completion token. rows: [(prompt_ids, completion_ids)], left-padded into one batch. The
    vocabulary projection runs in checkpointed chunks, so full-vocabulary logits are never all held at once."""
    import torch
    from torch.utils.checkpoint import checkpoint
    L = max(len(p) + len(c) for p, c in rows)
    ids = torch.tensor([[pad_id] * (L - len(p) - len(c)) + list(p) + list(c) for p, c in rows], device=dev)
    att = torch.tensor([[0] * (L - len(p) - len(c)) + [1] * (len(p) + len(c)) for p, c in rows], device=dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    body, head = body_and_head(pm.get_base_model())
    h = body(input_ids=ids, attention_mask=att, position_ids=pos, use_cache=False).last_hidden_state
    bi, ti = [], []
    for b, (p, c) in enumerate(rows):
        bi += [b] * len(c)
        ti += list(range(L - len(c) - 1, L - 1))
    bi = torch.tensor(bi, device=dev)
    ti = torch.tensor(ti, device=dev)
    hs, tg = h[bi, ti], ids[bi, ti + 1]

    def lp_of(x, y):
        lg = head(x).float()
        return lg.gather(-1, y[:, None]).squeeze(-1) - torch.logsumexp(lg, -1)
    out = []
    for k in range(0, hs.shape[0], chunk):
        x, y = hs[k:k + chunk], tg[k:k + chunk]
        out.append(checkpoint(lp_of, x, y, use_reentrant=False) if grad else lp_of(x, y))
    return torch.cat(out)


def low_var_kl(lp, ref):
    """verl's low_var_kl (k3) estimator of KL(policy || reference) per token, clamped as verl does."""
    import torch
    kl = torch.clamp(ref - lp, -20, 20)
    return torch.clamp(torch.exp(kl) - kl - 1, -10, 10)


def micro_batches(idx, lengths, budget):
    """Index groups whose padded size (rows x longest) stays within budget tokens; longest first."""
    order = sorted(idx, key=lambda i: -lengths[i])
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[cur[0]] > budget:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out
