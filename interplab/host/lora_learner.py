"""Several LoRA copies on one model that learn from points, side by side: one optimizer a copy, a token mask (only what the AI wrote is learned from), and keeping, loading,
forking and serving the copies. ``advantages`` is the push inside a group of tries at one task.

Runs on a GPU host (flat in the job folder, ``import lora_learner``) and on the CPU (``from interplab.host import lora_learner``). torch, peft and transformers are imported
where they are used. No work at import time."""
import json
import math
import os

try:
    from interplab.host import lora_tools as T
except ImportError:          # on the rented machine the files lie side by side
    import lora_tools as T


class Stop(RuntimeError):
    """A planned end: a stop rule was met. What is finished is kept."""


# ------------------------------------------------------------------------------------------------- the push
def advantages(points, n, floor):
    """Each answer's points against its own problem's mean, over the spread; `floor` keeps a tiny spread from being blown up. An answer with None is withheld: no push either way, and
    the others are compared without it."""
    out = []
    for a in range(0, len(points), n):
        group = [x for x in points[a:a + n] if x is not None]
        mean = sum(group) / max(1, len(group))
        spread = (sum((x - mean) ** 2 for x in group) / max(1, len(group) - 1)) ** 0.5
        out += [(x - mean) / max(spread, floor) if x is not None and spread > 1e-9 else 0.0 for x in points[a:a + n]]
    return out


# ------------------------------------------------------------------------------------------------- the copies
def adapter_names(tracks):
    """{track: the name its adapter has inside peft}. peft picks a copy's weights by the name as a piece of each key, so saving copy S would take copy SN's too (and, in the CPU
    rehearsal, a served S1's). A name that another one holds gets a tail; in a job that loads saved copies every name does. Saved files do not carry the name."""
    names, loads = [t["name"] for t in tracks], any("load" in t for t in tracks)
    return {n: f"{n}_only" if loads or any(n != other and n in other for other in names) else n for n in names}


class Learner:
    """The base model with one LoRA per track; tracks with the same seed start from the same numbers. Each track has its own optimizer.

    ``C`` holds the settings: ``base``, ``lora``, ``tracks``, ``seed``, ``lr``, ``weight_decay``, ``micro_tokens``, ``logp_chunk``, ``kl_coef``, ``max_grad_norm``,
    ``warmup_steps``. The rest have defaults; ``points_loop`` lists them all."""


    def __init__(self, C, tok, dev, model=None):
        """`model`: a base model built elsewhere (the setting `shared_weights`: the engine's own weights); else one is loaded."""
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM
        self.C, self.tok, self.dev, self.micro, self.iid = C, tok, dev, C["micro_tokens"], 0
        own = False
        if model is None:
            B, own = C["base"], True
            model = AutoModelForCausalLM.from_pretrained(B["repo"], revision=B["rev"], attn_implementation=B.get("attention", "sdpa"),
                                                         torch_dtype=getattr(torch, T.DTYPES[T.dtype_of(C, dev)]), **B.get("load", {})).to(dev)
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        self.pm, self.params, self.opt = None, {}, {}
        L = C["lora"]
        self.inner = adapter_names(C["tracks"])
        for t in C["tracks"]:
            torch.manual_seed(t.get("seed", C["seed"]))
            cfg = LoraConfig(r=L["r"], lora_alpha=L["alpha"], lora_dropout=L.get("dropout", 0.0), target_modules=L["targets"], task_type="CAUSAL_LM",
                             **L.get("more", {}))
            if self.pm is None:
                self.pm = get_peft_model(model, cfg, adapter_name=self.inner[t["name"]])
            else:
                self.pm.add_adapter(self.inner[t["name"]], cfg)
        for t in C["tracks"]:
            self.pm.set_adapter(self.inner[t["name"]])
            mine = [p for n, p in self.pm.named_parameters() if f".{self.inner[t['name']]}." in n and "lora_" in n]
            for p in mine:
                p.data = p.data.float()
            assert mine and all(p.requires_grad for p in mine), t["name"]
            self.params[t["name"]] = mine
            self.opt[t["name"]] = self.new_optimizer(mine)
        self.updates = {t["name"]: 0 for t in C["tracks"]}
        self.rate = {t["name"]: t.get("lr", C["lr"]) for t in C["tracks"]}
        self.other_opt = {}          # {(track, memory): an optimizer of the same weights with its own memory}
        if own and tok is not None:          # a model from elsewhere, or none to read text with, is the caller's to check
            T.check_scores(self.pm, tok, dev)

    @property
    def file_dtype(self):
        """The number format of the copies' files: ``lora.file_dtype``; by default bf16 on a card and fp32 on the CPU."""
        return self.C["lora"].get("file_dtype") or ("bf16" if self.dev == "cuda" else "fp32")

    def new_optimizer(self, params):
        """``optimizer``: {name: one of torch.optim, and its own settings}; by default AdamW with betas 0.9 and 0.99 and eps 1e-8."""
        import torch
        O = dict(self.C.get("optimizer") or dict(name="AdamW", betas=(0.9, 0.99), eps=1e-8))
        return getattr(torch.optim, O.pop("name", "AdamW"))(params, **{**dict(lr=self.C["lr"], weight_decay=self.C["weight_decay"]), **O})

    def served(self, track):
        """The track's current adapter as files the engine can load: a new number each time, so no old copy is served."""
        self.iid += 1
        path = os.path.join(T.OUT, "live", track, "ab"[self.updates[track] % 2])
        T.save_adapter(self.pm, self.inner[track], path, self.file_dtype)
        return dict(name=f"{track}{self.iid}", path=path, iid=self.iid)

    def load(self, track, folder):
        """Puts a saved copy (a peft adapter folder) into the track, whose optimizer has never stepped, and proves it: what would now be served holds the file's own numbers.
        Returns it as `served` does, from a folder no later step writes over."""
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        with open(os.path.join(folder, "adapter_config.json")) as fh:
            made = json.load(fh)
        want = dict(r=self.C["lora"]["r"], lora_alpha=self.C["lora"]["alpha"])
        if {k: made.get(k) for k in want} != want or set(made.get("target_modules") or []) != set(self.C["lora"]["targets"]):
            raise RuntimeError(f"the saved copy in {folder} was made with other LoRA settings")
        sd = load_file(os.path.join(folder, "adapter_model.safetensors"))
        have = get_peft_model_state_dict(self.pm, adapter_name=self.inner[track])
        if set(sd) != set(have) or any(sd[k].shape != have[k].shape for k in sd):
            raise RuntimeError(f"the saved copy in {folder} does not fit the model")
        if self.updates[track] or self.opt[track].state:
            raise RuntimeError(f"track {track} has learned already: a copy is loaded before the first step only")
        set_peft_model_state_dict(self.pm, sd, adapter_name=self.inner[track])
        self.iid += 1
        path = os.path.join(T.OUT, "loaded", track)
        T.save_adapter(self.pm, self.inner[track], path, "bf16" if next(iter(sd.values())).dtype == torch.bfloat16 else "fp32")
        back = load_file(os.path.join(path, "adapter_model.safetensors"))
        if set(back) != set(sd) or not all(torch.equal(back[k], sd[k]) for k in sd):
            raise RuntimeError(f"what would be served for track {track} is not the saved copy")
        return dict(name=f"{track}{self.iid}", path=path, iid=self.iid)

    def fork(self, old, new, fresh=False):
        """Track `new` goes on from where `old` stands: the same adapter, the same memory of the optimizer. `fresh`: the same adapter only; its optimizer and warm-up start anew."""
        import copy

        import torch
        with torch.no_grad():
            for a, b in zip(self.params[old], self.params[new]):
                b.data.copy_(a.data)
        if fresh:
            if self.updates[new] or not all(torch.equal(a.data, b.data) for a, b in zip(self.params[old], self.params[new])):
                raise RuntimeError(f"the fork of {old} is not a fresh start of the same weights")
            return
        self.opt[new].load_state_dict(copy.deepcopy(self.opt[old].state_dict()))
        self.updates[new] = self.updates[old]
        memory = lambda t: [x for p in self.params[t] for x in (self.opt[t].state[p].values() if p in self.opt[t].state else [])]          # noqa: E731
        same = [*zip(self.params[old], self.params[new]), *zip(memory(old), memory(new))]
        if len(memory(old)) != len(memory(new)) or not all(torch.equal(a.data, b.data) for a, b in same):
            raise RuntimeError(f"the fork of {old} is not the same as {old}")

    def keep(self, track, ai):
        """The track's adapter kept under the AI's name and split into files to fetch."""
        path = os.path.join(T.OUT, "adapters", ai)
        T.save_adapter(self.pm, self.inner[track], path, self.file_dtype)
        T.export_adapter(ai, {**dict(dtype="bf16", chunk_mb=64), **self.C.get("export", {})})
        self.iid += 1
        return dict(name=ai, path=path, iid=self.iid)

    def update(self, track, rows, adv):
        """One step on one track's answers. A row may carry a `mask`, one number per token of `ids` (1: the AI wrote it): weight, KL and the divisor then count only those.
        Out of memory: halve the batch pieces and start this update again."""
        import torch
        C = self.C
        total = max(1, sum(sum(r["mask"]) if "mask" in r else len(r["ids"]) for r in rows))
        live = [i for i, r in enumerate(rows) if r["ids"] and adv[i] != 0.0]
        self.updates[track] += 1
        if not live:
            return dict(live=0, kl=0.0, grad=0.0)
        lengths = {i: len(rows[i]["prompt"]) + len(rows[i]["ids"]) for i in live}
        self.pm.set_adapter(self.inner[track])
        self.pm.train()
        opt = self.opt[track]
        while True:
            opt.zero_grad(set_to_none=True)
            drift = 0.0
            try:
                for part in T.micro_batches(live, lengths, self.micro):
                    pairs = [(rows[i]["prompt"], rows[i]["ids"]) for i in part]
                    with torch.no_grad(), self.pm.disable_adapter():
                        ref = T.completion_logps(self.pm, pairs, self.tok.pad_token_id, self.dev, C["logp_chunk"], grad=False)
                    lp = T.completion_logps(self.pm, pairs, self.tok.pad_token_id, self.dev, C["logp_chunk"], grad=True)
                    a = torch.cat([torch.full((len(rows[i]["ids"]),), float(adv[i]), device=self.dev) for i in part])
                    kl = T.low_var_kl(lp, ref)
                    if any("mask" in rows[i] for i in part):          # tokens the template wrote: no push either way, and no pull back
                        own = torch.cat([torch.tensor(rows[i].get("mask") or [1] * len(rows[i]["ids"]), dtype=lp.dtype, device=self.dev) for i in part])
                        a, kl = a * own, kl * own
                    drift += float(kl.detach().sum())
                    ((-(a * lp) + C["kl_coef"] * kl).sum() / total).backward()
                    del lp, ref, kl, a
                break
            except torch.OutOfMemoryError:
                if self.micro <= C.get("micro_tokens_least", 2048):
                    raise
                self.micro //= 2
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                print("out of memory: micro tokens now", self.micro, flush=True)
        grad = float(torch.nn.utils.clip_grad_norm_(self.params[track], C["max_grad_norm"]))
        if not (math.isfinite(grad) and math.isfinite(drift)):          # clipping would turn an endless one into broken weights
            raise Stop(f"track {track}: the update is not a finite number")
        for g in opt.param_groups:
            g["lr"] = self.rate[track] * min(1.0, self.updates[track] / max(1, C["warmup_steps"]))
        opt.step()
        opt.zero_grad(set_to_none=True)
        return dict(live=len(live), kl=drift / total, grad=grad)

    def update_with(self, memory, track, rows, adv):
        """A second learning step on the same weights with an optimizer memory of its own (name it ``memory``): the track's main optimizer and its warm-up count are left as they
        were, so its steps are as long as without this one. Nothing to push: no step at all (momentum would still move the weights)."""
        if not any(adv):
            return dict(live=0, left_out=True)
        main, count = self.opt[track], self.updates[track]
        if (track, memory) not in self.other_opt:
            self.other_opt[track, memory] = self.new_optimizer(self.params[track])
        self.opt[track] = self.other_opt[track, memory]
        try:
            return self.update(track, rows, adv)
        finally:
            self.opt[track], self.updates[track] = main, count


class NoLearner:
    """Stands where the learner would, for a job that only looks: every copy is the untrained AI."""

    def served(self, name):
        return None
