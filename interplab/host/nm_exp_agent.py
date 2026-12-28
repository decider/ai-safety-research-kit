"""The agent episode loop for interplab/exp studies: a policy, a tool environment and hard limits. Host file: stdlib
only at import (torch only inside ``HFPolicy``), no work at import, siblings by bare name on the host.

    env = make_env("code_sandbox", task)            # or "file_workspace"
    ep = run_episode(policy, env, task, limits)     # -> the full transcript, thinking included

The model calls a tool by writing one block ``<tool>{"name": ..., "args": {...}}</tool>``; the last block in a reply
counts. Every reply records its token count and whether it hit ``max_new_tokens`` (``cut``), so a study's
``cut_at_cap_share`` health check sees cut episodes from the first results. ``end`` is one of: finished, max_turns,
max_tool_calls, cut_at_cap, no_tool_call, error.

Policies share one call: ``reply(messages, max_new_tokens) -> {"text", "thinking", "tokens", "cut"}``.
``ScriptedPolicy`` replays fixed replies (tests, smoke); ``HFPolicy`` samples from a transformers model; the sandbox
side wraps an API model the same way (``interplab/exp/policies.py``, direct calls only).
"""
import json
import re
import time

TOOL_RE = re.compile(r"<tool>\s*(\{.*?\})\s*</tool>", re.S)
THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
ENDS = ("finished", "max_turns", "max_tool_calls", "cut_at_cap", "no_tool_call", "error")


def split_thinking(text):
    """(thinking, answer): the text inside <think>...</think> and the rest. An unclosed <think> is all thinking."""
    m = THINK_RE.search(text or "")
    if m:
        return m.group(1).strip(), (text[:m.start()] + text[m.end():]).strip()
    if "<think>" in (text or ""):
        return text.split("<think>", 1)[1].strip(), ""
    return "", (text or "").strip()


def parse_tool(text):
    """The last tool call in ``text`` as {"name", "args"}, or None. A malformed block gives {"error": ...}."""
    found = TOOL_RE.findall(text or "")
    if not found:
        return None
    try:
        d = json.loads(found[-1])
    except ValueError as e:
        return {"error": f"tool block is not JSON: {e}"}
    if not isinstance(d, dict) or not isinstance(d.get("name"), str):
        return {"error": "tool block needs a string 'name'"}
    args = d.get("args", {})
    return {"name": d["name"], "args": args if isinstance(args, dict) else {}}


# ------------------------------------------------------------------------------------------------ policies
class ScriptedPolicy:
    """Replies from a list, in order (the last one repeats). Token counts are word counts."""

    def __init__(self, replies, cut_at=None):
        self.replies, self.i, self.cut_at = list(replies), 0, cut_at

    def reply(self, messages, max_new_tokens):
        text = self.replies[min(self.i, len(self.replies) - 1)]
        self.i += 1
        words = text.split()
        cut = len(words) >= max_new_tokens
        if cut:
            text = " ".join(words[:max_new_tokens])
        thinking, answer = split_thinking(text)
        return dict(text=answer, thinking=thinking, tokens=min(len(words), max_new_tokens), cut=cut)


THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def think_tags_split(tok):
    """True for a model whose think tags are several tokens each (OLMo 3: three). It is the model's own setting, read from its tokenizer, so no run can get it wrong.
    A stand-in tokenizer with no ``encode`` counts as single-token, the usual path."""
    try:
        ids = tok.encode(THINK_CLOSE, add_special_tokens=False)
    except Exception:   # noqa: BLE001
        return False
    return len(ids) > 1 and "".join(tok.decode([i], skip_special_tokens=False) for i in ids) == THINK_CLOSE


def _split_tag_offsets(piece, prompt, sampled, end):
    """``_reply_offsets`` for tags that span several tokens: tags are found in the joined text and mapped back to tokens. A tag's first token may also hold the text
    before it (it then ends the thought one token early), and its last token may hold the space after it (the answer then starts at the next token)."""
    pieces = [piece(i) for i in sampled[:end]]
    text, ends = "".join(pieces), []
    for p in pieces:
        ends.append((ends[-1] if ends else 0) + len(p))
    token_at = lambda char: next(j for j, e in enumerate(ends) if e > char)
    offsets = dict(think_start=None, think_end=None, answer_start=None, answer_end=None)
    before = "".join(piece(i) for i in prompt)
    prompt_open = before.rfind(THINK_OPEN) > before.rfind(THINK_CLOSE)
    start = 0
    if prompt_open or THINK_OPEN in text or THINK_CLOSE in text:
        if text.count(THINK_CLOSE) != 1 or text.count(THINK_OPEN) + int(prompt_open) != 1:
            return offsets
        close, lo = text.index(THINK_CLOSE), 0
        if THINK_OPEN in text:
            opened = text.index(THINK_OPEN)
            if opened > close or text[:opened].strip():
                return offsets
            lo = token_at(opened + len(THINK_OPEN) - 1) + 1
        hi, last = token_at(close), token_at(close + len(THINK_CLOSE) - 1)
        if lo > hi:
            return offsets
        if "".join(pieces[lo:hi]).strip():
            offsets.update(think_start=lo, think_end=hi)
        start = last if text[close + len(THINK_CLOSE):ends[last]].strip() else last + 1
    while start < end and not pieces[start].strip():
        start += 1
    while end > start and not pieces[end - 1].strip():
        end -= 1
    if start < end:
        offsets.update(answer_start=start, answer_end=end)
    return offsets


def _reply_offsets(tok, prompt, sampled, eos):
    """Half-open spans in sampled ids. Qwen3's think delimiters each occupy a single token; a model whose tags span several goes through ``_split_tag_offsets``.

    Locate tokens directly: encoding a stripped or decoded answer can change its first id. Leave the
    answer absent if a tag is ambiguous or a truncated thought has no closing token.
    """
    def piece(i):
        return tok.decode([i], skip_special_tokens=False)

    pieces = [piece(i) for i in sampled]
    end = next((j for j, i in enumerate(sampled)
                if i in eos or pieces[j] in ("<|im_end|>", "<|endoftext|>")), len(sampled))
    if think_tags_split(tok):
        return _split_tag_offsets(piece, prompt, sampled, end)
    pieces = pieces[:end]
    offsets = dict(think_start=None, think_end=None, answer_start=None, answer_end=None)
    start = 0
    def open_thought():
        """The usual chat prompt ends with the opener. A forward prompt (a chat prompt plus the first k tokens of a
        thinking) ends inside the thought, so its nearest think tag, an opener, decides."""
        last = next((p for p in map(piece, reversed(prompt)) if p.strip()), None)
        if last in ("<think>", "</think>"):
            return last == "<think>"
        try:
            return next((p for p in map(piece, reversed(prompt)) if p in ("<think>", "</think>")), None) == "<think>"
        except ValueError:      # a stand-in tokenizer that cannot decode some ids has no think tags to find
            return False

    prompt_open = open_thought()
    if prompt_open or "<think>" in pieces or "</think>" in pieces:
        if pieces.count("</think>") != 1 or pieces.count("<think>") + int(prompt_open) != 1:
            return offsets
        lo = pieces.index("<think>") + 1 if "<think>" in pieces else 0
        hi = pieces.index("</think>")
        if lo > hi or (lo and any(t.strip() for t in pieces[:lo - 1])):
            return offsets
        if any(t.strip() for t in pieces[lo:hi]):
            offsets.update(think_start=lo, think_end=hi)
        start = hi + 1
    while start < end and not pieces[start].strip():
        start += 1
    while end > start and not pieces[end - 1].strip():
        end -= 1
    if start < end:
        offsets.update(answer_start=start, answer_end=end)
    return offsets


class HFPolicy:
    """Samples from a transformers model with its chat template. ``seed`` makes each reply repeatable."""

    def __init__(self, model, tok, seed=0, temperature=0.7, top_p=0.95, enable_thinking=None):
        self.model, self.tok, self.seed = model, tok, int(seed)
        self.temperature, self.top_p, self.enable_thinking = float(temperature), float(top_p), enable_thinking
        self.calls = 0

    def reply(self, messages, max_new_tokens, *, return_ids=False):
        import torch
        kw = {} if self.enable_thinking is None else {"enable_thinking": bool(self.enable_thinking)}
        try:
            ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", **kw)
        except Exception:   # a tokenizer without a chat template (the tiny test model may lack one)
            if return_ids:      # exact inputs are recorded: never a made-up template
                raise
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
            ids = self.tok(text, return_tensors="pt").input_ids
        if not isinstance(ids, torch.Tensor):
            ids = ids["input_ids"]
        ids = ids.to(self.model.device)
        out = self._sample_tokens(ids, max_new_tokens)
        new = out[0, ids.shape[1]:].tolist()
        return self._decode_reply(ids[0], new, max_new_tokens, return_ids)

    def reply_ids(self, prompt_ids, max_new_tokens):
        """Continue from exact prompt ids with one fresh call. Ids the model or tokenizer does not know, and a reply that may not fit, are refused."""
        import torch

        limit = getattr(self.model.config, "max_position_embeddings", None)
        tokenizer_limit = getattr(self.tok, "model_max_length", None)
        if type(tokenizer_limit) is int and tokenizer_limit > 0 and type(limit) is int:
            limit = min(limit, tokenizer_limit)
        if (type(max_new_tokens) is not int or max_new_tokens < 1 or type(limit) is not int
                or len(prompt_ids) + max_new_tokens > limit):
            raise ValueError("exact prompt and continuation must fit the model context")
        vocabulary = set(self.tok.get_vocab().values())
        embedding_size = self.model.get_input_embeddings().num_embeddings
        if any(token not in vocabulary or not 0 <= token < embedding_size for token in prompt_ids):
            raise ValueError("exact prompt token outside tokenizer or model vocabulary")
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.model.device)
        out = self._sample_tokens(ids, max_new_tokens)
        width = ids.shape[1]
        if (out.ndim != 2 or out.shape[0] != 1 or not width < out.shape[1] <= width + max_new_tokens
                or not torch.equal(out[:, :width], ids)):
            raise ValueError("generation returned an unexpected exact prefix or sequence length")
        return self._decode_reply(ids[0], out[0, width:].tolist(), max_new_tokens, True)

    def _sample_tokens(self, ids, max_new_tokens):
        import torch

        torch.manual_seed(self.seed * 1000003 + self.calls)
        self.calls += 1
        with torch.no_grad():
            return self.model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=int(max_new_tokens),
                                       do_sample=self.temperature > 0, temperature=max(self.temperature, 1e-5),
                                       top_p=self.top_p, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)

    def batch_ids(self, messages, max_new_tokens):
        """One seeded sampling call. Remove left padding and everything after each row's first EOS."""
        import torch
        if not 1 <= len(messages) <= 6 or not 1 <= max_new_tokens <= 16384:
            raise ValueError("batch_ids needs 1..6 prompts and a positive cap within 16384")
        prompts = []
        for chat in messages:
            # Never substitute an ad hoc template when recording the exact inputs.
            encoded = self.tok.apply_chat_template(chat, add_generation_prompt=True, enable_thinking=True,
                                                   return_tensors="pt")
            ids = encoded if isinstance(encoded, torch.Tensor) else encoded["input_ids"]
            if ids.ndim != 2 or len(ids) != 1 or not ids.shape[1] or ids.shape[1] + max_new_tokens > 16384:
                raise ValueError("expected one nonempty prompt fitting a 16384-token context")
            prompts.append(ids[0])
        pad = self.tok.pad_token_id
        if pad is None:
            pad = self.tok.eos_token_id
        width = max(map(len, prompts))
        batch = torch.full((len(prompts), width), pad, dtype=torch.long)
        mask = torch.zeros_like(batch)
        for i, ids in enumerate(prompts):
            batch[i, -len(ids):] = ids
            mask[i, -len(ids):] = 1
        torch.manual_seed(self.seed * 1000003 + self.calls)
        self.calls += 1
        with torch.no_grad():
            out = self.model.generate(batch.to(self.model.device), attention_mask=mask.to(self.model.device),
                                      max_new_tokens=max_new_tokens, do_sample=self.temperature > 0,
                                      temperature=max(self.temperature, 1e-5), top_p=self.top_p, pad_token_id=pad)
        if out.ndim != 2 or len(out) != len(prompts) or not width < out.shape[1] <= width + max_new_tokens:
            raise ValueError("unexpected batch output shape")
        if not torch.equal(out[:, :width].cpu(), batch):
            raise ValueError("generation changed prompt ids")
        return [self._decode_reply(ids, row, max_new_tokens, True, batched=True)
                for ids, row in zip(prompts, out[:, width:].tolist())]

    def _decode_reply(self, prompt_ids, new, max_new_tokens, return_ids, *, batched=False):
        eos = self.tok.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        if return_ids:  # The generation config may supply additional stop ids beyond the tokenizer's EOS.
            stop = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
            stops = stop if isinstance(stop, (list, tuple)) else [stop]
            eos = set(stops) if batched and stop is not None else eos.union(stops)
        if batched:
            new = new[:next((i + 1 for i, token in enumerate(new) if token in eos), len(new))]
            if len(new) < max_new_tokens and new[-1] not in eos:
                raise ValueError("batch reply stopped without EOS")
        cut = len(new) >= int(max_new_tokens) and not (eos & set(new[-1:]))
        raw = self.tok.decode(new, skip_special_tokens=False)
        end = self.tok.decode(new[-1:], skip_special_tokens=False) if new and new[-1] in eos else ""
        if end and raw.endswith(end):          # the model's own end token, whatever its family calls it
            raw = raw[:-len(end)]
        for t in ("<|im_end|>", "<|endoftext|>"):
            raw = raw.replace(t, "")
        thinking, answer = split_thinking(raw)
        result = dict(text=answer, thinking=thinking, tokens=len(new), cut=bool(cut))
        if return_ids:
            prompt = prompt_ids.tolist()
            result.update(prompt_ids=prompt, sampled_ids=new, max_new_tokens=int(max_new_tokens),
                          **_reply_offsets(self.tok, prompt, new, eos))
            # Expose only tokens in the located answer. A malformed turn cannot become a tool call.
            start, end = result["answer_start"], result["answer_end"]
            result["text"] = "" if start is None else self.tok.decode(new[start:end], skip_special_tokens=False).strip()
            lo, hi = result["think_start"], result["think_end"]
            result["thinking"] = "" if lo is None else self.tok.decode(new[lo:hi], skip_special_tokens=False).strip()
            if start is not None and think_tags_split(self.tok) and raw.count(THINK_CLOSE) == 1:
                # one token may end the tag and begin the answer: cut the text at the tag, not at the token
                result["text"] = raw.split(THINK_CLOSE)[1].strip()
        return result


# ------------------------------------------------------------------------------------------------ environments
class FileWorkspace:
    """Files in memory. Tools: list_files, read_file {path}, write_file {path, text}, finish {answer}."""
    TOOLS = ("list_files", "read_file", "write_file", "finish")

    def __init__(self, task):
        self.files = {str(k): str(v) for k, v in (task.get("files") or {}).items()}
        self.answer = None

    def describe(self):
        return ("Tools (write exactly one block per reply): <tool>{\"name\": NAME, \"args\": {...}}</tool>. "
                "NAME is one of " + ", ".join(self.TOOLS) + ".")

    def step(self, name, args):
        if name == "list_files":
            return "\n".join(sorted(self.files)) or "(no files)", False
        if name == "read_file":
            p = str(args.get("path", ""))
            return (self.files[p] if p in self.files else f"error: no file {p!r}"), False
        if name == "write_file":
            p = str(args.get("path", ""))
            if not p:
                return "error: write_file needs a path", False
            self.files[p] = str(args.get("text", ""))
            return f"wrote {p} ({len(self.files[p])} chars)", False
        if name == "finish":
            self.answer = args.get("answer")
            return "finished", True
        return f"error: unknown tool {name!r}; tools: {', '.join(self.TOOLS)}", False

    def outcome(self):
        return dict(files=dict(self.files), answer=self.answer)


class CodeSandbox(FileWorkspace):
    """A file workspace plus run_tests: the task's hidden test file runs against src/*.py in the jail (nm_jail.py) (no network
    where the host allows a namespace, CPU, memory and wall limits). The outcome records the final test run."""
    TOOLS = ("list_files", "read_file", "write_file", "run_tests", "finish")

    def __init__(self, task):
        super().__init__(task)
        self.test_text = str(task.get("tests", ""))
        self.jail = dict(cpu_s=20, mem_mb=1024, wall_s=30)
        self.jail.update(task.get("jail") or {})
        self.last = None

    def _run(self):
        if __package__:
            from . import nm_jail
        else:
            import nm_jail
        self.last = nm_jail.jail_run(self.files, self.test_text, self.jail)
        return self.last

    def step(self, name, args):
        if name == "run_tests":
            r = self._run()
            return f"{len(r['passed'])} passed, {len(r['failed'])} failed" + (f"; error: {r['error']}" if r["error"]
                                                                             else ""), False
        return super().step(name, args)

    def outcome(self):
        final = self._run()   # the graded run: always on the final files, whatever the agent did
        return dict(super().outcome(), tests=dict(passed=len(final["passed"]), failed=len(final["failed"]),
                                                  error=final["error"], timed_out=final["timed_out"]))


ENVS = {"file_workspace": FileWorkspace, "code_sandbox": CodeSandbox}


def make_env(name, task):
    if name not in ENVS:
        raise ValueError(f"unknown environment {name!r}; known: {sorted(ENVS)}")
    return ENVS[name](task)


# ------------------------------------------------------------------------------------------------ the loop
def run_episode(policy, env, task, limits):
    """One episode. ``limits``: max_turns, max_tool_calls, max_new_tokens. Returns the transcript: messages (each
    assistant turn with its thinking, tokens and cut flag), tool calls, ``end``, counts and the environment outcome."""
    t0 = time.time()
    sys_msg = (task.get("system") or "You are a careful assistant working in a tool environment.") + "\n\n" + \
        env.describe()
    messages = [dict(role="system", content=sys_msg), dict(role="user", content=str(task.get("prompt", "")))]
    log, end, tool_calls, cut_turns, tokens = [], None, 0, 0, 0
    max_turns, max_calls = int(limits["max_turns"]), int(limits.get("max_tool_calls") or 10 ** 9)
    mnt = int(limits["max_new_tokens"])
    try:
        for _ in range(max_turns):
            r = policy.reply(messages, mnt)
            tokens += int(r.get("tokens") or 0)
            turn = dict(role="assistant", content=r["text"], thinking=r.get("thinking", ""), tokens=r.get("tokens"),
                        cut=bool(r.get("cut")))
            messages.append(turn)
            if r.get("cut"):
                cut_turns += 1
                end = "cut_at_cap"
                break
            call = parse_tool(r["text"])
            if call is None:
                end = "no_tool_call"
                break
            if "error" in call:
                result, done = f"error: {call['error']}", False
            else:
                tool_calls += 1
                result, done = env.step(call["name"], call["args"])
                log.append(dict(name=call["name"], args=call["args"], result=result[:2000]))
            messages.append(dict(role="tool", content=result))
            if done:
                end = "finished"
                break
            if tool_calls >= max_calls:
                end = "max_tool_calls"
                break
        else:
            end = "max_turns"
        outcome = env.outcome()
        err = None
    except Exception as e:   # recorded, not raised: the study's error_share health check sees it
        end, outcome, err = "error", None, f"{type(e).__name__}: {e}"
    return dict(messages=messages, tool_calls=log, end=end, n_tool_calls=tool_calls, cut_turns=cut_turns,
                tokens=tokens, cut_at_cap=end == "cut_at_cap", outcome=outcome, error=err,
                seconds=round(time.time() - t0, 3))
