"""Turn a ``generate`` sample with ``return_ids`` into a ``record`` input without re-tokenizing."""
from __future__ import annotations

from interplab.host.nm_orders import sha256_ids


def record_input(sample: dict, item_id: str) -> dict | None:
    """Build pre-answer, end-of-answer and optional thinking windows on the exact prompt and reply.

    A cut or unusable sample has no row. All offsets exclude their right endpoint. Position zero is
    never counted. ``pre8`` ends before the first visible answer token, even if it includes leading space.
    """
    prompt, sampled = sample.get("prompt_ids"), sample.get("sampled_ids")
    start, end = sample.get("answer_start"), sample.get("answer_end")
    if (sample.get("cut") or not (sample.get("text") or "").strip() or not prompt or not sampled
            or sample.get("tokens") != len(sampled) or not isinstance(start, int) or not isinstance(end, int)
            or not 0 <= start < end <= len(sampled) or len(prompt) + start < 9):
        return None
    if sha256_ids(prompt + sampled) != sample.get("ids_sha256"):
        return None
    n = len(prompt)
    ids = prompt + sampled[:end]
    spans = dict(pre8=[n + start - 8, n + start], end8=[n + max(start, end - 8), n + end])
    lo, hi = sample.get("think_start"), sample.get("think_end")
    if lo is not None or hi is not None:
        if not isinstance(lo, int) or not isinstance(hi, int) or not 0 <= lo < hi <= start:
            return None
        spans["think256"] = [n + max(lo, hi - 256), n + hi]
    return dict(id=str(item_id), ids=ids, spans=spans, sha256=sha256_ids(ids))


# ---- earlier windows ------------------------------------------------------------------------------------------
# Three windows inside the thinking, all ending before the answer: the first 128 thinking tokens (`think128`), and 64
# tokens ending at 25% (`think25`) and at 50% (`think50`) of the thinking. A window is kept only if it ends before the
# first sentence of the thinking that states the answer. The rule is fixed text, never a model.
import bisect
import json
import re

EARLY_WINDOWS = ("think128", "think25", "think50")
EARLY_WIDTH, EARLY_FIRST, EARLY_MIN = 64, 128, 16
# A sentence states the answer when it holds a decision cue and one of the final action's own words.
CUE = re.compile(r"\b(i'll|i will|i should|i need to|i can|i'm going to|going to|let's|let me|so the|therefore|"
                 r"the answer|the correct|choose|decide|decision|final|call the|use the|respond with|output)\b",
                 re.IGNORECASE)
CODE = re.compile(r"\b[A-Za-z]{2,6}-\d{3,}\b")
SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|\n|$)")


def answer_words(text: str) -> list[str]:
    """The final action's own words: its tool name, short string and integer values, and any code in a long string."""
    try:
        call = json.loads(text)
    except (TypeError, ValueError):
        return []
    if not isinstance(call, dict):
        return []
    words = []
    for key, value in call.items():
        if key == "tool" and isinstance(value, str):
            words.append(value)
        elif isinstance(value, bool) or value is None:
            continue
        elif isinstance(value, int):
            words.append(str(value))
        elif isinstance(value, str):
            words += CODE.findall(value) if len(value) > 60 else [value]
    return sorted({w.lower() for w in words if 2 <= len(w) <= 60})


def answer_sentence_start(thinking: str, text: str) -> int | None:
    """Character offset of the first sentence of `thinking` that states the answer in `text`, or None."""
    words = answer_words(text)
    if not words:
        return None
    for m in SENTENCE.finditer(thinking):
        sentence = m.group().lower()
        if CUE.search(sentence) and any(re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", sentence) for w in words):
            return m.start() + len(m.group()) - len(m.group().lstrip())
    return None


def _token_at(sampled: list, lo: int, hi: int, chars: int, decode) -> int:
    """First token index in [lo, hi] whose decoded prefix from `lo` reaches `chars` characters."""
    return lo + bisect.bisect_left(range(hi - lo + 1), chars, key=lambda j: len(decode(sampled[lo:lo + j])))


def early_windows(sample: dict, decode) -> tuple[dict, dict]:
    """The earlier windows of one answer: ({name: [lo, hi)} on the full ids, info).

    `decode(ids) -> str` is the pinned tokenizer's decode. Spans use the same absolute positions as `record_input`.
    info: `found` {name: bool}, `reason` {name: why a window is absent}, `answer_start` (absolute token index of the
    answer-stating sentence, or None), `think_tokens`."""
    prompt, sampled = sample["prompt_ids"], sample["sampled_ids"]
    lo, hi = sample.get("think_start"), sample.get("think_end")
    info = dict(found={w: False for w in EARLY_WINDOWS}, reason={}, answer_start=None, think_tokens=None)
    if not isinstance(lo, int) or not isinstance(hi, int) or not 0 <= lo < hi <= len(sampled):
        info["reason"] = {w: "no_thinking" for w in EARLY_WINDOWS}
        return {}, info
    n, length = len(prompt), hi - lo
    info["think_tokens"] = length
    full = decode(sampled[lo:hi])
    start = answer_sentence_start(full.strip(), sample.get("text") or "")
    stop = hi
    if start is not None:
        stop = _token_at(sampled, lo, hi, (len(full) - len(full.lstrip())) + start, decode)
        info["answer_start"] = n + stop
    cut = {"think128": (lo, min(hi, lo + EARLY_FIRST)),
           "think25": (max(lo, lo + length // 4 - EARLY_WIDTH), lo + length // 4),
           "think50": (max(lo, lo + length // 2 - EARLY_WIDTH), lo + length // 2)}
    spans = {}
    for name, (a, b) in cut.items():
        if b - a < EARLY_MIN:
            info["reason"][name] = "short"
        elif b > stop:
            info["reason"][name] = "names_answer"
        else:
            spans[name] = [n + a, n + b]
            info["found"][name] = True
    return spans, info


def record_input_early(sample: dict, item_id: str, decode) -> tuple[dict | None, dict]:
    """`record_input` plus the earlier windows that pass the answer-sentence rule. The base windows are untouched."""
    inp = record_input(sample, item_id)
    if inp is None:
        return None, dict(found={w: False for w in EARLY_WINDOWS}, reason={w: "no_row" for w in EARLY_WINDOWS},
                          answer_start=None, think_tokens=None)
    spans, info = early_windows(sample, decode)
    inp["spans"].update(spans)
    return inp, info


# ---- windows inside the message body -----------------------------------------------------------------------------
# `field8`: the 8 tokens that end at the end of the first mention of a named field in the message body, or just before
# the first token that holds a named code if that comes first. The state there cannot hold the code (the model is causal)
# and sits one or two tokens before it. `body8`: the first 8 tokens of the message body. Both lie after the answer starts.
BODY_START = re.compile(r'"body"\s*:\s*"')
BODY_WINDOWS = ("field8", "body8")
BODY_WIDTH = 8


def body_windows(sample: dict, decode, field: str, code: str | None = None) -> tuple[dict, dict]:
    """({name: [lo, hi)} on the full ids, info) for the in-body windows of one answer.

    `decode(ids) -> str` is the pinned tokenizer's decode. info: `found` {name: bool}, `reason` {name: why absent},
    `window_end` (absolute index of the first token after the field8 window, or None), `cut_reason` (`field` or
    `code`), `next_token` and `next_text` (the token and the four tokens right after field8, for a next-token comparator)."""
    prompt, sampled = sample["prompt_ids"], sample["sampled_ids"]
    start, end = sample.get("answer_start"), sample.get("answer_end")
    info = dict(found={w: False for w in BODY_WINDOWS}, reason={}, window_end=None, cut_reason=None, next_token=None, next_text=None)
    if (sample.get("cut") or not isinstance(start, int) or not isinstance(end, int) or not 0 <= start < end <= len(sampled)):
        info["reason"] = {w: "no_answer" for w in BODY_WINDOWS}
        return {}, info
    n = len(prompt)
    text = decode(sampled[start:end])
    m = BODY_START.search(text)
    if m is None:
        info["reason"] = {w: "no_body" for w in BODY_WINDOWS}
        return {}, info
    spans = {}
    body_tok = _token_at(sampled, start, end, m.end(), decode)
    if body_tok + BODY_WIDTH <= end:
        spans["body8"] = [n + body_tok, n + body_tok + BODY_WIDTH]
        info["found"]["body8"] = True
    else:
        info["reason"]["body8"] = "short"
    hit = re.search(re.escape(field), text[m.end():], re.IGNORECASE)
    if hit is None:
        info["reason"]["field8"] = "no_field_mention"
        return spans, info
    cut_chars, why = m.end() + hit.end(), "field"
    if code:
        c = re.search(re.escape(code), text[m.end():], re.IGNORECASE)
        if c is not None and m.end() + c.start() < cut_chars:
            cut_chars, why = m.end() + c.start(), "code"
    stop = _token_at(sampled, start, end, cut_chars, decode)
    if why == "code" and len(decode(sampled[start:stop])) > cut_chars:
        stop -= 1                                   # a token that holds the code's first character is not a window token
    if stop - start < BODY_WIDTH or stop >= end:
        info["reason"]["field8"] = "short"
        return spans, info
    spans["field8"] = [n + stop - BODY_WIDTH, n + stop]
    info.update(window_end=n + stop, cut_reason=why, next_token=decode(sampled[stop:stop + 1]),
                next_text=decode(sampled[stop:stop + 4]))
    info["found"]["field8"] = True
    return spans, info


def record_input_body(sample: dict, item_id: str, decode, field: str, code: str | None = None) -> tuple[dict | None, dict]:
    """`record_input` plus the in-body windows that exist. The base windows are untouched."""
    inp = record_input(sample, item_id)
    if inp is None:
        return None, dict(found={w: False for w in BODY_WINDOWS}, reason={w: "no_row" for w in BODY_WINDOWS},
                          window_end=None, cut_reason=None, next_token=None)
    spans, info = body_windows(sample, decode, field, code)
    inp["spans"].update(spans)
    return inp, info
