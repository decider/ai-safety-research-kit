"""An opt-in HF generation sample can be replayed without retokenizing a lossy string."""
from types import SimpleNamespace

import pytest

from interplab.exp.analysis.decision_windows import record_input
from interplab.exp.ops import OPS
from interplab.host import nm_exp_ops as ops

torch = pytest.importorskip("torch")

PROMPT = [1] * 12


class Tokenizer:
    eos_token_id = 9
    pad_token_id = 9
    vocab = ["", "prompt", "<think>", "work", "</think>", "\n", " answer", "!", "<|endoftext|>", "<|im_end|>"]

    def __init__(self, prompt):
        self.prompt = prompt

    def apply_chat_template(self, *args, **kw):
        return torch.tensor([self.prompt])

    def decode(self, ids, **kw):
        return "".join(self.vocab[i] for i in ids)


def sample(reply, *, prompt=PROMPT, **override):
    def generate(ids, **kw):
        return torch.cat([ids, torch.tensor([reply])], dim=1)
    model = SimpleNamespace(device="cpu", generate=generate, generation_config=SimpleNamespace(eos_token_id=[8, 9]))
    ctx = SimpleNamespace(tok=Tokenizer(prompt), model=model)
    args = dict(prompts=["task"], max_new_tokens=400, return_ids=True)
    args.update(override)
    result, _ = ops.op_generate(dict(args=args), ctx)
    return result["samples"][0]


def test_ids_and_windows():
    assert "return_ids" in OPS["generate"].accepts
    reply = [2] + [3] * 300 + [4, 5, 5, 6, 7, 5, 9]
    s = sample(reply)
    assert s["sampled_ids"] == reply and s["prompt_ids"] == PROMPT
    assert s["text"] == "answer!" and s["thinking"] == "work" * 300
    assert s["max_new_tokens"] == 400 and not s["cut"]
    assert s["answer_start"] == 304 and s["answer_end"] == 306
    r = record_input(s, "test")
    assert r["ids"] == PROMPT + reply[:-2]
    assert r["id"] == "test" and r["sha256"] == ops._sha256_ids(r["ids"])
    assert r["spans"] == {"think256": [57, 313], "pre8": [308, 316], "end8": [316, 318]}
    s["sampled_ids"][100] = 7
    assert record_input(s, "corrupt") is None


def test_plain_and_template_open():
    r = record_input(sample([5, 6] + [7] * 15 + [8]), "plain")
    assert r["spans"] == {"pre8": [5, 13], "end8": [21, 29]}
    s = sample([3, 4, 5, 6, 9], prompt=PROMPT + [2, 5])
    assert s["thinking"] == "work" and s["text"] == "answer"
    assert record_input(s, "split")["spans"]["think256"] == [14, 15]


def test_no_capture_default_and_unusable_inputs():
    old = sample([2, 3, 4, 5, 6, 9], return_ids=False)
    assert old == dict(prompt=0, sample=0, text="answer", thinking="work", tokens=6, cut=False)
    assert record_input(old, "old") is None
    for reply in ([2, 3, 9], [2, 3, 4, 5, 9], [2, 4, 4, 6], [6, 2, 3, 4], [5, 9]):
        assert record_input(sample(reply), "ambiguous") is None
    assert record_input(sample([3, 9], prompt=PROMPT + [2]), "open") is None
    assert record_input(sample([6, 9], prompt=[1] * 8), "short") is None
    assert record_input(sample([6], max_new_tokens=1), "cut") is None
    assert record_input(sample([6, 9], max_new_tokens=2), "finished") is not None
    assert record_input(sample([6, 8], max_new_tokens=2), "also_finished") is not None


def test_followup_preserves_tool_context_and_omits_unfinished_actions():
    first = sample([2, 3, 4, 5, 6, 9])
    history = PROMPT + first["sampled_ids"] + [1, 7, 1]
    followup = sample([2, 3, 4, 5, 7, 9], prompt=history)
    inp = record_input(followup, "followup")
    lo, hi = inp["spans"]["pre8"]
    assert inp["ids"][:hi] == history + [2, 3, 4, 5]
    assert hi - lo == 8 and inp["ids"][hi:] == [7]
    assert first["text"] == "answer" and followup["text"] == "!"
    for bad in ([3, 4, 6, 9], [2, 3, 4, 4, 6, 9], [2, 6, 9]):
        ambiguous = sample(bad)
        assert ambiguous["text"] == "" and record_input(ambiguous, "bad") is None
