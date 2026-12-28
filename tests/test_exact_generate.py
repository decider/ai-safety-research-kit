"""Exact generation forwards only the checked prefix and returns the new continuation."""

from types import SimpleNamespace

import pytest

from interplab.exp.ops import OPS
from interplab.host import nm_exp_ops as ops

torch = pytest.importorskip("torch")


def args_for(prefix, **overrides):
    return dict(dict(prompt_ids=prefix, prompt_ids_sha256=ops._sha256_ids(prefix), max_new_tokens=4,
                     return_ids=True), **overrides)


class FixedTokenizer:
    eos_token_id = pad_token_id = 9
    model_max_length = 24
    vocabulary = {1: "prompt", 2: "future answer", 3: "new text", 8: "tokenizer-only", 9: "<|im_end|>"}

    def get_vocab(self):
        return {v: k for k, v in self.vocabulary.items()}

    def decode(self, ids, **kwargs):
        return "".join(self.vocabulary[i] for i in ids)

    def apply_chat_template(self, *args, **kwargs):
        pytest.fail("exact prefixes must bypass the chat template")


def fixture_context(generate):
    model = SimpleNamespace(device="cpu", config=SimpleNamespace(max_position_embeddings=16),
                            get_input_embeddings=lambda: SimpleNamespace(num_embeddings=8),
                            generate=generate)
    return SimpleNamespace(model=model, tok=FixedTokenizer())


def test_exact_prefix_omits_reference_answer_from_model_input():
    stored_ids = [1] * 8 + [2, 9]
    prefix = stored_ids[:8]

    def generate(ids, **kwargs):
        assert ids.tolist() == [prefix]
        assert kwargs["attention_mask"].tolist() == [[1] * len(prefix)]
        assert kwargs["max_new_tokens"] == 4
        return torch.cat((ids, torch.tensor([[3, 9]])), dim=1)

    result, _ = ops.op_generate(dict(args=args_for(prefix)), fixture_context(generate))
    assert result["generation_settings"]["eos_token_ids"] == [9]
    assert result["generation_settings"]["top_p"] == .95
    sample = result["samples"][0]
    assert result["n"] == 1 and result["seed"] == 0
    assert sample["prompt_ids"] == prefix
    assert sample["prompt_ids_sha256"] == ops._sha256_ids(prefix)
    assert sample["sampled_ids"] == [3, 9] and sample["text"] == "new text"
    assert sample["ids_sha256"] == ops._sha256_ids(prefix + [3, 9])
    assert (sample["answer_start"], sample["answer_end"]) == (0, 1)
    assert not sample["cut"]


@pytest.mark.parametrize(("prefix", "overrides", "message"), [
    ([], {}, "nonempty"),
    ([1], {"prompt_ids": [True]}, "integers"),
    ([1], {"prompt_ids_sha256": "mismatched"}, "sha256"),
    ([1], {"n": 2}, "singleton"),
    ([1], {"n": 1.0}, "singleton"),
    ([1], {"return_ids": False}, "singleton"),
    ([1], {"prompts": ["also prompt"]}, "singleton"),
    ([1], {"enable_thinking": False}, "singleton"),
    ([1], {"backend": "vllm"}, "singleton"),
    ([1], {"adapter": "base"}, "singleton"),
    ([1], {"sampled_ids": [2]}, "singleton"),
    ([1], {"max_new_tokens": 0}, "context"),
    ([1], {"max_new_tokens": 4.5}, "context"),
    ([1] * 13, {}, "context"),
    ([-1], {}, "vocabulary"),
    ([8], {}, "vocabulary"),
    ([4], {}, "vocabulary"),
])
def test_invalid_exact_requests_fail_before_inference(prefix, overrides, message):
    def generate(*args, **kwargs):
        pytest.fail("invalid prefix reached generation")
    with pytest.raises(ValueError, match=message):
        ops.op_generate(dict(args=args_for(prefix, **overrides)), fixture_context(generate))


def test_changed_model_prefix_is_rejected():
    def generate(ids, **kwargs):
        return torch.tensor([[3] * ids.shape[1] + [9]])
    with pytest.raises(ValueError, match="unexpected exact prefix"):
        ops.op_generate(dict(args=args_for([1] * 8)), fixture_context(generate))


def test_tiny_model_chat_and_exact_prompt_round_trip(tmp_path):
    pytest.importorskip("transformers")
    from interplab.exp.compute import LocalCompute
    from interplab.exp.records import RawStore

    ctx = LocalCompute().ctx(RawStore(str(tmp_path / "raw")))
    if not ctx.tok.chat_template:
        # The tiny tokenizer can lack a template. Supply a deterministic local one for this comparison.
        ctx.tok.chat_template = "{{ messages[0]['content'] }}"
    args = dict(prompts=["Finish the test sentence."], max_new_tokens=4, return_ids=True, temperature=0.6)
    result, _ = ops.op_generate(dict(args=args, seed=13), ctx)
    chat = result["samples"][0]
    exact_args = args_for(chat["prompt_ids"], temperature=0.6)
    result, _ = ops.op_generate(dict(args=exact_args, seed=13), ctx)
    assert result["seed"] == 13
    exact = result["samples"][0]
    assert exact.pop("prompt_ids_sha256") == ops._sha256_ids(chat["prompt_ids"])
    assert exact == chat
    cut_prefix = (chat["prompt_ids"] + chat["sampled_ids"])[:len(chat["prompt_ids"]) + 1]
    result, _ = ops.op_generate(dict(args=args_for(cut_prefix, max_new_tokens=1), seed=13), ctx)
    assert result["samples"][0]["prompt_ids"] == cut_prefix
    assert len(result["samples"][0]["sampled_ids"]) <= 1


def test_exact_arguments_declared_for_units():
    assert {"prompt_ids", "prompt_ids_sha256"} <= set(OPS["generate"].accepts)
    assert "prompts|prompt_ids" in OPS["generate"].requires
