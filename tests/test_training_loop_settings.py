"""The training loop takes any model you name: what goes with a model is a setting with a default. Checked on two families made here (a tiny Llama and a tiny Gemma 2) and on
the tiny Qwen3 test model: the defaults are what the loop always used, a setting replaces each, and a family it would learn from wrongly is refused."""
import json
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from interplab.host import lora_tools as T          # noqa: E402
from interplab.host import points_job as PJ          # noqa: E402
from interplab.host.points_loop import PointsLoop          # noqa: E402
from interplab.smoke.common import TINY          # noqa: E402

LLAMA_CHAT = ("{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n{{ m['content'] }}<|eot_id|>{% endfor %}"
              "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}")
ASK = [dict(role="user", content="Say yes.")]


def settings(repo=TINY["repo"], rev=TINY["rev"], base={}, lora={}, **more):
    return dict(base=dict(repo=repo, rev=rev, **base), lora=dict(r=4, alpha=4, targets=["q_proj", "v_proj"], **lora), tracks=[dict(name="a"), dict(name="b")], seed=1, lr=1e-2,
                weight_decay=0.1, micro_tokens=4096, logp_chunk=64, kl_coef=0.01, max_grad_norm=1.0, warmup_steps=1, **more)


@pytest.fixture(scope="module")
def qwen():
    try:
        return T.load_tokenizer(settings())
    except OSError:
        pytest.skip("the tiny test model is not on this computer")


def other_family(qwen, folder, kind):
    """A tiny model of another family with random weights and a chat format of its own, saved as a folder that is named in the settings like any model."""
    import copy
    tok = copy.deepcopy(qwen)
    tok.add_special_tokens(dict(additional_special_tokens=["<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]))
    tok.chat_template = LLAMA_CHAT
    tok.save_pretrained(folder)
    size = dict(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=8)
    torch.manual_seed(0)
    model = (transformers.LlamaForCausalLM(transformers.LlamaConfig(**size)) if kind == "llama" else
             transformers.Gemma2ForCausalLM(transformers.Gemma2Config(**size, final_logit_softcapping=0.5)))
    model.save_pretrained(folder)
    return str(folder)


def test_the_defaults_are_what_the_loop_always_used(qwen):
    C, end = settings(), qwen.convert_tokens_to_ids("<|im_end|>")
    assert T.turn_end_of(qwen, C) == ("<|im_end|>", end) and T.stop_ids_of(qwen, C) == sorted({end, qwen.eos_token_id, qwen.pad_token_id})
    assert T.chat_text(C, qwen, ASK) == qwen.apply_chat_template(ASK, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert (T.dtype_of(C), T.dtype_of(C, "cpu")) == ("bf16", "fp32")


def test_the_loop_ends_a_reply_with_the_turns_end_and_not_with_the_padding(qwen):
    loop = PointsLoop(dict(settings(), steps_max=1), types.SimpleNamespace(tok=qwen), None, 0.0)
    assert loop.end_id == qwen.convert_tokens_to_ids("<|im_end|>") != loop.stops[0]


def test_each_of_a_models_choices_can_be_set(qwen):
    C = settings(base=dict(dtype="fp16", turn_end="<|endoftext|>", template=dict(enable_thinking=True)))
    assert T.dtype_of(C) == "fp16" and T.turn_end_of(qwen, C)[0] == "<|endoftext|>"
    assert T.chat_text(C, qwen, ASK) == qwen.apply_chat_template(ASK, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    with pytest.raises(ValueError, match="not one token"):
        T.turn_end_of(qwen, settings(base=dict(turn_end="no such token")))
    with pytest.raises(ValueError, match="base.dtype"):
        T.dtype_of(settings(base=dict(dtype="int3")))


def test_the_engine_gets_the_settings(monkeypatch):
    got = {}
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=lambda **k: got.update(k)))
    V = dict(max_loras=2, gpu_memory_utilization=0.5, max_model_len=64, max_num_seqs=4, enforce_eager=True)
    T.VLLMBackend(settings(vllm=V), 1)
    assert got["dtype"] == "bfloat16" and got["enable_prefix_caching"] is True and got["model"] == TINY["repo"]
    T.VLLMBackend(settings(base=dict(dtype="fp16"), vllm=dict(V, more=dict(tensor_parallel_size=2, enable_prefix_caching=False))), 1)
    assert got["dtype"] == "float16" and got["tensor_parallel_size"] == 2 and got["enable_prefix_caching"] is False


def test_the_spare_minutes_can_be_set(monkeypatch):
    now = __import__("time").time()
    monkeypatch.setenv("JOB_DEADLINE_UNIX", str(now + 600))
    assert round(PJ.minutes_left(dict(wall_minutes=60), now)) == 4 and round(PJ.minutes_left(dict(wall_minutes=60, spare_minutes=1), now)) == 9


def test_another_family_learns_and_ends_its_replies_its_own_way(qwen, tmp_path, monkeypatch):
    pytest.importorskip("peft")
    from interplab.host.lora_learner import Learner
    monkeypatch.setattr(T, "OUT", str(tmp_path))
    C = settings(other_family(qwen, tmp_path / "llama", "llama"), None)
    tok = T.load_tokenizer(C)
    writer, end = PJ.Writer(C, tok, None), tok.convert_tokens_to_ids("<|eot_id|>")
    assert T.turn_end_of(tok, C) == ("<|eot_id|>", end) and writer.end == end and end in writer.stops
    assert T.choices(C, tok, "cpu")["turn_end"] == "<|eot_id|>"
    L, prompt = Learner(C, tok, "cpu"), writer.ids(ASK)
    good, bad = (dict(prompt=prompt, ids=tok(word, add_special_tokens=False).input_ids + [end]) for word in ("yes", "no"))

    def liking():
        L.pm.set_adapter(L.inner["a"])
        with torch.no_grad():
            a, b = (float(T.completion_logps(L.pm, [(r["prompt"], r["ids"])], tok.pad_token_id, "cpu", 64, grad=False).sum()) for r in (good, bad))
        return a - b
    before = liking()
    for _ in range(3):
        L.update("a", [good, bad], [1.0, -1.0])
    assert liking() > before


def test_the_learners_choices_can_be_set(qwen, tmp_path, monkeypatch):
    pytest.importorskip("peft")
    from interplab.host.lora_learner import Learner
    monkeypatch.setattr(T, "OUT", str(tmp_path))
    first = Learner(settings(), qwen, "cpu")
    opt = first.opt["a"]
    assert type(opt) is torch.optim.AdamW and {k: opt.defaults[k] for k in ("lr", "betas", "eps", "weight_decay")} == dict(lr=1e-2, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.1)
    second = Learner(settings(lora=dict(dropout=0.1, file_dtype="bf16"), optimizer=dict(name="SGD", momentum=0.5)), qwen, "cpu")
    assert type(second.opt["a"]) is torch.optim.SGD and second.opt["a"].defaults["momentum"] == 0.5
    assert second.pm.peft_config["a"].lora_dropout == 0.1 and second.file_dtype == "bf16"


def test_a_family_that_changes_its_scores_at_the_end_is_refused(qwen, tmp_path, monkeypatch):
    pytest.importorskip("peft")
    from interplab.host.lora_learner import Learner
    monkeypatch.setattr(T, "OUT", str(tmp_path))
    C = settings(other_family(qwen, tmp_path / "gemma", "gemma"), None, base=dict(attention="eager"))
    with pytest.raises(RuntimeError, match="not supported"):
        Learner(C, T.load_tokenizer(C), "cpu")


def test_a_replys_text_ends_before_the_models_own_end_token(qwen, tmp_path):
    from interplab.host import nm_exp_agent as AG
    folder = other_family(qwen, tmp_path / "llama", "llama")
    tok = transformers.AutoTokenizer.from_pretrained(folder)
    tok.eos_token = "<|eot_id|>"
    policy = AG.HFPolicy.__new__(AG.HFPolicy)
    policy.tok, policy.model = tok, None
    new = tok("yes, done", add_special_tokens=False).input_ids + [tok.eos_token_id]
    assert policy._decode_reply(None, new, 50, False)["text"] == "yes, done"


def test_the_guides_settings_are_a_full_set_and_name_only_what_the_loop_reads(tmp_path, monkeypatch):
    """docs/TRAINING.md's settings, on the tiny model: the engine's trial and a step run, with no `answers`, `top_k` or `pause_s` given."""
    pytest.importorskip("peft")
    guide = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "TRAINING.md"), encoding="utf-8").read()
    C = json.loads(guide.split("```json")[1].split("```")[0])
    assert "answers" not in C["sampling"] and "top_k" not in C["sampling"]["jobs"]
    C["base"] = dict(repo=TINY["repo"], rev=TINY["rev"])
    C["sampling"]["jobs"]["max_tokens"] = 8
    monkeypatch.setattr(T, "OUT", str(tmp_path))
    tok = T.load_tokenizer(C)
    from interplab.host.lora_learner import Learner
    learner = Learner(C, tok, "cpu")
    writer = PJ.Writer(C, tok, T.HFBackend(learner.pm, tok, dict(hf_gen_batch=8), "cpu"))
    PJ.try_engine(C, writer, learner)
    row = dict(prompt=writer.ids([dict(role="user", content="Say one.")]), ids=[5, 6, 7])
    assert learner.update("short", [dict(row, mask=[1, 1, 1])] * 2, [1.0, -1.0])["live"] == 2
