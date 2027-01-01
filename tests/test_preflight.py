"""The two checks before a study starts on a backend (interplab/exp/preflight.py): can it ever run there, and is it ready
right now? The Mac is a fake one, so these tests need no Mac, no MLX and no network."""
import json
import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

from interplab.exp import mlx_engine as E
from interplab.exp import preflight as P
from interplab.exp.spec import load_spec, parse, read_doc

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(KIT, "studies", "mac_demo", "study.json")
GIB = P.GIB
# The numbers of Qwen/Qwen3-32B-MLX-4bit's config.json, and the bytes of its weights from the Hub's file listing.
QWEN_32B = dict(model_type="qwen3", num_hidden_layers=64, num_attention_heads=64, num_key_value_heads=8, head_dim=128,
                hidden_size=5120, max_position_embeddings=40960, quantization=dict(group_size=128, bits=4))
WEIGHTS_32B = 5363162698 + 5342645855 + 5368472294 + 1331774591
# The layout of Apple's vm_stat (its source prints every row as "%-30s %16llu."), with 16 KiB pages.
VM_STAT = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n" + "".join("%-30s %16d.\n" % row for row in (
    ("Pages free:", 400000), ("Pages active:", 700000), ("Pages wired down:", 200000), ("Pages purgeable:", 30000),
    ('"Translation faults":', 99), ("File-backed pages:", 500000), ("Anonymous pages:", 630000),
    ("Pages stored in compressor:", 90000), ("Pages occupied by compressor:", 40000)))


def spec(**run):
    d = read_doc(DEMO)
    d["generation"]["max_model_len"] = run.pop("max_model_len", 16384)
    d["models"]["run"].update(run)
    s, bad = parse(d)
    assert not bad, bad
    return s


@pytest.fixture
def mac(tmp_path, monkeypatch):
    """A 36 GB Mac that is ready for the 32B model. A test changes one thing in ``here``, ``have`` or ``model``."""
    monkeypatch.delenv("INTERPLAB_TEST", raising=False)
    fake = SimpleNamespace(
        here=dict(apple_silicon=True, chip="Apple M3 Pro", os="macOS 26.1", memory_gb=36.0, free_memory=28 * GIB, gpu_limit=27 * GIB,
                  on_battery=False),
        have={"mlx": "0.33.0", "mlx-lm": "0.32.2", "transformers": "5.22.1"},
        model=dict(config=dict(QWEN_32B), generation=None, chat="{% if enable_thinking %}", weight_bytes=WEIGHTS_32B, to_download=0,
                   unsure=[]))
    monkeypatch.setattr(P, "machine", lambda: fake.here)
    monkeypatch.setattr(P, "packages", lambda: fake.have)
    monkeypatch.setattr(P, "model_files", lambda pin: fake.model)
    monkeypatch.setattr(P, "disk_free", lambda: 162 * 10 ** 9)
    monkeypatch.setattr(E, "LOCK_PATH", str(tmp_path / "gpu.lock"))
    return fake


def test_a_mac_that_is_ready(mac):
    c = P.check(spec())
    assert c["can_ever"] == [] and c["right_now"] == [] and P.problems(spec()) == []
    text = P.render(c, "local")
    assert "ever run this study? yes" in text and "ready right now? yes" in text
    # 16.2 GiB of weights + 16,384 tokens x 256 KiB + 1.5 GiB
    assert "memory: about 21.7 GiB = weights 16.2 GiB + context of 16384 tokens 4.0 GiB + 1.5 GiB to work in" in text
    assert "sampling: top_k 20, top_p 0.95, stop tokens [151643, 151645], from the engine's defaults for this kind of model)" in text


@pytest.mark.parametrize("where, change, says", [
    ("here", dict(apple_silicon=False, os="Linux"), "needs a Mac with Apple silicon and an arm64 Python"),
    ("here", dict(gpu_limit=None), "no Metal GPU"),
    ("config", dict(quantization=dict(bits=8)), "the spec says 4bit, but the files of"),
    ("config", dict(quantization=None, quantization_config=dict(quant_method="awq")), "are quantized for another engine"),
    ("config", dict(quantization=None, dtype="bfloat16"), "are bf16"),
    ("config", dict(model_type="llama"), "no defaults for model type 'llama'"),
    ("model", dict(generation=dict(eos_token_id=1, repetition_penalty=1.1)), "['repetition_penalty'], which this engine does not apply"),
    ("model", dict(generation=dict(top_k=20), config=dict(QWEN_32B, eos_token_id=None)), "names a stop token"),
    ("config", dict(model_file="model.py"), "needs Python code from its own repository"),
    ("config", dict(max_position_embeddings=8192), "over the model's own limit of 8192 tokens"),
    ("model", dict(chat=""), "has no chat template"),
    ("model", dict(chat="{{ messages }}"), "enable_thinking is set, but the model's chat template has no such switch"),
    ("here", dict(gpu_limit=10 * GIB), "take a smaller model"),
])
def test_what_this_backend_can_never_run(mac, where, change, says):
    (mac.model["config"] if where == "config" else getattr(mac, where)).update(change)
    c = P.check(spec())
    assert len(c["can_ever"]) == 1 and says in c["can_ever"][0], c
    assert c["right_now"] == []                                        # the two answers stay apart


def test_a_context_that_does_not_fit_names_the_largest_that_does(mac):
    [problem] = P.check(spec(max_model_len=40960))["can_ever"]
    fits = int(problem.split("max_model_len to ")[1].split()[0])
    assert 38000 < fits < 40960 and P.check(spec(max_model_len=fits))["can_ever"] == []
    assert P.check(spec(max_model_len=fits + 1))["can_ever"]


@pytest.mark.parametrize("where, change, says", [
    ("have", {"mlx": None}, 'not installed: mlx. Run: uv pip install "mlx=='),
    ("here", dict(free_memory=12 * GIB), "not enough free memory: it needs about 21.7 GiB, and 12.0 GiB is free"),
    ("model", dict(to_download=160 * 10 ** 9), "not enough disk: 160.0 GB to download plus 3 GB to spare, and 162.0 GB is free"),
])
def test_what_is_missing_right_now(mac, where, change, says):
    getattr(mac, where).update(change)
    c = P.check(spec())
    assert c["can_ever"] == [] and len(c["right_now"]) == 1 and says in c["right_now"][0], c


def test_low_memory_can_be_allowed_and_a_model_over_the_gpu_limit_cannot(mac, monkeypatch):
    mac.here["free_memory"] = 12 * GIB
    assert "--allow-low-memory" in P.check(spec())["right_now"][0]
    monkeypatch.setenv("INTERPLAB_ALLOW_LOW_MEMORY", "1")                 # what the option sets
    c = P.check(spec())
    assert c["right_now"] == [] and any("memory: about 21.7 GiB" in f for f in c["facts"])
    assert P.check(spec(max_model_len=40960))["can_ever"]


def test_an_answer_that_rests_on_something_unchecked_is_not_a_yes(mac):
    mac.have["mlx"] = mac.here["gpu_limit"] = None                        # MLX is what tells how much memory the GPU may use
    c = P.check(spec())
    assert c["can_ever"] is None and "not installed: mlx" in c["right_now"][0]
    assert "ever run this study? not checked" in P.render(c, "local")
    mac.model["config"]["quantization"] = dict(bits=8)                    # what is wrong for sure is still said
    assert "the spec says 4bit" in P.check(spec())["can_ever"][0]


def test_files_the_hub_could_not_be_asked_about(mac):
    mac.model["unsure"] = ["generation_config.json", "chat_template.jinja"]
    c = P.check(spec())
    assert c["can_ever"] == c["right_now"] == [] and any("whether the repository has a generation_config.json" in f for f in c["facts"])
    mac.model["chat"] = ""
    c = P.check(spec())
    assert c["can_ever"] == [] and "check again with a network connection" in c["right_now"][0]


def test_a_run_on_battery_is_a_note(mac):
    mac.here["on_battery"] = True
    c = P.check(spec())
    assert c["can_ever"] == c["right_now"] == [] and any("Plug it in" in f for f in c["facts"])


def test_mlx_lms_own_lookup_decides_which_models_load(monkeypatch):
    def classes(config):
        raise ValueError(f"Model type {config['model_type']} not supported.")
    monkeypatch.setitem(sys.modules, "mlx_lm", ModuleType("mlx_lm"))
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", SimpleNamespace(_get_classes=classes))
    assert E.unsupported(dict(model_type="foo")) == "mlx-lm cannot load it: Model type foo not supported."
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", None)                # not installed
    assert E.unsupported(dict(model_type="foo")) is None


def test_the_installed_mlx_lm_knows_qwen3_and_not_a_made_up_model():
    pytest.importorskip("mlx_lm")
    assert E.unsupported(dict(model_type="qwen3")) is None and E.unsupported(dict(model_type="qwen3_moe")) is None
    assert "foo_bar not supported" in E.unsupported(dict(model_type="foo_bar"))


def test_a_busy_gpu_an_unwritable_lock_and_a_hub_without_an_answer(mac, tmp_path, monkeypatch):
    other = E.GpuLock()
    assert other.take("process 7, study long_one") is None
    assert "study long_one" in P.check(spec())["right_now"][0]
    other.release()
    monkeypatch.setattr(E, "LOCK_PATH", str(tmp_path / "gpu.lock" / "below_a_file"))
    assert "cannot write the lock file" in P.check(spec())["right_now"][0]
    monkeypatch.setattr(E, "LOCK_PATH", str(tmp_path / "other.lock"))

    def offline(pin):
        raise ConnectionError("no network")
    monkeypatch.setattr(P, "model_files", offline)
    c = P.check(spec())
    assert c["can_ever"] is None and "gave no file list: ConnectionError: no network" in c["right_now"][0]


def test_a_revision_the_hub_does_not_have_is_not_a_matter_of_waiting(mac, monkeypatch):
    class RevisionNotFoundError(Exception):
        """Named as the Hub library names it."""

    def gone(pin):
        raise RevisionNotFoundError("404")
    monkeypatch.setattr(P, "model_files", gone)
    c = P.check(spec())
    assert c["right_now"] == [] and "has no public Qwen/Qwen3-0.6B-MLX-4bit@173234aa840d" in c["can_ever"][0]


def test_a_rehearsal_needs_the_tiny_model_and_no_mac(mac, monkeypatch):
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    mac.here.update(apple_silicon=False, gpu_limit=None, free_memory=1)
    monkeypatch.setattr(E, "local_snapshot", lambda pin: "/tiny")
    assert P.problems(spec()) == []
    monkeypatch.setattr(E, "local_snapshot", lambda pin: None)
    assert "--fetch-tiny" in P.check(spec())["right_now"][0]


def test_memory_that_cannot_be_read_is_a_note_not_a_refusal(mac):
    mac.here["free_memory"] = None
    c = P.check(spec())
    assert c["right_now"] == [] and any("free now not known" in f for f in c["facts"])


def test_another_backend_is_refused_without_a_second_answer(mac):
    c = P.check(spec(), "lambda")
    assert c["right_now"] is None and "Is it ready right now? not checked" in P.render(c, "lambda")
    assert [p.rule for p in P.problems(spec(), "pool-local")] == ["can_ever_run"]


def test_a_cloud_study_shows_the_gates_of_a_paid_launch(monkeypatch):
    from interplab.exp import cli
    monkeypatch.delenv("LAMBDA_CLOUD_API", raising=False)
    monkeypatch.setattr(cli, "ledger_problem", lambda spec, backend: "no reservation")
    cloud = load_spec(os.path.join(KIT, "studies", "length_demo", "study.json"))
    c = P.check(cloud, "lambda")
    assert c["can_ever"] is None and c["right_now"][0] == "no reservation" and "LAMBDA_CLOUD_API is not set" in c["right_now"][1]
    assert P.problems(cloud, "lambda") == []                            # `run` has its own gates for these
    here = P.render(P.check(cloud, "local"), "local")                     # torch on this machine: no claim is made
    assert here.count("not checked") == 2 and "yes" not in here


def test_interactive_mode_which_skips_the_rules_still_needs_a_context_length(mac):
    import dataclasses
    for generation in (None, dataclasses.replace(spec().generation, max_model_len=None)):
        [p] = P.problems(dataclasses.replace(spec(), generation=generation))
        assert p.rule == "can_ever_run" and "generation.max_model_len is not set" in p.message


# ------------------------------------------------------------------------------------------------ reading the machine
def test_the_facts_of_a_mac(monkeypatch):
    said = {"hw.memsize": str(36 * GIB), "machdep.cpu.brand_string": "Apple M3 Pro", "/usr/bin/vm_stat": VM_STAT,
            "batt": "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t80%; charging"}
    monkeypatch.setattr(P, "_output", lambda *cmd: said[cmd[-1]])
    monkeypatch.setattr(P.sys, "platform", "darwin")
    monkeypatch.setattr(P.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(P.platform, "mac_ver", lambda: ("26.1", ("", "", ""), "arm64"))
    m = P.machine()
    assert m["apple_silicon"] and m["chip"] == "Apple M3 Pro" and m["os"] == "macOS 26.1" and m["memory_gb"] == 36
    assert m["free_memory"] == 36 * GIB - (630000 - 30000 + 200000 + 40000) * 16384 and not m["on_battery"]
    said.update({"/usr/bin/vm_stat": "something new", "batt": "Now drawing from 'Battery Power'\n"})
    assert P.machine()["free_memory"] is None and P.machine()["on_battery"]
    monkeypatch.setattr(P, "_output", lambda *cmd: None)                  # a sandbox that blocks these programs
    m = P.machine()
    assert m["free_memory"] is None and m["chip"] == "arm64" and m["memory_gb"] > 0 and not m["on_battery"]


# ------------------------------------------------------------------------------------------------ the model's files
PIN = dict(repo="org/model", revision="c" * 40)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """An empty Hugging Face cache; ``put(name, content)`` adds a file to the pinned snapshot."""
    pytest.importorskip("huggingface_hub")
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    folder = tmp_path / "models--org--model" / "snapshots" / PIN["revision"]
    folder.mkdir(parents=True)

    def put(name, content="{}"):
        (folder / name).write_text(content if isinstance(content, str) else json.dumps(content))
    put.folder = folder
    return put


class Hub:
    """A stand-in for the Hub: ``files`` {name: content}, or None for no network. ``asked`` lists what was requested."""

    def __init__(self, monkeypatch, cache, files):
        import huggingface_hub as H
        self.files, self.cache, self.asked = files, cache, []
        monkeypatch.setattr(H, "HfApi", lambda: self)
        monkeypatch.setattr(H, "hf_hub_download", self.fetch)

    def model_info(self, repo, revision, token, files_metadata=False, timeout=None):
        self.asked.append("list")
        assert (repo, revision, token) == (PIN["repo"], PIN["revision"], False)
        if self.files is None:
            raise ConnectionError("no network")
        return SimpleNamespace(siblings=[SimpleNamespace(rfilename=k, size=len(v)) for k, v in self.files.items()])

    def fetch(self, repo, name, revision, token):
        assert (repo, revision, token) == (PIN["repo"], PIN["revision"], False)
        self.asked.append(name)
        if name not in self.files:             # the library keeps a mark for it in the cache
            mark = self.cache.folder.parent.parent / ".no_exist" / revision / name
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.touch()
            raise FileNotFoundError(name)
        self.cache(name, self.files[name])
        return str(self.cache.folder / name)


def test_a_snapshot_with_only_weights_tokenizer_and_config_is_enough(cache, monkeypatch):
    """Fetched with allow_patterns, so without the README: the Hub library itself calls such a snapshot incomplete."""
    hub = Hub(monkeypatch, cache, None)
    cache("config.json", QWEN_32B)
    cache("tokenizer.json")
    assert E.local_snapshot(PIN) is None and E.missing_files(cache.folder) == ["model.safetensors", "tokenizer_config.json"]
    cache("tokenizer_config.json", dict(chat_template="{{ messages }}"))
    cache("model.safetensors", "12345")
    assert E.local_snapshot(PIN) == str(cache.folder)
    m = P.model_files(PIN)
    assert m["to_download"] == 0 and m["weight_bytes"] == 5 and m["chat"] == "{{ messages }}" and m["generation"] is None
    assert m["config"]["num_hidden_layers"] == 64 and m["unsure"] == list(P.OPTIONAL) and hub.asked == ["list"]


def test_the_hub_is_asked_once_about_files_a_repository_may_lack(cache, monkeypatch):
    """A local copy without generation_config.json would otherwise sample with the engine's defaults, and nobody would know."""
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        cache(name)
    hub = Hub(monkeypatch, cache, {"generation_config.json": '{"top_k": 40, "eos_token_id": 7}'})
    for _ in range(2):
        m = P.model_files(PIN)
        assert m["generation"]["top_k"] == 40 and m["unsure"] == []
        assert hub.asked == ["list", "generation_config.json", "chat_template.jinja"]      # the second time, the cache knows


def test_a_snapshot_with_a_shard_missing_is_not(cache):
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model-00001-of-00002.safetensors"):
        cache(name)
    assert E.missing_files(cache.folder) == ["model.safetensors.index.json"]
    cache("model.safetensors.index.json", dict(weight_map=dict(a="model-00001-of-00002.safetensors", b="model-00002-of-00002.safetensors")))
    os.symlink(cache.folder / "gone", cache.folder / "model-00002-of-00002.safetensors")      # the cache's link to nothing
    assert E.missing_files(cache.folder) == ["model-00002-of-00002.safetensors"] and E.local_snapshot(PIN) is None


def test_a_model_that_is_not_here_is_judged_by_its_listing_and_config_alone(cache, monkeypatch):
    cache("tokenizer.json", "x" * 30)                                     # an earlier download got this far
    config = json.dumps(QWEN_32B)
    hub = Hub(monkeypatch, cache, {"config.json": config, "tokenizer.json": "x" * 30, "tokenizer_config.json": "{}",
                                   "model.safetensors": "w" * 1000, "README.md": "r" * 500, "run.py": "pass"})
    m = P.model_files(PIN)
    assert hub.asked == ["list", "config.json", "tokenizer_config.json"] and m["unsure"] == []      # no weights
    assert m["to_download"] == len(config) + 2 + 1000 and m["weight_bytes"] == 1000 and not m["chat"]      # never the README or a .py
