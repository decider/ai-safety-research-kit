"""A study on this Mac's own GPU: the model pin's ``engine`` and ``precision``, the rules, the run and its refusals.

Most tests use a fake runtime, so they need no Mac and no MLX. The last ones use the real MLX on the tiny test model and
are skipped without it: on a Mac they run on the GPU (Metal), on Linux on the processor."""
import hashlib
import importlib
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from interplab.exp import chain, cli
from interplab.exp import mlx_engine as E
from interplab.exp import ops as O
from interplab.exp import preflight as P
from interplab.exp import rules as R
from interplab.exp.experiment import Experiment, load_experiment
from interplab.exp.spec import SpecError, load_spec, locked_doc, parse, read_doc, spec_hash
from interplab.host import nm_exp_agent as AG
from tests.study_copy import copy_study

KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(KIT, "studies", "mac_demo")
QUIET = dict(log=lambda *a: None)
STOP = 9


class FakeTok:
    """One token per character (its code point); ``STOP`` ends a reply."""
    eos_token_id, pad_token_id = STOP, STOP

    def apply_chat_template(self, messages, **kw):
        assert kw["add_generation_prompt"] and kw["tokenize"] and not kw["return_dict"]
        return [ord(c) for c in "".join(f"<{m['role']}>{m['content']}" for m in messages)]

    def decode(self, ids, skip_special_tokens=False):
        return "".join("" if i == STOP else chr(i) for i in ids)


class FakeRuntime:
    """Writes a reply that depends only on the prompt and the seed, or the next of ``replies``."""
    replies, log = None, []          # a reply that is an exception is raised instead

    def __init__(self, folder, top_k, stop_ids):
        self.tok, self.top_k, self.stop_ids = FakeTok(), top_k, {STOP}
        self.resets, self.asked = 0, []
        FakeRuntime.log.append("load")

    def reset(self):
        self.resets += 1

    def sample(self, ids, cap, *, seed, temperature, top_p):
        FakeRuntime.log.append("reply")
        self.asked.append((seed, temperature, top_p))
        if FakeRuntime.replies:
            text = FakeRuntime.replies.pop(0)
            if isinstance(text, Exception):
                raise text
        else:
            n = 40 if "detailed" in self.tok.decode(ids) else 8
            text = (hashlib.sha256(f"{seed} {ids}".encode()).hexdigest() * 2)[:n]
        new = [ord(c) for c in text] + [STOP]
        return new[:cap]

    def settle(self):
        FakeRuntime.log.append("settle")

    def peak_gib(self):
        return 1.25

    def facts(self):
        return dict(device="fake", mlx="0", mlx_lm="0", transformers="0")

    def close(self):
        FakeRuntime.log.append("close")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """The demo study in a folder of its own, test mode on, the fake runtime in place of MLX and a model folder to hash."""
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    monkeypatch.setattr(E, "LOCK_PATH", str(tmp_path / "gpu.lock"))
    monkeypatch.setattr(FakeRuntime, "log", [])
    monkeypatch.setattr(FakeRuntime, "replies", None)
    monkeypatch.setattr(E.MLXEngine, "runtime", FakeRuntime)
    monkeypatch.setattr(P, "packages", lambda: {name: "0" for name in P.PACKAGES})
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(dict(model_type="qwen3", quantization=dict(bits=4, group_size=128))))
    (model / "model.safetensors").write_bytes(b"weights")
    (model / "chat_template.jinja").write_text("{% if enable_thinking %}")
    monkeypatch.setattr(E, "local_snapshot", lambda pin: str(model))
    copy_study(DEMO, tmp_path / "studies" / "mac_demo")
    return str(tmp_path / "studies" / "mac_demo" / "study.json")


def experiment(spec, tmp_path, name="raw"):
    return load_experiment(spec, raw=str(tmp_path / name), **QUIET)


def run(spec, tmp_path, name="raw"):
    from interplab.exp.compute import make_compute
    exp = experiment(spec, tmp_path, name)
    exp.backend = "local"
    return exp, exp.run(make_compute(exp.spec, "local", exp.raw, caller=exp.api_caller()))


def doc(**over):
    return dict(read_doc(os.path.join(DEMO, "study.json")), **over)


def errors(d):
    spec, bad = parse(d)
    return [str(p) for p in bad or R.errors(R.validate(spec))]


def pin(**over):
    return dict(models=dict(run=dict(doc()["models"]["run"], **over)))


# ------------------------------------------------------------------------------------------------ the spec and the rules
def test_the_demo_study_passes_its_checks():
    assert R.validate(load_spec(os.path.join(DEMO, "study.json"))) == []


def test_a_pin_without_an_engine_reads_and_hashes_as_before():
    spec = load_spec(os.path.join(KIT, "studies", "length_demo", "study.json"))
    assert spec.engine is None and spec.to_doc()["models"] == {"run": dict(repo="Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c")}
    assert "models" not in locked_doc(spec)
    assert spec_hash(spec) == "7669249a5b8cd3a7" + spec_hash(spec)[16:]            # the hash this study had before engines


@pytest.mark.parametrize("change, says", [
    (pin(precision=None), "go together"), (pin(engine=None), "go together"), (pin(engine="cuda"), "must be one of ('mlx',)"),
    (pin(precision="3bit"), "must be one of ('4bit'"),
    (dict(kind="gpu"), "rents nothing: set kind to cpu"),
    (dict(ops=[dict(name="r", op="record", args=dict(texts=["a"]))]), "need a cloud GPU"),
    (dict(ops=[dict(name="e", op="agent_episode", args=dict(env="code_sandbox"))]), "supports env=file_workspace"),
    (dict(ops=[dict(name="g", op="generate", args=dict(adapter="twin"))]), "does not support arg 'adapter' on engine 'mlx'"),
    (dict(generation=dict(max_new_tokens=600)), "bound the model's memory"),
    (dict(health=[]), "no early-cancel health check"),
    (dict(seeds={}), "sampling ops need seeds.generation"),
    (dict(models=dict(run=doc()["models"]["run"], judge=doc()["models"]["run"])), "only models.run does"),
    (dict(models=dict(run=dict(repo="Qwen/Qwen3-32B-MLX-4bit", revision="a" * 40))), "cannot load MLX's quantized files"),
])
def test_a_study_the_engine_cannot_run_is_refused_by_validate(change, says):
    found = errors(doc(**change))
    assert any(says in p for p in found), found


def test_without_an_engine_a_cpu_study_still_runs_no_gpu_op():
    assert any("cannot run GPU ops" in p for p in errors(doc(models=dict(run=dict(repo="Qwen/Qwen3-0.6B", revision="a" * 40)))))


def test_the_engine_has_exactly_the_ops_the_rules_allow():
    assert set(E.OPS) == set(O.ENGINE_OPS[E.ENGINE])
    import inspect
    assert inspect.signature(AG.HFPolicy.__init__).parameters["top_p"].default == E.TOP_P


@pytest.mark.parametrize("args, says", [
    (dict(prompts=["a"], max_new_tokens=5, batch_ids=True), "'batch_ids' on engine"),
    (dict(prompt_ids=[1], max_new_tokens=5), "'prompt_ids' on engine"), (dict(prompts=["a"]), "needs arg 'max_new_tokens'")])
def test_a_unit_arg_the_engine_would_ignore_is_refused_when_the_wave_is_built(args, says):
    unit = dict(unit_id="u", op="generate", args=args)
    assert any(says in p for p in R.unit_arg_problems(unit, "mlx"))
    assert R.unit_arg_problems(dict(unit_id="u", op="generate", args=dict(prompts=["a"], max_new_tokens=5, label="x")), "mlx") == []


# ------------------------------------------------------------------------------------------------ a run
def test_smoke_run_analyze_and_report(fake, tmp_path):
    other = E.GpuLock()
    assert other.take("another study's real run") is None
    receipt = experiment(fake, tmp_path).smoke()                       # the tiny model: a smoke test never waits for the GPU
    assert receipt["passed"] and receipt["n_units"] == 4, receipt
    other.release()
    exp, out = run(fake, tmp_path)
    assert out["done"] == 24 and out["cancelled"] is None and out["summary"]["usd"] == 0
    res = exp.do_analyze()
    assert res["primary"]["value"] == 1.0 and res["bar"]["met"]
    [on] = res["ran_on"]                                     # every unit ran on one setup
    assert on["precision"] == "4bit" and on["top_k"] == 20 and len(on["files_sha256"]) == 64 and on["max_model_len"] == 4096
    assert on["chat_template_sha256"] == hashlib.sha256(b"{% if enable_thinking %}").hexdigest()
    text = exp.report()
    assert "(fake)" in text and "Ran on " in text and "different setups" not in text and "in use at once: 1.25 GiB" in text
    assert FakeRuntime.log.count("load") == FakeRuntime.log.count("close") == 2             # the smoke's model and the run's


def test_a_smoke_without_mlx_says_what_to_install(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(P, "packages", lambda: {"mlx": None, "mlx-lm": None, "transformers": "0"})
    receipt = experiment(fake, tmp_path).smoke()
    assert not receipt["passed"] and 'not installed: mlx, mlx-lm. Run: uv pip install "mlx==' in receipt["error"]


def test_the_files_hash_covers_what_decides_a_reply_and_nothing_else(tmp_path):
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (tmp_path / name).write_text(name)
    before = E.files_sha256(str(tmp_path))
    lines = "".join(f"{n} {hashlib.sha256(n.encode()).hexdigest()}\n" for n in ("config.json", "model.safetensors", "tokenizer.json"))
    assert before == hashlib.sha256(lines.encode()).hexdigest()
    (tmp_path / "merges.txt").write_text("fetched later")
    assert E.files_sha256(str(tmp_path)) == before
    (tmp_path / "model.safetensors").write_text("other weights")
    assert E.files_sha256(str(tmp_path)) != before


def test_a_report_says_when_the_setup_changed_on_the_way():
    row = dict(chip="c", device="metal", os="o", memory_gb=1, repo="r", revision="a" * 40, precision="4bit", mlx="1", mlx_lm="1", top_k=20, files_sha256="f" * 64)
    assert "different setups" in "\n".join(load_experiment(os.path.join(DEMO, "study.json")).ran_on_lines(dict(ran_on=[row, dict(row, mlx="2")])))


def test_a_stopped_run_goes_on_where_it_was_and_ends_with_the_same_results(fake, tmp_path, monkeypatch):
    experiment(fake, tmp_path).smoke()
    whole, _ = run(fake, tmp_path, "whole")
    os.remove(whole.record.path("lock.json"))
    os.remove(whole.record.path("receipts", "costs.jsonl"))
    real, n = FakeRuntime.sample, []

    def dies(self, *a, **k):
        n.append(1)
        if len(n) == 6:
            raise KeyboardInterrupt
        return real(self, *a, **k)
    monkeypatch.setattr(FakeRuntime, "sample", dies)
    with pytest.raises(KeyboardInterrupt):
        run(fake, tmp_path, "cut")
    monkeypatch.setattr(FakeRuntime, "sample", real)
    FakeRuntime.log.clear()
    cut, out = run(fake, tmp_path, "cut")
    assert out["done"] == 24 and FakeRuntime.log.count("reply") == 24 - 5                   # only the units with no result
    def replies(exp):
        return {uid: r["samples"] for uid, r in exp.data().results().items()}
    assert replies(cut) == replies(whole)


def test_every_sample_has_its_own_seed_and_the_gpu_hosts_defaults(fake):
    """``HFPolicy`` on a GPU host counts seeds the same way, and its ops have the same default temperature and top_p."""
    engine = E.MLXEngine(load_spec(fake), tiny=True)
    unit = dict(unit_id="u", op="generate", seed=3, args=dict(prompts=["a", "b"], n=2, max_new_tokens=50))
    res, _ = engine.run(unit)
    assert engine.rt.asked == [(3 * 1000003 + k, 0.7, 0.95) for k in range(4)] and engine.rt.resets == 1
    assert [(s["prompt"], s["sample"]) for s in res["samples"]] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert len({s["text"] for s in res["samples"]}) == 4 and res["cut_at_cap"] == 0
    assert engine.run(dict(unit, args=dict(unit["args"], max_new_tokens=5)))[0]["cut_at_cap"] == 4
    episode = dict(unit_id="e", op="agent_episode", seed=3, args=dict(
        env="file_workspace", task=dict(prompt="Go.", files={"a.txt": "1"}), limits=dict(max_turns=1, max_new_tokens=5)))
    assert engine.run(episode)[0]["cut_at_cap"] == 1 and engine.rt.resets == 3              # every unit starts clean
    engine.close()


def test_sampling_settings_come_from_the_models_own_file():
    assert E.sampling_of(dict(eos_token_id=7), dict(top_k=40)) == (40, [7])
    assert E.sampling_of({}, dict(eos_token_id=[5, 3])) == (50, [3, 5])                     # 50: transformers' own default
    assert E.sampling_of(dict(model_type="qwen3"), None) == (20, [151643, 151645])


def test_a_unit_the_engine_cannot_run_stops_the_study_before_its_wave(fake, tmp_path):
    unit = dict(unit_id="u", op="generate", args=dict(prompts=["a"], max_new_tokens=5, adapter="twin"))
    with pytest.raises(ValueError, match="'adapter' on engine 'mlx'"):
        experiment(fake, tmp_path)._ids(0, [unit], set())


def test_an_agent_episode_runs_with_its_tools(fake, tmp_path):
    FakeRuntime.replies = ['<think>look</think><tool>{"name": "list_files", "args": {}}</tool>',
                           '<tool>{"name": "finish", "args": {"answer": "one file"}}</tool>']
    engine = E.MLXEngine(load_spec(fake), tiny=True)
    res, _ = engine.run(dict(unit_id="e", op="agent_episode", seed=3, args=dict(
        env="file_workspace", task=dict(prompt="Count the files.", files={"a.txt": "1"}),
        limits=dict(max_turns=4, max_new_tokens=200))))
    engine.close()
    ep = res["episode"]
    assert res["status"] == "ok" and ep["end"] == "finished" and ep["n_tool_calls"] == 2 and ep["error"] is None
    assert ep["messages"][2]["thinking"] == "look" and ep["outcome"]["answer"] == "one file" and res["ran_on"]["engine"] == "mlx"


def test_a_thinking_switch_the_template_lacks_fails_the_unit_instead_of_being_ignored(fake, tmp_path):
    (tmp_path / "model" / "chat_template.jinja").write_text("{{ messages }}")
    engine = E.MLXEngine(load_spec(fake), tiny=True)
    args = dict(prompts=["a"], max_new_tokens=5)
    for thinking in (True, False):
        res, _ = engine.run(dict(unit_id="u", op="generate", args=dict(args, enable_thinking=thinking)))
        assert res["status"] == "error" and "has no such switch" in res["error"]
    assert engine.run(dict(unit_id="u", op="generate", args=args))[0]["status"] == "ok"
    engine.close()


GPU_DOWN = RuntimeError("[METAL] Command buffer execution failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory).")
UNITS = [dict(unit_id="g", op="generate", seed=3, args=dict(prompts=["a"], max_new_tokens=50)),
         dict(unit_id="e", op="agent_episode", seed=3, args=dict(env="file_workspace", task=dict(prompt="Go.", files={"a.txt": "1"}),
                                                                 limits=dict(max_turns=1, max_new_tokens=50)))]


@pytest.mark.parametrize("unit", UNITS, ids=["generate", "agent_episode"])
def test_a_failed_gpu_command_is_tried_once_more_and_never_becomes_a_result(fake, unit):
    engine = E.MLXEngine(load_spec(fake), tiny=True)
    want, _ = engine.run(unit)
    FakeRuntime.log.clear()
    real = FakeRuntime.sample
    FakeRuntime.replies = [GPU_DOWN]
    got, _ = engine.run(unit)
    assert {k: v for k, v in got.items() if k != "seconds"} == {k: v for k, v in want.items() if k != "seconds"}      # the same seed again
    assert FakeRuntime.log == ["reply", "settle", "reply"] and real is FakeRuntime.sample
    FakeRuntime.replies = [GPU_DOWN, GPU_DOWN]
    with pytest.raises(RuntimeError, match=r"failed twice on unit .*saves no result.*Insufficient Memory"):
        engine.run(unit)
    FakeRuntime.replies = [RuntimeError("a bug in the study")]                   # any other error is the unit's own
    res, _ = engine.run(unit)
    assert "a bug in the study" in (res.get("error") or res["episode"]["error"])
    engine.close()


def test_a_run_the_gpu_failed_goes_on_with_the_same_command(fake, tmp_path, monkeypatch):
    experiment(fake, tmp_path).smoke()
    real, n = FakeRuntime.sample, []

    def fails(self, *a, **k):
        n.append(1)
        if len(n) in (4, 5):
            raise GPU_DOWN
        return real(self, *a, **k)
    monkeypatch.setattr(FakeRuntime, "sample", fails)
    with pytest.raises(RuntimeError, match="give the same command again"):
        run(fake, tmp_path)
    assert len(experiment(fake, tmp_path).data().done()) == 3 and FakeRuntime.log[-1] == "close"
    monkeypatch.setattr(FakeRuntime, "facts", lambda self: dict(device="fake", mlx="1", mlx_lm="0", transformers="0"))
    exp, out = run(fake, tmp_path)
    assert out["done"] == 24 and all(r["status"] == "ok" for r in exp.data().results().values())
    assert [on["mlx"] for on in exp.do_analyze()["ran_on"]] == ["0", "1"]                   # MLX was updated in between
    assert "different setups" in exp.report()


def test_a_prompt_that_does_not_fit_the_context_fails_its_unit_instead_of_being_cut(fake):
    engine = E.MLXEngine(load_spec(fake), tiny=True)
    res, _ = engine.run(dict(unit_id="long", op="generate", args=dict(prompts=["x" * 4000], max_new_tokens=600)))
    engine.close()
    assert res["status"] == "error" and "max_model_len 4096" in res["error"]


def test_interactive_mode_answers_a_bad_unit_and_goes_on(fake, tmp_path):
    from interplab.exp.compute import LocalCompute
    from interplab.exp.explore import Interactive
    spec = load_spec(fake)
    with Interactive(str(tmp_path / "raw"), LocalCompute(engine=E.engine_for(spec)), max_usd=1, max_minutes=5) as it:
        for op, args, says in (("record", dict(texts=["a"]), "does not run on engine"), ("generate", dict(prompts=["a"]), "needs arg")):
            r = it.send(op, args)
            assert r["status"] == "error" and says in r["error"]
        assert FakeRuntime.log == []                                     # no model was loaded for these
        assert it.send("generate", dict(prompts=["a"], max_new_tokens=5))["status"] == "ok"
    assert FakeRuntime.log == ["load", "reply", "close"]


# ------------------------------------------------------------------------------------------------ one at a time
def test_one_local_model_at_a_time_and_a_dead_process_holds_nothing(tmp_path):
    path = str(tmp_path / "x" / "gpu.lock")
    code = ("import sys, time; from interplab.exp.mlx_engine import GpuLock; "
            "print(GpuLock(sys.argv[1]).take('process 1, study other'), flush=True); time.sleep(60)")
    other = subprocess.Popen([sys.executable, "-c", code.replace("GpuLock(sys.argv[1]).take", "globals().setdefault('k', GpuLock(sys.argv[1])).take"), path],
                             cwd=KIT, stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "None"
        assert "study other" in E.GpuLock(path).take("me")
        other.send_signal(signal.SIGKILL)
        other.wait()
        mine = E.GpuLock(path)
        assert mine.take("me") is None and "me" in E.GpuLock(path).take("third")
        mine.release()
        assert E.GpuLock(path).take("fourth") is None
    finally:
        other.kill()
        other.wait()


def test_a_real_run_takes_the_lock_and_the_tiny_model_does_not(fake, monkeypatch):
    held = E.GpuLock()
    assert held.take("another run") is None
    spec, unit = load_spec(fake), dict(unit_id="u", op="generate", args=dict(prompts=["a"], max_new_tokens=5))
    tiny, real = E.MLXEngine(spec, tiny=True), E.MLXEngine(spec, tiny=False)
    assert tiny.run(unit)[0]["status"] == "ok"
    with pytest.raises(RuntimeError, match="another run"):
        real.run(unit)
    held.release()
    monkeypatch.setattr(E.sys, "platform", "linux")           # no caffeinate here
    assert real.run(unit)[0]["ran_on"]["repo"] == "Qwen/Qwen3-0.6B-MLX-4bit"
    real.close()
    assert held.take("after") is None


def test_a_real_run_keeps_the_mac_awake_until_it_ends(fake, monkeypatch):
    calls = []

    class Popen:
        def __init__(self, cmd):
            calls.append(cmd)

        def terminate(self):
            calls.append("terminate")

        def wait(self):
            calls.append("wait")
    monkeypatch.setattr(E.sys, "platform", "darwin")
    monkeypatch.setattr(E.subprocess, "Popen", Popen)
    monkeypatch.setattr(P, "machine", lambda: dict(chip="c", memory_gb=36.0, os="o"))
    unit = dict(unit_id="u", op="generate", args=dict(prompts=["a"], max_new_tokens=5))
    for tiny in (True, False):
        engine = E.MLXEngine(load_spec(fake), tiny=tiny)
        engine.run(unit)
        assert calls == ([] if tiny else [["/usr/bin/caffeinate", "-i", "-s", "-w", str(os.getpid())]])
        engine.close()
    assert calls[1:] == ["terminate", "wait"]


# ------------------------------------------------------------------------------------------------ the command line
def test_the_real_model_needs_its_flag_and_the_engine_needs_this_machine(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("INTERPLAB_EXP_RAW", str(tmp_path / "store"))
    assert cli.main(["smoke", fake]) == 0
    monkeypatch.delenv("INTERPLAB_TEST")
    FakeRuntime.log.clear()
    assert cli.main(["run", fake, "--backend", "local"]) == 1
    assert "Pass --real-model" in capsys.readouterr().out
    for backend in (["pool-local", "--real-model"], ["lambda", "--experimental", "--allow-launch", "--wait-capacity", "5"]):
        assert cli.main(["run", fake, "--backend", *backend]) == 1
        assert "runs on this Mac only: use --backend local" in capsys.readouterr().out
    monkeypatch.setenv("INTERPLAB_ALLOW_LOW_MEMORY", "")                 # the option below sets it, and the test's end clears it
    assert cli.main(["run", fake, "--backend", "lambda", "--allow-low-memory"]) == 1 and os.environ["INTERPLAB_ALLOW_LOW_MEMORY"] == "1"
    capsys.readouterr()
    monkeypatch.setattr(P, "check", lambda spec, backend: dict(can_ever=["not this one"], right_now=["nor now"], facts=[]))
    assert cli.main(["run", fake, "--backend", "local", "--real-model"]) == 1
    out = capsys.readouterr().out
    assert "can_ever_run: not this one" in out and "ready_right_now: nor now" in out
    caps = ["--max-usd", "1", "--max-minutes", "1"]
    assert cli.main(["interactive", fake, "--backend", "local", "--real-model", *caps]) == 1 and "refused: not this one" in capsys.readouterr().out
    found = chain.link_problems(fake, "local", first=True, real_model=True)
    assert [p for p in found if "not this one" in p] and [p for p in found if "nor now" in p]
    assert FakeRuntime.log == [] and not os.path.exists(os.path.join(os.path.dirname(fake), "lock.json"))    # nothing started
    assert cli.main(["validate", fake, "--backend", "local"]) == 1
    out = capsys.readouterr().out
    assert "Can --backend local ever run this study? no" in out and "Is it ready right now? no" in out
    monkeypatch.setattr(P, "check", lambda spec, backend: dict(can_ever=None, right_now=None, facts=[]))
    monkeypatch.setattr(Experiment, "api_key_problems", lambda self: [R.Problem("api_key", "no key for the judge")])
    assert cli.main(["validate", fake, "--backend", "local"]) == 1
    assert "ever run this study? not checked\nIs it ready right now? no\n  - no key for the judge" in capsys.readouterr().out


def test_a_rehearsal_and_validate_from_the_command_line(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("INTERPLAB_EXP_RAW", str(tmp_path / "store"))
    assert cli.main(["validate", fake, "--backend", "local"]) == 0
    out = capsys.readouterr().out
    assert "ever run this study? yes" in out and "ready right now? yes" in out
    assert cli.main(["smoke", fake]) == 0 and cli.main(["run", fake, "--backend", "local"]) == 0
    assert cli.main(["validate", fake]) == 0


def test_ctrl_c_says_how_to_go_on_and_the_same_command_does(fake, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("INTERPLAB_EXP_RAW", str(tmp_path / "store"))
    assert cli.main(["smoke", fake]) == 0
    real, n = FakeRuntime.sample, []

    def stopped(self, *a, **k):
        n.append(1)
        if len(n) == 4:
            raise KeyboardInterrupt
        return real(self, *a, **k)
    monkeypatch.setattr(FakeRuntime, "sample", stopped)
    assert cli.main(["run", fake, "--backend", "local"]) == 130
    assert "Give the same command again" in capsys.readouterr().out and FakeRuntime.log[-1] == "close"
    assert cli.main(["run", fake, "--backend", "local"]) == 0 and "21 of 24 units to run" in capsys.readouterr().out


def test_a_changed_model_after_data_needs_the_users_words(fake, tmp_path):
    experiment(fake, tmp_path).smoke()
    run(fake, tmp_path)
    d = read_doc(fake)
    d["models"]["run"]["revision"] = "b" * 40
    with open(fake, "w") as fh:
        json.dump(d, fh)
    experiment(fake, tmp_path).smoke()
    with pytest.raises(SpecError, match="locked_unchanged"):
        run(fake, tmp_path)


# ------------------------------------------------------------------------------------------------ the real MLX
@pytest.fixture(scope="module")
def tiny():
    """The real runtime on the tiny test model, in fp32: a GPU rounds a prompt read in two parts a little differently, and in
    the model's own bf16 that could change a draw."""
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from interplab.smoke.common import TINY
    folder = E.local_snapshot(dict(repo=TINY["repo"], revision=TINY["rev"]))
    if folder is None:
        pytest.skip("the tiny test model is not in the local cache (python -m interplab.doctor --fetch-tiny)")
    rt = E.MLXRuntime(folder, 20, [151645, 151643])
    rt.model.set_dtype(rt.mx.float32)
    yield rt
    rt.close()


CHAT = [dict(role="user", content="Count to five."), dict(role="assistant", content="1 2 3 4 5"), dict(role="user", content="Again, backwards.")]


def ids_of(rt, messages):
    return list(rt.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False))


def test_sampling_follows_transformers_rules(tiny):
    """Temperature, then top-k, then top-p: the same tokens survive with the same probabilities."""
    torch = pytest.importorskip("torch")
    from transformers import TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper
    mx = tiny.mx
    raw = torch.randn(4, 500, generator=torch.Generator().manual_seed(1)) * 4
    raw[1] = (raw[1] * 2).round() / 2                       # many equal scores, as bf16 gives
    for t, k, p in ((0.7, 20, 0.95), (1.5, 50, 0.8), (0.6, 0, 0.95), (1.0, 20, 1.0)):
        want = TemperatureLogitsWarper(t)(None, raw)
        want = TopKLogitsWarper(k)(None, want) if k else want
        want = torch.softmax(TopPLogitsWarper(p)(None, want) if p < 1 else want, -1)
        got = torch.tensor(mx.softmax(E.warp(mx.array(raw.numpy()), t, k, p), axis=-1).tolist())
        # equal scores at the cut may be dropped in another order: compare the sorted probabilities
        assert torch.allclose(got.sort(-1).values, want.sort(-1).values, atol=1e-5), (t, k, p)
        assert torch.allclose(got[[0, 2, 3]], want[[0, 2, 3]], atol=1e-5), (t, k, p)


def test_a_seed_repeats_and_keeping_the_read_prompt_changes_nothing(tiny, monkeypatch):
    G = importlib.import_module("mlx_lm.generate")           # the package's own `generate` is a function
    real, read = G.generate_step, []
    monkeypatch.setattr(G, "generate_step", lambda prompt, *a, **k: read.append(prompt.size) or real(prompt, *a, **k))
    first, both = ids_of(tiny, CHAT[:1]), ids_of(tiny, CHAT)
    kw = dict(temperature=0.7, top_p=0.95)
    tiny.reset()
    fresh = tiny.sample(both, 30, seed=5, **kw)
    tiny.reset()
    assert tiny.sample(both, 30, seed=5, **kw) == fresh and tiny.sample(both, 30, seed=6, **kw) != fresh
    tiny.reset()
    tiny.sample(first, 30, seed=1, **kw)
    seen = tiny.read
    assert tiny.sample(both, 30, seed=5, **kw) == fresh         # the shared start of the prompt was kept, the rest trimmed away
    same = next(i for i, (a, b) in enumerate(zip(seen, both)) if a != b)
    assert same > 5 and read == [len(both), len(both), 1, len(first), len(both) - same]
    assert len(tiny.read) == tiny.cache[0].offset and tiny.peak_gib() > 0


def test_a_reply_ends_at_a_stop_token_and_the_runtime_stays_usable(tiny, monkeypatch):
    ids, kw = ids_of(tiny, CHAT), dict(temperature=0.7, top_p=0.95)
    tiny.reset()
    whole = tiny.sample(ids, 30, seed=5, **kw)
    monkeypatch.setattr(tiny, "stop_ids", {whole[9]})
    tiny.reset()
    assert tiny.sample(ids, 30, seed=5, **kw) == whole[:whole.index(whole[9]) + 1] and len(tiny.read) == tiny.cache[0].offset
    tiny.settle()                                               # what follows a failed GPU command: nothing of the old reply is left
    assert tiny.cache is None and tiny.read == [] and tiny.mx.get_cache_memory() == 0
    assert tiny.sample(ids, 5, seed=5, **kw) == whole[:5]
    assert tiny.mx.set_cache_limit(E.CACHE_BYTES) == E.CACHE_BYTES      # the limit the runtime set


def test_a_result_has_the_torch_hosts_fields_and_prompt(tiny):
    """The same units through the torch host code and through MLX: the same prompt ids and the same fields."""
    pytest.importorskip("torch")
    from interplab.host import nm_exp_ops
    from interplab.smoke.common import smoke_config, tiny_model
    unit = dict(unit_id="u", op="generate", seed=7, args=dict(prompts=[CHAT], max_new_tokens=8, return_ids=True, enable_thinking=False))
    model, tok = tiny_model(smoke_config())
    ctx = type("Ctx", (), dict(model=model, tok=tok))
    host, _ = nm_exp_ops.run_unit(unit, ctx)
    engine = E.MLXEngine(load_spec(os.path.join(DEMO, "study.json")), tiny=True)
    here, _ = engine.run(unit)
    episode = dict(unit_id="e", op="agent_episode", seed=7, args=dict(
        env="file_workspace", task=dict(prompt="Count the files.", files={"a.txt": "1"}), limits=dict(max_turns=2, max_new_tokens=8)))
    host_ep, here_ep = nm_exp_ops.run_unit(episode, ctx)[0], engine.run(episode)[0]
    engine.close()
    assert host_ep["status"] == here_ep["status"] == "ok" and host_ep["episode"]["error"] is here_ep["episode"]["error"] is None
    assert set(here_ep) - set(host_ep) == {"ran_on", "peak_gib"} and set(here_ep["episode"]) == set(host_ep["episode"])
    assert host["status"] == here["status"] == "ok", (host, here)
    assert set(here) - set(host) == {"ran_on", "peak_gib"} and set(here["samples"][0]) == set(host["samples"][0])
    assert here["samples"][0]["prompt_ids"] == host["samples"][0]["prompt_ids"]
    assert here["ran_on"]["device"] == ("metal" if sys.platform == "darwin" else "cpu")


def test_the_real_engine_runs_the_demo_study(tiny, tmp_path, monkeypatch):
    monkeypatch.setenv("INTERPLAB_TEST", "1")
    copy_study(DEMO, tmp_path / "studies" / "mac_demo")
    spec = str(tmp_path / "studies" / "mac_demo" / "study.json")
    d = read_doc(spec)
    d["ops"][0]["args"]["max_new_tokens"] = d["generation"]["max_new_tokens"] = 20
    d["health"] = d["health"][:1] + [dict(metric="cut_at_cap_share", max=0.1, after_units=100)]      # the tiny model never stops by itself
    with open(spec, "w") as fh:
        json.dump(d, fh)
    receipt = experiment(spec, tmp_path).smoke()
    assert receipt["passed"], receipt
    start = time.time()
    exp, out = run(spec, tmp_path)
    assert out["done"] == 24 and out["cancelled"] is None and time.time() - start < 120
    assert exp.do_analyze()["ran_on"][0]["repo"].startswith("trl-internal-testing/")
