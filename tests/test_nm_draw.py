"""The general draw engine (interplab/host/nm_draw.py, nm_draw_server.py) on CPU: the real request files, the real server loop and,
in the last part, the real server process, each with a stand-in for vLLM's engine."""
import ast
import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from interplab.host import nm_draw as D
from interplab.host import nm_draw_server as V
from interplab.host import nm_orders
from interplab.smoke import common as C

CORE = Path(D.__file__).parent
ANSWER = '<think>\nsteps\n</think>\n\n{"tool":"ack"}<|im_end|>'
VLLM = dict(max_model_len=4096, gpu_memory_utilization=0.9, max_num_seqs=8, enforce_eager=False)
GEN = dict(backend="vllm", vllm_pip=[], vllm=VLLM, install_timeout_s=1, vllm_start_timeout_s=20, max_in_flight=2, stall_s=30)
NEVER = 10**9


@pytest.fixture(scope="module")
def tok():
    pytest.importorskip("torch")
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(C.TINY["repo"], revision=C.TINY["rev"])
    except OSError:
        pytest.skip("the tiny tokenizer is not cached")


class Engine:
    """vLLM's engine stand-in: a reply is ``script(prompt text)`` tokenized; ``delay`` steps pass before it finishes."""

    def __init__(self, tok, script):
        self.tok, self.script, self.live, self.asked = tok, script, {}, []

    def add_request(self, rid, prompt, params, lora_request=None):
        ids = prompt["prompt_token_ids"]
        self.asked.append((list(ids), params, lora_request))
        text, delay = self.script(self.tok.decode(ids, skip_special_tokens=False))
        out = [int(i) for i in self.tok(text, add_special_tokens=False)["input_ids"]]
        self.live[rid] = [delay, out[:params["max_tokens"]], "length" if len(out) > params["max_tokens"] else "stop"]

    def has_unfinished_requests(self):
        return bool(self.live)

    def step(self):
        done = []
        for rid, x in list(self.live.items()):
            x[0] -= 1
            if x[0] < 0:
                del self.live[rid]
                c = type("C", (), dict(token_ids=x[1], finish_reason=x[2]))()
                done.append(type("O", (), dict(request_id=rid, finished=True, outputs=[c]))())
        return done


class Ctx:
    def __init__(self, tmp, tok):
        self.out_dir = self.code_dir = str(tmp)
        self._tok, self._model, self.pin, self.left = tok, None, {}, 10_000.0

    def time_left(self):
        return self.left

    def status(self, **kw):
        pass


@pytest.fixture
def fake(monkeypatch, tok):
    """The real ``Server`` with its process replaced by a thread that runs the real ``stream_loop``."""
    seen = dict(starts=0, stops=0, engine=None, script=lambda text: (ANSWER, 0), ok=True, exit=None)
    up = []

    class Fake(D.Server):
        def install(self):
            return True

        def start(self, pin):
            seen["starts"] += 1
            if not seen["ok"]:
                return self._step("vllm_start", time.time(), False, log_tail="boom: no card")
            seen["engine"] = Engine(tok, seen["script"])
            lora = {n: f"lora:{n}" for n in (self.gen.get("lora") or {}).get("adapters", {})}
            self.th = threading.Thread(target=V.stream_loop, args=(seen["engine"], self.dir, lambda sp, seed: dict(sp, seed=seed), {}),
                                       kwargs=dict(idle_s=30, lora=lora), daemon=True)
            self.th.start()
            up.append(self)
            return True

        def dead(self):
            return seen["exit"]

        def stop(self):
            seen["stops"] += 1
            super().stop()
            if hasattr(self, "th"):
                self.th.join(10)
    monkeypatch.setattr(D, "Server", Fake)
    monkeypatch.setattr(D, "wait_free", lambda *a, **k: (0.0, None))
    yield seen
    for srv in up:
        srv.stop()


def unit(uid, n=1, followups=("Decide now.",), cap=64, gen=None, **over):
    rows = [dict(id=f"{uid}r{i}", seed=100 + i, followups=list(followups),
                 messages=[dict(role="system", content="S"), dict(role="user", content=f"row {uid} {i}")]) for i in range(n)]
    return dict(unit_id=uid, op="draw", args=dict(dict(rows=rows, max_new_tokens=cap, temperature=0.6, gen=dict(GEN, **(gen or {}))), **over))


def run(ctx, units, after=lambda: None):
    got = {}

    def emit(u, res, arrays=None):
        assert u["unit_id"] not in got
        got[u["unit_id"]] = res
        after()
    D.run_units(units, ctx, emit)
    return got


def slow_rows(text):
    return ANSWER, NEVER if "row slow" in text else 0


# ------------------------------------------------------------------------------------------------ what a draw returns
def test_two_turns_with_exact_ids_and_seeds(tmp_path, tok, fake):
    res = run(Ctx(tmp_path, tok), [unit("a", 3)])["a"]
    assert res["n"] == 6 and res["n_rows"] == 3 and res["cut_at_cap"] == 0 and not res["deadline_cut"] and res["rows_cut"] == []
    assert fake["starts"] == 1 and fake["stops"] == 0
    for i in range(3):
        one, two = [s for s in res["samples"] if s["id"] == f"ar{i}"]
        base = [dict(role="system", content="S"), dict(role="user", content=f"row a {i}")]
        assert one["prompt_ids"] == D.render(tok, base) and one["text"] == '{"tool":"ack"}' and one["thinking"] == "steps"
        assert two["prompt_ids"] == D.render(tok, base + [dict(role="assistant", content=one["text"]), dict(role="user", content="Decide now.")])
        for s, turn in ((one, 0), (two, 1)):
            assert (s["prompt"], s["sample"], s["turn"], s["seed"]) == (i, 0, turn, 100 + i + D.TURN_SEED_STEP * turn)
            assert s["tokens"] == len(s["sampled_ids"]) and s["ids_sha256"] == nm_orders.sha256_ids(s["prompt_ids"] + s["sampled_ids"])
    assert len({p["seed"] for _, p, _ in fake["engine"].asked}) == 6
    assert all((p["temperature"], p["top_p"], p["top_k"], p["max_tokens"]) == (0.6, 0.95, 20, 64) for _, p, _ in fake["engine"].asked)


@pytest.mark.parametrize("reply,cap", [("<think>\n" + "word " * 50, 5), (ANSWER.replace("<|im_end|>", ""), 64)], ids=["cap", "no stop token"])
def test_a_cut_turn_ends_its_row(tmp_path, tok, fake, reply, cap):
    fake["script"] = lambda text: (reply, 0)
    res = run(Ctx(tmp_path, tok), [unit("a", cap=cap)])["a"]
    assert [s["cut"] for s in res["samples"]] == [True] and res["cut_at_cap"] == 1


def test_stop_tokens_and_thinking_are_settings(tmp_path, tok, fake):
    fake["script"] = lambda text: ("fine<|endoftext|>", 0)
    res = run(Ctx(tmp_path / "a", tok), [unit("a", followups=(), gen=dict(stop_tokens=["<|im_end|>"]))])["a"]
    assert res["samples"][0]["cut"] is True
    res = run(Ctx(tmp_path / "b", tok), [unit("a", followups=(), thinking=False)])["a"]
    messages = unit("a")["args"]["rows"][0]["messages"]
    assert res["samples"][0]["cut"] is False and res["samples"][0]["prompt_ids"] == D.render(tok, messages, thinking=False)


def test_a_row_can_name_an_adapter(tmp_path, tok, fake):
    u = unit("a", 2, followups=(), gen=dict(lora=dict(max_lora_rank=8, adapters=dict(edit="/x"))))
    u["args"]["rows"][1]["adapter"] = "edit"
    run(Ctx(tmp_path, tok), [u])
    assert sorted(str(lora) for _, _, lora in fake["engine"].asked) == ["None", "lora:edit"]
    u["args"]["rows"][1]["adapter"] = "other"
    with pytest.raises(ValueError, match="no adapter 'other'"):
        run(Ctx(tmp_path, tok), [u])


def test_a_row_with_prompt_ids_is_sent_as_it_is_and_reads_as_an_open_thought(tmp_path, tok, fake):
    raw = D.render(tok, [dict(role="user", content="q")]) + [int(i) for i in tok("<think>\nfirst step.", add_special_tokens=False)["input_ids"]]
    fake["script"] = lambda text: (' more steps\n</think>\n\n{"tool":"ack"}<|im_end|>', 0)
    u = unit("a", 0)
    u["args"]["rows"] = [dict(id="mid", seed=7, prompt_ids=raw)]
    (s,) = run(Ctx(tmp_path, tok), [u])["a"]["samples"]
    assert fake["engine"].asked[0][0] == raw == s["prompt_ids"] and s["ids_sha256"] == nm_orders.sha256_ids(raw + s["sampled_ids"])
    assert s["text"] == '{"tool":"ack"}' and s["think_start"] == 0 and s["thinking"] == "more steps" and not s["cut"]


@pytest.mark.parametrize("row", [dict(prompt_ids=[1, 2], messages=[dict(role="user", content="q")]), dict(prompt_ids=[1, 2], followups=["x"]), dict(prompt_ids=[]),
                                 dict(prompt_ids=[1, "2"]), dict(prompt_ids=[True]), dict(prompt_ids=[10**9]), dict(prompt_ids=(1, 2)), dict(prompt_ids=[1] * 4096)])
def test_bad_prompt_ids_are_refused_before_any_server_starts(tmp_path, tok, fake, row):
    u = unit("a", 0)
    u["args"]["rows"] = [dict(id="x", seed=1, **row)]
    with pytest.raises(ValueError):
        run(Ctx(tmp_path, tok), [u])
    assert fake["starts"] == 0


# ------------------------------------------------------------------------------------------------ limits
@pytest.mark.parametrize("floor,stopped", [(1e9, True), (1e-9, False), (None, False)])
def test_the_speed_gate_ends_drawing_and_later_orders(tmp_path, tok, fake, monkeypatch, floor, stopped):
    monkeypatch.setattr(D, "SPEED_WARM", 2)
    monkeypatch.setattr(D, "SPEED_WINDOW_S", 0.01)
    ctx, gen = Ctx(tmp_path, tok), dict(min_tok_s=floor) if floor else {}
    got = run(ctx, [unit("a", 12, followups=(), gen=gen)])["a"]
    assert got["tok_s_steady"] > 0 and got["deadline_cut"] is stopped and bool(got["rows_cut"]) is stopped
    asked = len(fake["engine"].asked)
    late = run(ctx, [unit("b", 2, followups=(), gen=gen)])["b"]
    assert ("gate_stopped" in late) is stopped and late["n"] == (0 if stopped else 2)
    assert len(fake["engine"].asked) == asked + late["n"]
    if stopped:
        assert late["gate_stopped"]["floor"] == floor and got["gate_stopped"] == late["gate_stopped"]


def test_an_engine_that_is_ready_too_late_is_stopped(tmp_path, tok, fake, monkeypatch):
    start = D.Server.start
    monkeypatch.setattr(D.Server, "start", lambda self, pin: (time.sleep(0.3), start(self, pin))[1])
    ctx = Ctx(tmp_path, tok)
    with pytest.raises(RuntimeError, match="not ready within 0.001 min"):
        run(ctx, [unit("a", gen=dict(ready_within_min=0.001))])
    assert fake["starts"] == 1 and fake["stops"] == 1 and ctx.draw_engine["srv"] is None


def test_a_stop_file_writes_nothing_more(tmp_path, tok, fake):
    fake["script"] = slow_rows
    got = run(Ctx(tmp_path, tok), [unit("fast", followups=()), unit("slow", followups=())], after=(tmp_path / "STOP").touch)
    assert list(got) == ["fast"]


def test_the_deadline_records_open_units_as_cut(tmp_path, tok, fake):
    fake["script"] = slow_rows
    ctx = Ctx(tmp_path, tok)
    got = run(ctx, [unit("fast", followups=()), unit("slow", 2, followups=())], after=lambda: setattr(ctx, "left", 5.0))
    assert not got["fast"]["deadline_cut"] and got["slow"]["deadline_cut"] is True and got["slow"]["rows_cut"] == ["slowr0", "slowr1"]


def test_admit_until_ends_drawing_for_every_later_order(tmp_path, tok, fake):
    fake["script"] = slow_rows
    ctx, gen = Ctx(tmp_path, tok), dict(admit_until_min=0.05)
    got = run(ctx, [unit("fast", followups=(), gen=gen), unit("slow", 4, followups=(), gen=gen)])
    assert not got["fast"]["deadline_cut"] and len(got["slow"]["rows_cut"]) == 4 and len(fake["engine"].asked) == 3
    late = run(ctx, [unit("late", 2, followups=(), gen=gen)])["late"]
    assert late["deadline_cut"] is True and late["n"] == 0 and len(fake["engine"].asked) == 3 and fake["starts"] == 1


def test_a_silent_server_is_a_stall_and_is_not_started_again(tmp_path, tok, fake):
    fake["script"] = lambda text: (ANSWER, NEVER)
    ctx, u = Ctx(tmp_path, tok), unit("a", gen=dict(stall_s=1))
    with pytest.raises(RuntimeError, match="no reply for 1 s"):
        run(ctx, [u])
    with pytest.raises(RuntimeError, match="no second server start"):
        run(ctx, [u])
    assert fake["starts"] == 1 and fake["stops"] == 1


# ------------------------------------------------------------------------------------------------ one server a job
def test_a_failed_start_is_a_clear_error_and_the_only_try(tmp_path, tok, fake):
    fake["ok"] = False
    ctx = Ctx(tmp_path, tok)
    for _ in range(3):
        with pytest.raises(RuntimeError, match="boom: no card"):
            run(ctx, [unit("a")])
    assert fake["starts"] == 1


def test_later_orders_share_the_server_and_close_ends_it_for_good(tmp_path, tok, fake):
    ctx = Ctx(tmp_path, tok)
    for uid in ("a", "b", "c"):
        assert run(ctx, [unit(uid, 2, followups=())])[uid]["n"] == 2
    assert fake["starts"] == 1 and fake["stops"] == 0
    with pytest.raises(ValueError, match="another gen block"):
        run(ctx, [unit("d", gen=dict(max_in_flight=7))])
    D.close(ctx)
    D.close(ctx)
    assert fake["stops"] == 1
    with pytest.raises(RuntimeError, match="no second server start"):
        run(ctx, [unit("d")])
    assert fake["starts"] == 1
    D.close(Ctx(tmp_path, tok))                                                # nothing was started: nothing to do


def test_a_server_that_died_between_orders_is_not_replaced(tmp_path, tok, fake):
    ctx = Ctx(tmp_path, tok)
    run(ctx, [unit("a", followups=())])
    fake["exit"] = 9
    with pytest.raises(RuntimeError, match="the server died .exit 9."):
        run(ctx, [unit("b")])
    assert fake["starts"] == 1


def test_stage_units_are_written_after_install_and_after_start(tmp_path, tok, fake):
    at = []
    stages = [unit(f"stage-{s}", 0, stage=s) for s in ("start", "install")]
    got = run(Ctx(tmp_path, tok), [unit("a", followups=()), *stages], after=lambda: at.append(fake["starts"]))
    assert list(got) == ["stage-install", "stage-start", "a"] and at == [0, 1, 1]


def test_the_loaded_model_is_dropped_before_the_server_starts(tmp_path, tok, fake, monkeypatch):
    freed = []
    monkeypatch.setattr(D, "free_gpu", lambda ctx: freed.append(("general", fake["starts"])))
    ctx = Ctx(tmp_path / "a", tok)
    ctx._model = object()
    run(ctx, [unit("a", followups=())])
    ctx = Ctx(tmp_path / "b", tok)
    ctx._model, ctx.free_model = object(), lambda: freed.append(("hook", fake["starts"]))
    run(ctx, [unit("a", followups=())])
    assert freed == [("general", 0), ("hook", 1)]


def test_free_gpu_empties_the_model_and_a_shared_cache():
    torch = pytest.importorskip("torch")
    removed, released = [], []
    model = torch.nn.Linear(2, 2)
    handle = type("H", (), dict(remove=lambda self: removed.append(1)))()
    ctx = type("X", (), {})()
    ctx._model, ctx._hooks = model, type("K", (), dict(_handles=[handle]))()
    ctx.cache = type("Cache", (), dict(model=model, release=lambda self, why: released.append(why)))()
    D.free_gpu(ctx)
    assert ctx._model is None and ctx._hooks is None and removed == [1] and released == ["free_gpu"]
    assert next(model.parameters()).device.type == "meta"


def test_wait_free_waits_for_the_card():
    now, used = [0.0], iter([dict(used_gb=70.0), dict(used_gb=9.0), dict(used_gb=0.5)])
    assert D.wait_free(sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0], memory=lambda: next(used)) == (6.0, 0.5)
    assert D.wait_free(memory=lambda: None)[1] is None


# ------------------------------------------------------------------------------------------------ refused before any start
def test_bad_units_are_refused_before_any_server_starts(tmp_path, tok, fake):
    no_seed, no_temperature, twice = unit("a"), unit("a"), unit("a", 2)
    del no_seed["args"]["rows"][0]["seed"]
    del no_temperature["args"]["temperature"]
    twice["args"]["rows"][1]["id"] = twice["args"]["rows"][0]["id"]
    bad = {"gen blocks differ": [unit("a"), unit("b", gen=dict(max_in_flight=7))], "whole-number seed": [no_seed], "ids must differ": [twice],
           "under the server's": [unit("a", cap=4096)], "do not fit": [unit("a", cap=4090)], "name the temperature": [no_temperature],
           "a stage unit": [unit("a", 1, stage="start")], "'hold'": [unit("a", gen=dict(hold={}))],
           "lora.canary": [unit("a", gen=dict(lora=dict(adapters={}, canary={})))]}
    for key in ("admit_until_min", "ready_within_min", "min_tok_s"):
        for value in (0, -1, "30", True):
            bad[f"{key}(?#{value})"] = [unit("a", gen={key: value})]
    for match, units in bad.items():
        with pytest.raises(ValueError, match=match):
            run(Ctx(tmp_path, tok), units)
    assert fake["starts"] == 0


def test_the_hf_backend_is_for_tests_only(tmp_path, tok, monkeypatch):
    monkeypatch.delenv("INTERPLAB_TEST", raising=False)
    with pytest.raises(ValueError, match="tests only"):
        run(Ctx(tmp_path, tok), [unit("a", gen=dict(backend="hf"))])


# ------------------------------------------------------------------------------------------------ the server process
FAKE_VLLM = '''
import json, os
class EngineArgs:
    def __init__(self, **kw):
        self.kw = kw
class SamplingParams:
    def __init__(self, **kw):
        self.kw = kw
class LLMEngine:
    @classmethod
    def from_engine_args(cls, a):
        if a.kw["model"] == "bad":
            raise RuntimeError("no such model")
        e = cls()
        e.live, e.kw = {}, a.kw
        json.dump(a.kw, open("engine_args.json", "w"))
        return e
    def add_request(self, rid, prompt, params):
        self.live[rid] = prompt["prompt_token_ids"][::-1][:params.kw["max_tokens"]]
    def has_unfinished_requests(self):
        return bool(self.live)
    def step(self):
        rid, ids = self.live.popitem()
        c = type("C", (), dict(token_ids=ids, finish_reason="stop"))()
        return [type("O", (), dict(request_id=rid, finished=True, outputs=[c]))()]
'''
HOOK = '''
def after_engine(engine, lora, directory, cfg):
    if cfg["server_hook_args"]["fail"]:
        raise RuntimeError("the hook's check failed")
    return dict(checked=True, control=lambda engine, live: None)
'''


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A job folder as on a GPU host: the flat files, an environment that is already installed and a stand-in vllm package."""
    job = tmp_path / "job"
    (job / D.HOME / "venv/bin").mkdir(parents=True)
    os.symlink(sys.executable, job / D.HOME / "venv/bin/python")
    (job / D.HOME / "installed.json").write_text("{}")
    shutil.copy(CORE / D.SERVER_FILE, job)
    (job / "my_hook.py").write_text(HOOK)
    (tmp_path / "lib/vllm").mkdir(parents=True)
    (tmp_path / "lib/vllm/__init__.py").write_text(FAKE_VLLM)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "lib"))
    ctx = Ctx(job, None)
    ctx.pin = dict(repo="org/model", revision="r1", tokenizer_repo="org/tok", tokenizer_revision="r2")
    ctx.wrote = {}
    ctx.write = ctx.wrote.__setitem__
    return ctx


def test_the_real_process_serves_and_stops(host):
    steps = []
    srv = D.Server(host, dict(GEN, server_hook="my_hook", server_hook_args=dict(fail=False)), steps, "t1")
    assert srv.install() and srv.start(host.pin), steps
    try:
        assert json.loads((Path(srv.dir) / "ready.json").read_text())["checked"] is True
        args = json.loads((Path(srv.dir) / "engine_args.json").read_text())
        assert (args["model"], args["revision"], args["tokenizer"], args["tokenizer_revision"]) == ("org/model", "r1", "org/tok", "r2")
        for key, ids in (("a", [1, 2, 3]), ("b", [4, 5])):
            srv.submit(key, ids, 7, 2, dict(temperature=0.6, top_p=0.95, top_k=20))
        got, end = [], time.time() + 20
        while len(got) < 2 and time.time() < end:
            got += srv.poll(0.05)
        assert sorted(got) == [("a", [3, 2], False), ("b", [5, 4], False)] and srv.dead() is None
    finally:
        srv.stop()
    assert srv.dead() is not None and [s["ok"] for s in steps] == [True]
    with pytest.raises(RuntimeError, match="exited"):
        srv.poll(0)


@pytest.mark.parametrize("repo,fail,text", [("bad", False, "no such model"), ("org/model", True, "the hook's check failed")])
def test_a_start_that_fails_says_why(host, repo, fail, text):
    steps = []
    srv = D.Server(host, dict(GEN, server_hook="my_hook", server_hook_args=dict(fail=fail)), steps, "t 1")
    assert srv.start(dict(host.pin, repo=repo)) is False and srv.dead() is not None
    assert text in D.start_error(steps) and text in json.dumps(host.wrote["vllm-start-failure-t-1.json"])


def test_a_failed_install_says_why(host):
    (Path(host.out_dir) / D.HOME / "installed.json").unlink()
    steps = []
    srv = D.Server(host, dict(GEN, vllm_pip=["--no-such-option"], install_timeout_s=60), steps, "t1")
    assert srv.install() is False and steps[0]["step"] == "vllm_install" and steps[0]["ok"] is False


# ------------------------------------------------------------------------------------------------ where it may reach
def test_the_engine_imports_no_study_or_step_code():
    allowed = {"nm_exp_agent", "nm_orders", "nm_draw_server"}
    for name in ("nm_draw.py", "nm_draw_server.py"):
        for node in ast.walk(ast.parse((CORE / name).read_text())):
            names = [a.name for a in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else []
            module = getattr(node, "module", None) or ""
            for n in names:
                full = f"{module}.{n}" if module else n
                if "interplab" in full or n.startswith("nm_"):
                    assert n in allowed, (name, full)


def test_the_files_import_flat_as_on_a_host(tmp_path):
    host_dir = Path(nm_orders.__file__).parent
    for p in (CORE / "nm_draw.py", CORE / "nm_draw_server.py", host_dir / "nm_exp_agent.py", host_dir / "nm_orders.py"):
        shutil.copy(p, tmp_path)
    code = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {str(tmp_path)!r})
        import nm_draw, nm_draw_server
        assert nm_draw.O.__name__ == "nm_orders" and "torch" not in sys.modules and "vllm" not in sys.modules""")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_the_start_step_keeps_what_the_servers_log_says_each_part_took(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("INFO x Loading weights took 21.37 seconds\nnoise\nINFO Model loading took 61.0370 GiB and 24.1 seconds\n"
                   "INFO Graph capturing finished in 18 secs, took 1.9 GiB\nINFO init engine (profile, create kv cache, warmup model) took 41.2 seconds\n")
    assert [p.split(" took")[0].split(" in ")[0] for p in D.start_parts(str(log))] == [
        "Loading weights", "Model loading", "Graph capturing finished", "init engine (profile, create kv cache, warmup model)"]
    assert D.start_parts(str(tmp_path / "none")) == []
