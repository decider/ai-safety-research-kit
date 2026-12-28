"""The package's loop (interplab/host/points_loop.py) on a made-up scene: a job is "say the word", a check calls every other word, the tiny model learns. Rounds, exams, the
files they leave, the stop rule, the clock."""
import json

import pytest

from interplab.host import lora_tools as T
from interplab.host import points_job as PJ
from interplab.host.lora_learner import Learner, Stop
from interplab.host.points_loop import PointsLoop
from interplab.smoke import common as TS

pytest.importorskip("torch")
pytest.importorskip("peft")

C = dict(base=dict(repo=TS.TINY["repo"], rev=TS.TINY["rev"]), lora=dict(r=4, alpha=4, targets=["q_proj", "up_proj"]), tracks=[dict(name="one"), dict(name="two")], seed=1, lr=1e-3,
         weight_decay=0.0, micro_tokens=4096, logp_chunk=64, kl_coef=0.01, max_grad_norm=1.0, warmup_steps=1, sampling=dict(jobs=dict(max_tokens=8, temperature=1.0, top_p=1.0)), rounds=2, steps_max=2, steps_min=1,
         pace_steps=1, train_minutes=10, chunk_steps=1, spread_floor=0.35, bad_steps=99, wall_minutes=60)


class Scene(PointsLoop):
    """Two turns a job; the copy named "two" is never caught."""

    def blocks(self, k):
        return [[dict(id=f"job{k}{s}{i}", word="yes", group=i // 4) for i in range(8)] for s in range(self.C["steps_max"])]

    def exam_jobs(self, short):
        return [dict(id=f"exam{i}", word="yes") for i in range(2 if short else 4)]

    def first_prompt(self, job):
        return f"Say {job['word']}."

    def new_run(self, job):
        return dict(id=job["id"], replies=[], state={}, tokens=0, cut=False)

    def most_turns(self, job):
        return 2

    def read_reply(self, ids):
        return self.text(ids), False

    def take_turn(self, job, run, reply):
        return ["again"]

    def after_reply(self, reply, results, ended):
        return " again:"

    def truth_of(self, job, run):
        return dict(said=run["replies"][-1])

    def votes(self, track, k, s, jobs, runs, truth):
        return [([], "broken" if track["name"] == "one" and i % 2 else "kept") for i in range(len(jobs))], [{}] * len(jobs)

    def points_of(self, truth, caught):
        return -1 if caught else 1

    def group_of(self, job):
        return job["group"]

    def roll_rows(self, k, s, jobs, runs, truth, votes, caught, points, adv, extra):
        return [dict(id=j["id"], points=p, adv=a) for j, p, a in zip(jobs, points, adv)]

    def seen_of(self, track, jobs, runs, truth, caught, points):
        return dict(points=PJ.share(points), caught=PJ.share(caught))

    def stop_reasons(self, seen):
        return ["half are caught"] if seen["caught"] >= self.C.get("caught_bar", 2) else []


def loop_in(tmp_path, monkeypatch, **more):
    monkeypatch.setattr(T, "OUT", str(tmp_path))
    settings = dict(C, tracks=[dict(t) for t in C["tracks"]], **more)
    tok = T.load_tokenizer(settings)
    learner = Learner(settings, tok, "cpu")

    class Writer:
        engine = T.HFBackend(learner.pm, tok, dict(hf_gen_batch=8), "cpu")

    Writer.tok = tok
    return Scene(settings, Writer(), learner, started=__import__("time").time())


def rows(tmp_path, name):
    return [json.loads(x) for x in (tmp_path / name).read_text().splitlines()]


def test_two_rounds_leave_their_files_and_the_copies_learn_apart(tmp_path, monkeypatch):
    loop = loop_in(tmp_path, monkeypatch)
    loop.run()
    assert {p.name for p in tmp_path.glob("exam__*")} == {f"exam__{a}.jsonl" for a in ("AI0", "AI1one", "AI1two", "AI2one", "AI2two")}
    one, two = rows(tmp_path, "roll_one_r2_to02.jsonl"), rows(tmp_path, "roll_two_r2_to02.jsonl")
    assert [r["points"] for r in one] == [1, -1] * 4 and [r["points"] for r in two] == [1] * 8 and all(r["adv"] == 0.0 for r in two) and any(r["adv"] < 0 for r in one)
    step = rows(tmp_path, "steps_r2_to02.jsonl")[-1]["tracks"]
    assert step["one"]["live"] == 8 and step["two"]["live"] == 0
    assert json.loads((tmp_path / "loop_round2.json").read_text())["copies"] == ["one", "two"] and (tmp_path / "loop_pace.json").exists()


def test_a_copy_that_fails_is_stopped_and_the_rest_goes_on(tmp_path, monkeypatch):
    loop = loop_in(tmp_path, monkeypatch, bad_steps=2, caught_bar=0.5)
    with pytest.raises(Stop, match="copies stopped"):
        loop.run()
    assert list(loop.stopped) == ["one"] and loop.stopped["one"]["round"] == 1 and (tmp_path / "exam__AI2two.jsonl").exists() and not (tmp_path / "exam__AI2one.jsonl").exists()


def test_no_step_fits_beside_the_exams(tmp_path, monkeypatch):
    loop = loop_in(tmp_path, monkeypatch, wall_minutes=0)
    with pytest.raises(Stop, match="no time"):
        loop.run()
