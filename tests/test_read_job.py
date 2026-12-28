"""The reading job's shared steps: numbers that hide the order, a job folder with its checksums, the start command, its guards, and the answers that come home."""
import json

import pytest

from interplab.common import io
from interplab.exp import read_job as RJ
from interplab.host.nm_orders import sha256_file

CASES = [dict(id=f"c{i}", side=i % 2) for i in range(6)]


def test_numbers_hide_the_order_and_the_seed_fixes_them():
    a = RJ.numbers(CASES, 3)
    assert a == RJ.numbers(CASES[::-1], 3) and sorted(a.values()) == [f"c{i:04d}" for i in range(6)] and a != RJ.numbers(CASES, 4)
    assert [n for n, _ in RJ.numbered(CASES, "r", 3)][0] == "r0000"


def test_a_draw_takes_each_group_in_turn():
    import random
    got = RJ.draw(CASES, 4, "x", group=lambda c: (c["side"],), rnd=lambda *x: random.Random("|".join(map(str, x))))
    assert sorted(c["side"] for c in got) == [0, 0, 1, 1]


def made(tmp_path, wall=5):
    src = tmp_path / "code.py"
    src.write_text("pass\n")
    job = tmp_path / "m1" / "job"
    inputs = RJ.fill(str(job), {"q.jsonl": [dict(id="c0000")]}, {str(src): "host.py"})
    assert inputs == {"q.jsonl": sha256_file(str(job / "q.jsonl"))} and (job / "q.jsonl").read_text() == RJ.lines_of([dict(id="c0000")])
    io.write_json(str(tmp_path / "m1" / "settings.json"), dict(inputs=inputs, wall_minutes=wall))
    return {str(src): "host.py"}


def command(folder, session, limit, files, fetch, wait):
    return RJ.start_command(folder, session, limit, files, fetch, wait, machine="card", hourly=6.0, setup="true", last="echo done")


def line(tmp_path, job_files, spent=None, cap=2.0, wall=5):
    return RJ.start_line(str(tmp_path), "runs/x", dict(wall=wall, limit=10), spent, cap, 60, job_files, "config.json", hourly=6.0, fetch=["a*"], command=command)


def test_the_start_line_and_what_stops_it(tmp_path):
    job_files = made(tmp_path)
    cmd = line(tmp_path, job_files)
    assert cmd[cmd.index("--upload") + 1].endswith("q.jsonl") and cmd[-2:] == ["--fetch", "a*"] and cmd[cmd.index("--max-minutes") + 1] == "10"
    for why, kw in (("has run", dict(spent=1.0)), ("could reach", dict(cap=0.5)), ("Make it anew", dict(wall=6))):
        with pytest.raises(SystemExit, match=why):
            line(tmp_path, job_files, **kw)


def test_what_comes_home_is_joined_and_the_key_stays(tmp_path, capsys):
    for m in (1, 2):
        (tmp_path / f"h{m}").mkdir()
        (tmp_path / f"h{m}" / "reads_t__000.jsonl").write_text(json.dumps(dict(m=m)) + "\n")
    io.write_json(str(tmp_path / "h1" / "end.json"), dict(ok=True))
    RJ.home(str(tmp_path), [str(tmp_path / "h1"), str(tmp_path / "h2")], "end.json")
    assert [r["m"] for r in RJ.rows(str(tmp_path / "home"), "t")] == [1, 2] and "cut off" in capsys.readouterr().out
    RJ.keep_at_home(str(tmp_path), {"c0000": "c1"}, CASES)
    assert io.read_json(str(tmp_path / "ids.json")) == {"c0000": "c1"} and list(io.read_jsonl(str(tmp_path / "cases.jsonl"))) == CASES
