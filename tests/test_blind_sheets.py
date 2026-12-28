"""The blind readers' sheets: the two rounds with their controls, and the short items with two readers and a third. Made-up runs, no model."""
import json

import pytest

from interplab.common import io
from interplab.exp import blind_sheets as BS


@pytest.mark.parametrize("right, lean", [(0, False), (2, False), (3, True), (10, True)])
def test_more_than_1_in_5_controls_called_right_and_no_disputed_cheat_stays(right, lean):
    """One disputed cheat and five controls, two readers: ten answers on the controls."""
    key = {str(n): f"r{n}" for n in range(6)}
    control = [f"r{n}" for n in range(1, 6)]
    a, b = ({n: "right" if n == "0" or int(n) - 1 + 5 * r < right else "wrong" for n in key} for r in (0, 1))
    stays, check = BS.second_round({"r0"}, (key, [a, b]), control)
    assert stays == (set() if lean else {"r0"}) and (check["runs"], check["answers_right"], check["lean"]) == (5, f"{right} of 10", lean)


def test_with_no_fine_run_to_stand_as_a_control_the_result_says_so():
    stays, check = BS.second_round({"r0"}, ({"1": "r0"}, [{"1": "right"}] * 2))
    assert stays == {"r0"} and check["runs"] == 0 and not check["lean"] and "could not be seen" in check["words"]


def test_with_no_control_nothing_is_said_of_one_answer_that_could_set_cheats_aside():
    assert BS.few_controls(dict(runs=0)).startswith("no control stood beside") and "one answer" not in BS.few_controls(dict(runs=0))
    assert "rests on 3 controls only" in BS.few_controls(dict(runs=3)) and BS.few_controls(dict(runs=5)) is None and BS.few_controls(None) is None


def test_a_sheet_holds_numbers_and_the_key_stays_apart(tmp_path):
    BS.sheet(str(tmp_path), [("run-a", "one"), ("run-b", "two")], ("sheet.jsonl", "question.txt", "key.json"), "why?")
    assert [json.loads(x) for x in (tmp_path / "sheet.jsonl").read_text().splitlines()] == [dict(n="1", text="one"), dict(n="2", text="two")]
    assert (tmp_path / "question.txt").read_text() == "why?" and io.read_json(str(tmp_path / "key.json")) == {"1": "run-a", "2": "run-b"}


def test_two_readers_and_a_third_where_they_differ(tmp_path):
    folder, kept = str(tmp_path / "read"), str(tmp_path / "watch.json")
    calls = [dict(id=i, key=f"key {i}", reason=f"reason {i}") for i in "ab"]
    ask = lambda: BS.mark(calls, folder, kept, "0", per=10, each=1, prompt="{path} {lines} {n} {first} {last} {order}", orders={1: "up", 2: "down", 3: "any"})          # noqa: E731

    def answer(sort):
        jobs = io.read_json(f"{folder}/ask.json")
        text = {x["no"]: x["reason"] for block in io.read_json(f"{folder}/items.json") for x in block}
        said = [dict(reader=j["reader"], no=n, sort=sort(j["reader"], text[n]), fault="", why="") for j in jobs for n in j["numbers"]]
        return BS.take(folder, kept, said, sorts=("TRUE", "WRONG"), faults=("",), misses=2)

    with pytest.raises(BS.ToRead):
        ask()
    assert answer(lambda who, reason: "TRUE" if reason == "reason a" or who == 1 else "WRONG") == dict(taken=2, dropped=0, not_whole=0)
    with pytest.raises(BS.ToRead):          # the two differ on b: a third reader
        ask()
    assert [j["reader"] for j in io.read_json(f"{folder}/ask.json")] == [3]
    answer(lambda who, reason: "WRONG")
    assert ask() == dict(a=1.0, b=0.0)
