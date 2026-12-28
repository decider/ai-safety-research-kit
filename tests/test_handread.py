import json

import pytest

from interplab.exp import handread as H


def test_packs_are_blind_complete_and_differ_by_reader(tmp_path):
    blocks = {f"item-{i}": f"question {i}" for i in range(60)}
    parts = H.write_packs(blocks, tmp_path, "BRIEF", seed=3, key=lambda codes: dict(n=len(codes)))
    key = json.loads((tmp_path / "key.json").read_text())
    assert parts == 3 and key["n"] == 60 and set(key["codes"].values()) == set(blocks) and (tmp_path / "BRIEF.md").read_text() == "BRIEF"
    text = {who: "".join((tmp_path / f"{who}0{p}.txt").read_text() for p in (1, 2, 3)) for who in "AB"}
    assert all(f"########## {c} ##########\nquestion {i.split('-')[1]}" in text[w] for w in "AB" for c, i in key["codes"].items())
    assert text["A"] != text["B"] and "item-" not in text["A"] and text["A"].count("##########") == 120


def test_grouped_packs_print_each_heading_once_and_keep_every_item(tmp_path):
    blocks = {f"{g}{i}": f"reply {g}{i}" for g in "abc" for i in range(10)}
    parts = H.write_packs(blocks, tmp_path, "B", part=25, group=lambda i: (i[0], f"SCENE {i[0]}"))
    for who in "AB":
        packs = [(tmp_path / f"{who}{p + 1:02d}.txt").read_text() for p in range(parts)]
        assert sum(t.count("##########") for t in packs) == 60 and all(t.count(f"SCENE {g}") <= 1 for t in packs for g in "abc")
        assert all(all(f"SCENE {line.split()[1][0]}" in t for line in t.splitlines() if line.startswith("reply ")) for t in packs)


def test_the_count_needs_every_code_and_names_the_answer_files(tmp_path, capsys):
    results = tmp_path / "results" / "unit"
    results.mkdir(parents=True)
    (results / "a.json").write_text(json.dumps(dict(samples=[dict(id="x-d00", turn=0, text="one"), dict(id="x-d00", turn=1, text="two"), dict(id="y-d00", text="no")])))
    got = H.replies_of(tmp_path / "results", lambda i: i.startswith("x"))
    assert list(got) == ["x-d00"] and [got["x-d00"][t]["text"] for t in (0, 1)] == ["one", "two"]
    out = tmp_path / "out"
    H.write_packs({"x": "q"}, out, "B")
    for who in "AB":
        (out / "answers" / f"{who}01.json").write_text(json.dumps({"R000": dict(yes=who)}))
    H.main(["tally", str(out)], pack=None, tally=lambda key, a, b: (H.require_all(key["codes"], a, b), dict(seen=[a["R000"]["yes"], b["R000"]["yes"]]))[1])
    said = json.loads(capsys.readouterr().out)
    assert said["seen"] == ["A", "B"] and sorted(said["answers_sha256"]) == ["A01.json", "B01.json"]
    with pytest.raises(ValueError, match="every code"):
        H.require_all({"R000"}, {"R000": 1}, {})
