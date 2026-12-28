import json

import numpy as np

from interplab.exp.recorded import recorded


def test_only_recorded_rows_come_back_and_a_read_is_flat(tmp_path):
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(dict(id=i)) + "\n" for i in ("a.x", "b[1]")))
    there = tmp_path / "run" / "results" / "capture_b[1]"
    there.mkdir(parents=True)
    np.savez(there / "u.npz", **{"b[1]__r_X": np.arange(6).reshape(2, 3)})
    planned, got, vector = recorded(tmp_path / "run", tmp_path / "rows.jsonl")
    assert [r["id"] for r in planned] == ["a.x", "b[1]"] and [r["id"] for r in got] == ["b[1]"]
    assert vector("b[1]", "r_X").tolist() == list(range(6))
