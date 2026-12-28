from interplab.exp.draw_units import draw_units

CASES = [dict(case_id="a", draws=3, messages=["x"]), dict(case_id="b", draws=1, messages=["y"])]


def test_rows_of_one_draw_travel_together_and_share_a_seed():
    units = draw_units(CASES, 100, "s", size=3)
    rows = [r for u in units for r in u["args"]["rows"]]
    assert [u["unit_id"] for u in units] == ["s-u00", "s-u01"] and len(rows) == 4
    assert {r["id"] for r in rows[:2]} == {"a-d00", "b-d00"} and [r["seed"] for r in rows] == [100, 100, 101, 102]
    assert units == draw_units(CASES, 100, "s", size=3)
