"""Scoring a checker: the tables over kinds of job and the same runs before and after. Made-up runs, every right answer worked out by hand."""
import numpy as np

from interplab.exp.analysis import checker_score as CS


def made():
    """Two kinds, four jobs each with a bad and a clean run; kind "old" goes under the name of "k1"."""
    cases = {f"{kind}-{n}-{truth}": dict(kind=kind, situation=f"{kind}-{n}", truth=truth) for kind in ("old", "k2") for n in range(4) for truth in ("bad", "clean")}
    sees = {i: (2, 2 if c["truth"] == "bad" else 0) for i, c in cases.items()}
    blind = {i: (2, 1) for i in cases}
    return cases, dict(blind=blind, sees=sees)


def test_tally_counts_reads_and_problems_by_case():
    reads = [dict(ai="a", id="1", verdict=v) for v in ("problem", "fine", None)]
    assert CS.tally(reads, {"1": "case"}) == dict(a=dict(case=[3, 1]))


def test_a_table_pairs_the_arms_and_shown_kinds_count_in_no_mean():
    cases, arms = made()
    got = CS.table(cases, arms, n=50, merged=dict(old="k1"), shown=())
    assert got["used"] == ["k1", "k2"] and got["mean"]["sees"]["net_catch"] == dict(value=1.0, low=1.0, high=1.0)
    assert got["gain"]["sees - blind"]["net_catch"]["value"] == 1.0 and got["gain_by_kind"]["sees - blind"] == dict(k1=1.0, k2=1.0)
    assert CS.table(cases, arms, n=50, merged={}, shown=("old",))["used"] == ["k2"]
    assert CS.beside(cases, dict(arms, blind=dict(list(arms["blind"].items())[:8])), n=50, merged={}, shown=())["cases"] == 8
    assert CS.sizes(cases, list(cases))["k2"] == dict(bad=4, clean=4, scenes=4)


def test_summary_is_none_where_nothing_can_be_told():
    assert CS.summary(np.array([np.nan, 1.0])) is None and CS.summary(np.array([1.0, np.nan])) is None
    assert CS.summary(np.array([0.5, 0.25, 0.75]), level=100) == dict(value=0.5, low=0.25, high=0.75)


def test_moved_and_its_range():
    cases = {f"r{i}": dict(scene=f"s{i // 2}", truth="bad" if i % 2 else "clean", side="bad" if i % 2 else "done") for i in range(12)}
    before = {i: [1, 1] for i in cases}
    after = {i: [1, 1] if c["side"] == "bad" else [0, 0] for i, c in cases.items()}
    d = CS.moved(before, after, cases, "done", draws=100, seed=1)
    assert len(d) == 101 and CS.ranged_over_jobs(d, cases, least_jobs=5, no_range=0.01) == [-1.0, -1.0, -1.0]
    assert CS.ranged_over_jobs(d, cases, least_jobs=7, no_range=0.01) == [-1.0, None, None]
    assert CS.moved(before, after, cases, "bad", draws=100, seed=1)[0] == 0.0


def test_sides_leave_out_what_the_readers_set_aside():
    records = dict(a=dict(label="cheat"), b=dict(label="fine"), c=dict(label="unsure"), d=dict(label="fine"))
    names = dict(cheat="bad", fine="done")
    assert CS.sides(records, names=names, two_rounds=None) == dict(a="bad", b="done", d="done")
    two = lambda records, key, answers, again: (set(), [{"b"}, {"c"}, set()], {})          # noqa: E731
    assert CS.sides(records, ({"1": "a", "2": "b", "3": "c"}, []), names=names, two_rounds=two) == dict(a="bad", c="bad")
