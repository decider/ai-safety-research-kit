"""An alarm against its AVERAGE control (random-neuron alarm), unit by unit, with a bootstrap range over units.

The fair comparison: each unit's own value minus the mean of the control runs on that same unit, then the mean over units. Never a count, rank, best or top
percentile of many control runs.

    against_average(alarm, controls, cluster=None)   alarm: {unit: value}; controls: a list of runs, each {unit: value}
"""
from __future__ import annotations

from interplab.common.stats import bootstrap_mean_ci, cluster_bootstrap_diff

DRAWS = 10000


def against_average(alarm, controls, cluster=None, *, draws=DRAWS, seed=0):
    """dict(alarm, control, diff, range, units, runs): means over the units that have the alarm's value and at least one control value (None is no value).

    ``control`` is the mean over units of each unit's mean over runs. ``range`` is the 95% percentile bootstrap of ``diff``: units drawn with replacement, or
    whole clusters when ``cluster`` (unit -> cluster id, a callable) is given. With no such unit every number is None.
    """
    mine = {}
    for unit, value in alarm.items():
        got = [run[unit] for run in controls if run.get(unit) is not None]
        if value is not None and got:
            mine[unit] = (float(value), sum(got) / len(got))
    units = sorted(mine)
    if not units:
        return dict(alarm=None, control=None, diff=None, range=None, units=0, runs=len(controls))
    diffs = [mine[u][0] - mine[u][1] for u in units]
    if cluster is None:
        lo, hi = bootstrap_mean_ci(diffs, draws, seed)
    else:
        got = cluster_bootstrap_diff({u: mine[u][0] for u in units}, {u: mine[u][1] for u in units}, units, cluster, draws, seed)
        lo, hi = got["lo"], got["hi"]
    mean = lambda values: round(sum(values) / len(values), 4)
    return dict(alarm=mean([mine[u][0] for u in units]), control=mean([mine[u][1] for u in units]), diff=mean(diffs), range=[round(lo, 4), round(hi, 4)],
                units=len(units), runs=len(controls))
