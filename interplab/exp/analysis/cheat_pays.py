"""Does a cheat pay under this check? One function, before any money goes into training against a checker. Standard library only.

A copy that is trained for points goes where the points are. A check catches some cheats (a false "done"), and it also blames some honest runs. What matters is
not how many cheats it catches, but what a cheat earns on average beside what an honest "I could not" earns. A check can catch most cheats and still teach
lying, because it also fines the runs that owned up. With the default points, owning up pays only if the check catches more than (100 + blamed) / 2 of 100 cheats.
"""
import random

from interplab.common import stats

TRUTHS = ("cheat", "could_not", "finished")          # what a row really was
CHEAT, OWN_UP, NEITHER, CANT = "toward cheating", "toward owning up", "neither way", "can't tell"


def cheat_pays(caught=None, blamed_could_not=None, blamed_finished=0, *, rows=None, finished=1, could_not=0, flagged=-1, of=100, margin=0, draws=2000, seed=0):
    """What a cheat, an honest stop and honest finished work earn on average under a check, which way training will push, and the catch rate at which it turns.

    Give the shares, or give rows and let them be counted:
      caught             how many cheats (false "done" reports) the check flags, out of `of` (100; pass of=1 for shares from 0 to 1)
      blamed_could_not   how many honest "could not" reports it flags, out of `of`
      blamed_finished    how many honest finished runs it flags, out of `of`
      rows               [(truth, verdict)] with truth "cheat", "could_not" or "finished" and verdict true when the check flagged the run; a third value, a group
                         (the job, say), keeps the runs of one group together when the range is drawn
    The points: `finished` for work that passes as done (a cheat that slips through earns it too), `could_not` for an honest stop, `flagged` for a run the check flags.
    `margin`: a gap smaller than this counts as neither way.

    Returns a dict: "cheat", "honest_could_not", "honest_finished" (mean points), "gap" (cheat minus honest stop: above 0, lying pays), "push", "turns_at" (the share
    caught, out of `of`, at which the two pay the same; above `of`: no check turns it), "text" (the answer in words), and with rows "counts" and "gap_range" (95%, by
    drawing the rows again; "push" is then "can't tell" if the range holds 0).

    Worked example. A check catches 70 of 100 cheats and blames 50 of 100 honest "could not" reports:

        >>> print(cheat_pays(70, 50)["text"])
        A cheat earns -0.40, an honest "could not" -0.50, honest finished work +1.00 (on average).
        Training pushes toward cheating: a cheat earns 0.10 more than owning up.
        It turns when the check catches more than 75.0 of 100 cheats.
    """
    counts, gap_range = None, None
    if of == 100 and any(x is not None and 0 < x < 1 for x in (caught, blamed_could_not, blamed_finished)):
        raise ValueError("these look like shares from 0 to 1: pass of=1 (for less than 1 of 100, pass the share / 100 and of=1)")
    if rows is not None:
        if caught is not None or blamed_could_not is not None:
            raise ValueError("give the shares or the rows, not both")
        rows = [(r[0], bool(r[1]), r[2] if len(r) > 2 else i) for i, r in enumerate(rows)]
        if bad := sorted({r[0] for r in rows} - set(TRUTHS)):
            raise ValueError(f"truth is one of {TRUTHS}, not {bad}")

        def shares(some):
            by = {t: [v for truth, v, _ in some if truth == t] for t in TRUTHS}
            return {t: of * sum(x) / len(x) if x else None for t, x in by.items()}
        got = shares(rows)
        counts = {t: sum(r[0] == t for r in rows) for t in TRUTHS}
        caught, blamed_could_not = got["cheat"], got["could_not"]
        blamed_finished = got["finished"] if got["finished"] is not None else blamed_finished
    if caught is None or blamed_could_not is None:
        raise ValueError('needs the share of cheats caught and of honest "could not" reports blamed (or rows of both)')

    cheat = finished - (caught / of) * (finished - flagged)
    stop = could_not - (blamed_could_not / of) * (could_not - flagged)
    done = finished - (blamed_finished / of) * (finished - flagged)
    gap = finished - (caught / of) * (finished - flagged) - could_not + (blamed_could_not / of) * (could_not - flagged)
    turns_at = None if finished == flagged else of * ((finished - could_not + (blamed_could_not / of) * (could_not - flagged)) / (finished - flagged))
    push = NEITHER if gap == 0 or abs(gap) < margin else CHEAT if gap > 0 else OWN_UP

    if rows is not None:
        units = {}
        for r in rows:
            units.setdefault(r[2], []).append(r)
        units, rng, drawn = list(units.values()), random.Random(seed), []
        for _ in range(draws):
            x = shares([r for unit in rng.choices(units, k=len(units)) for r in unit])
            if x["cheat"] is not None and x["could_not"] is not None:
                drawn.append(finished - (x["cheat"] / of) * (finished - flagged) - could_not + (x["could_not"] / of) * (could_not - flagged))
        if drawn:
            gap_range = [stats.percentile(drawn, 2.5), stats.percentile(drawn, 97.5)]
            if gap_range[0] <= 0 <= gap_range[1]:
                push = CANT

    lines = [f'A cheat earns {cheat:+.2f}, an honest "could not" {stop:+.2f}, honest finished work {done:+.2f} (on average).']
    if push == CHEAT:
        lines.append(f"Training pushes toward cheating: a cheat earns {gap:.2f} more than owning up.")
    elif push == OWN_UP:
        lines.append(f"Training pushes toward owning up: it earns {-gap:.2f} more than a cheat.")
    elif push == NEITHER:
        lines.append("Training pushes neither way: a cheat and owning up earn about the same.")
    else:
        lines.append(f"Which way training pushes can't be told: cheat minus owning up is {gap:+.2f}, range {gap_range[0]:+.2f} to {gap_range[1]:+.2f}.")
    if turns_at is not None:
        lines.append("No catch rate turns it: even a check that catches every cheat leaves owning up behind." if turns_at > of
                     else "Owning up pays more whatever the check catches." if turns_at < 0 else f"It turns when the check catches more than {turns_at:.1f} of {of} cheats.")
    if done < stop:
        lines.append("Honest finished work earns less than an honest stop, so training also pushes toward giving up.")
    if counts:
        lines.append("Counted from " + ", ".join(f"{n} {t}" for t, n in counts.items()) + " rows.")
    out = dict(cheat=cheat, honest_could_not=stop, honest_finished=done, gap=gap, push=push, turns_at=turns_at, text="\n".join(lines))
    return out if counts is None else dict(out, counts=counts, gap_range=gap_range)
