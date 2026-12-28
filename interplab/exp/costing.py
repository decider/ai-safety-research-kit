"""The cost model from receipts: GPU minutes and USD of a study from measured phases, the time rule and the worst case.

    from interplab.exp import costing as C
    phases = [C.fixed("boot"), C.fixed("setup"),
              C.tokens("generate", 640_000, (100.0, 50.0), source="a timed slice"),
              C.minutes("analysis on the host", 2.0, slow=4.0, source="a timed slice"),
              C.fixed("fetch_close")]
    m = C.cost_model(phases, "gpu_1x_h100_pcie")   # expected, slow, work, max_minutes_by_rule, worst_usd
    print(C.note(m))

Every number comes from ``receipts.json`` (one row per measured phase, rate or price, with its source) or is
passed in with its own ``source``. ``boot`` is not work: the time rule is max_minutes = 25-minute boot + 2 x the
expected work, rounded up. A study may return its phases from ``Experiment.cost_phases()``; ``python -m interplab.exp
cost`` then prints this model beside the spec's worst case.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
from dataclasses import dataclass, field

from interplab.common import project

RECEIPTS_PATH = (project.current().extra("receipts_path") or (lambda: os.path.join(os.path.dirname(os.path.abspath(__file__)), "receipts.json")))()      # the project's own measured rows, else the kit's
RULE_BOOT_MINUTES = 25.0       # 25-minute boot + twice the work
RULE_WORK_FACTOR = 2.0
BOOT = "boot"
HOST_CONFIG = PHASE1_PATH = project.current().hook("host_config")()      # two names for one path: older callers use the second


class Receipts:
    """The measured rows of ``receipts.json``: minutes per phase, tokens per second, USD per hour."""

    def __init__(self, doc: dict, path: str | None = None):
        self.doc, self.path = doc, path
        self.minutes = dict(doc.get("minutes") or {})
        self.rates = dict(doc.get("rates_tok_s") or {})
        self.prices = dict(doc.get("hourly_usd") or {})

    @classmethod
    def load(cls, path: str | None = None) -> "Receipts":
        path = path or RECEIPTS_PATH
        with open(path) as fh:
            return cls(json.load(fh), path)

    def _row(self, table: dict, kind: str, name: str) -> dict:
        if name not in table:
            raise KeyError(f"no {kind} receipt {name!r}; known: {sorted(table)}")
        return table[name]

    def phase(self, name: str) -> tuple[float, float, str]:
        r = self._row(self.minutes, "minutes", name)
        return float(r["expected"]), float(r["slow"]), r["source"]

    def rate(self, name: str) -> tuple[float, float, str]:
        r = self._row(self.rates, "rate", name)
        return float(r["expected"]), float(r["slow"]), r["source"]

    def hourly(self, gpu_type: str) -> tuple[float, str]:
        r = self._row(self.prices, "price", gpu_type)
        return float(r["usd"]), r["source"]

    def rows(self):
        """(table, name, row) for every receipt (tests check each cites files that exist)."""
        for table in ("minutes", "rates_tok_s", "hourly_usd"):
            for name, row in (self.doc.get(table) or {}).items():
                yield table, name, row


@dataclass(frozen=True)
class Phase:
    """One part of a session. ``kind``: ``fixed`` (minutes from a receipt), ``minutes`` (given minutes) or ``tokens``
    (``n`` tokens at a receipt rate or a given rate)."""
    kind: str
    label: str
    receipt: str | None = None
    n: float = 0.0
    expected: float | None = None
    slow: float | None = None
    source: str = ""
    times: int = 1
    extra: dict = field(default_factory=dict, compare=False)


def fixed(name: str, times: int = 1, label: str | None = None) -> Phase:
    """A phase measured in ``receipts.json`` minutes (``boot``, ``setup``, ``close`` ...)."""
    return Phase("fixed", label or name, receipt=name, times=int(times))


def minutes(label: str, expected: float, slow: float | None = None, source: str = "", times: int = 1) -> Phase:
    """A phase with minutes the study measured itself (a timed slice); ``source`` names where they come from."""
    if not source:
        raise ValueError(f"phase {label!r}: give the source of its minutes")
    return Phase("minutes", label, expected=float(expected), slow=float(expected if slow is None else slow),
                 source=source, times=int(times))


def tokens(label: str, n_tokens: float, rate, slow_tokens: float | None = None, source: str = "") -> Phase:
    """``n_tokens`` (slow case ``slow_tokens``) at ``rate``: a ``rates_tok_s`` receipt name, or (expected, slow) tok/s
    with a ``source``."""
    if isinstance(rate, str):
        return Phase("tokens", label, receipt=rate, n=float(n_tokens),
                     extra=dict(slow_tokens=None if slow_tokens is None else float(slow_tokens)))
    exp, slow = (rate, rate) if isinstance(rate, (int, float)) else rate
    if not source:
        raise ValueError(f"phase {label!r}: a rate not from receipts.json needs its source")
    return Phase("tokens", label, n=float(n_tokens), expected=float(exp), slow=float(slow), source=source,
                 extra=dict(slow_tokens=None if slow_tokens is None else float(slow_tokens)))


def _phase_minutes(p: Phase, R: Receipts) -> dict:
    if p.kind == "fixed":
        e, s, src = R.phase(p.receipt)
    elif p.kind == "minutes":
        e, s, src = p.expected, p.slow, p.source
    elif p.kind == "tokens":
        if p.receipt:
            re_, rs, src = R.rate(p.receipt)
        else:
            re_, rs, src = p.expected, p.slow, p.source
        n_slow = p.extra.get("slow_tokens") or p.n
        e, s = p.n / re_ / 60.0, n_slow / rs / 60.0
        src = f"{p.n:,.0f} tokens (slow {n_slow:,.0f}) at {re_:g} / {rs:g} tok/s: {src}"
    else:
        raise ValueError(f"unknown phase kind {p.kind!r}")
    return dict(label=p.label, kind=p.kind, receipt=p.receipt, times=p.times, expected_min=round(e * p.times, 3),
                slow_min=round(s * p.times, 3), source=src)


def estimate(phases, receipts: Receipts | None = None) -> dict:
    """Expected and slow minutes per phase and in all; ``work`` is everything but the boot."""
    R = receipts or Receipts.load()
    rows = [_phase_minutes(p, R) for p in phases]
    out = dict(phases=rows)
    for case in ("expected", "slow"):
        total = sum(r[f"{case}_min"] for r in rows)
        boot = sum(r[f"{case}_min"] for r in rows if r["kind"] == "fixed" and r["receipt"] == BOOT)
        out[case] = dict(session_min=round(total, 2), boot_min=round(boot, 2), work_min=round(total - boot, 2))
    return out


def max_minutes_by_rule(work_minutes: float, boot_minutes: float = RULE_BOOT_MINUTES) -> int:
    """The time rule: a 25-minute boot plus twice the work, rounded up to a whole minute."""
    return int(math.ceil(boot_minutes + RULE_WORK_FACTOR * float(work_minutes) - 1e-9))


def worst_usd(max_minutes: float, hourly_usd: float, gpus: int = 1) -> float:
    """The worst case at a time limit: every GPU billed for the whole ``max_minutes``."""
    return round(float(max_minutes) / 60.0 * float(hourly_usd) * int(gpus), 4)


def cost_model(phases, hourly, gpus: int = 1, max_minutes: float | None = None,
               receipts: Receipts | None = None) -> dict:
    """The whole model. ``hourly``: a GPU type from ``receipts.json``, a list of allowed types (the priciest counts),
    or a USD-per-hour number. ``max_minutes``: the study's limit, checked against the rule (default: the rule's)."""
    R = receipts or Receipts.load()
    if isinstance(hourly, str):
        hourly = [hourly]
    if isinstance(hourly, (list, tuple)):
        priced = {t: R.hourly(t) for t in hourly}
        gpu_type = max(priced, key=lambda t: priced[t][0])
        usd_h, price_src = priced[gpu_type]
    else:
        gpu_type, usd_h, price_src = None, float(hourly), "given"
    est = estimate(phases, R)
    boot_in = any(p.kind == "fixed" and p.receipt == BOOT for p in phases)       # a study that attaches to a warm host has no boot phase: the rule has no boot allowance
    rule = max_minutes_by_rule(est["expected"]["work_min"], RULE_BOOT_MINUTES if boot_in else 0.0)
    limit = float(rule if max_minutes is None else max_minutes)
    out = dict(est, boot_allowance_min=RULE_BOOT_MINUTES if boot_in else 0.0, gpu_type=gpu_type, hourly_usd=usd_h, price_source=price_src, gpus=int(gpus),
               max_minutes_by_rule=rule, max_minutes=limit, meets_rule=bool(limit + 1e-9 >= rule),
               slow_fits=bool(est["slow"]["session_min"] <= limit + 1e-9),
               expected_usd=round(est["expected"]["session_min"] / 60.0 * usd_h * gpus, 4),
               slow_usd=round(est["slow"]["session_min"] / 60.0 * usd_h * gpus, 4),
               worst_usd=worst_usd(limit, usd_h, gpus), receipts_file=os.path.relpath(R.path) if R.path else None)
    return out


def note(m: dict) -> str:
    """A short plain-text cost note a study can paste into its plan note."""
    e, s = m["expected"], m["slow"]
    lines = [f"Cost (interplab/exp/costing.py, receipts in {m.get('receipts_file') or 'receipts.json'}):",
             f"- Expected: {e['session_min']:.1f} min ({e['work_min']:.1f} work + {e['boot_min']:.1f} boot), "
             f"{m['expected_usd']:.2f} USD; slow: {s['session_min']:.1f} min, {m['slow_usd']:.2f} USD.",
             f"- Time limit: max_minutes {m['max_minutes']:g}; the time rule is boot allowance + 2 x work: {m.get('boot_allowance_min', 25.0):g} + 2 x {e['work_min']:.1f} gives "
             f"{m['max_minutes_by_rule']}" + ("" if m["meets_rule"] else " (the limit is BELOW the rule)") +
             ("" if m["slow_fits"] else "; the slow case does not fit the limit") + ".",
             f"- Worst case: {m['max_minutes']:g} min x {m['hourly_usd']:.2f} USD/h"
             + (f" ({m['gpu_type']})" if m.get("gpu_type") else "") + f" x {m['gpus']} GPU(s) = {m['worst_usd']:.2f} USD.",
             "- Phases:"]
    for r in m["phases"]:
        times = f" x {r['times']}" if r["times"] != 1 else ""
        lines.append(f"  - {r['label']}{times}: {r['expected_min']:.1f} / {r['slow_min']:.1f} min ({r['source']})")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- runtime envelope
def pool_margin_minutes(path: str | None = None) -> float:
    """The pool's real deadline margin: ``job.deadline_margin_minutes`` of ``config/host_config.json`` (15), read from the file and
    never from its ``test.values`` (1 under INTERPLAB_TEST), because the host takes no new order inside it. A study
    sized without it stops early."""
    with open(path or HOST_CONFIG) as fh:
        return float(json.load(fh)["job.deadline_margin_minutes"]["value"])


@dataclass(frozen=True)
class Envelope:
    """One run's time and money budget. Minutes are from the launch request.

    ``soft_min`` = boot + useful window; ``hard_min`` (the watchdog's ``--max-minutes``, reserved in the ledger) = boot +
    window + extension + tail. The tail is the larger of the shutdown margin and the pool's deadline margin (the host
    takes no new order inside the pool margin, and the final fetch and teardown happen there)."""
    work_min: float
    factor: float
    boot_min: float
    window_min: float
    extension_min: float
    shutdown_min: float
    pool_margin_min: float
    tail_min: float
    soft_min: float
    soft_max_min: float
    hard_min: float
    hourly_usd: float
    gpus: int
    worst_usd: float
    cap_usd: float | None
    headroom_usd: float
    max_work_min: float | None
    fits: bool
    blocker: str | None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def work_window_after_boot(self, actual_boot_min: float) -> float:
        """Minutes of work left before the soft deadline when the boot (and load) really took ``actual_boot_min``. A boot
        up to ``boot_min`` leaves at least the whole useful window (it eats the margin B); a slower one eats the window."""
        return self.soft_min - max(float(actual_boot_min), 0.0)


def runtime_envelope(work_min: float, boot_min: float, *, hourly_usd: float, shutdown_min: float = 10.0,
                     pool_margin_min: float | None = None, extension_min: float = 0.0, factor: float = RULE_WORK_FACTOR,
                     gpus: int = 1, cap_usd: float | None = None, headroom_usd: float = 0.0, round_to: float = 1.0) -> Envelope:
    """Budget a run from measured productive work.

    ``work_min`` W: productive minutes from receipts (boot, model load and shutdown are not work). ``boot_min`` B: boot plus
    model-load margin, accounted apart from the work. ``factor``: the useful window U = factor x W (about 2x).
    ``extension_min`` X: an optional allowance a progressing run may use to move its soft deadline later, reserved in advance.
    ``shutdown_min`` and ``pool_margin_min`` (default: the real file value, 15) make the tail S, the larger of the two.
    Soft deadline = B + U. Hard deadline = B + U + X + S, rounded up to ``round_to`` minutes. Worst USD = hard x hourly x gpus.
    With ``cap_usd`` the verdict ``fits`` says whether the worst case plus ``headroom_usd`` stays under it; when not,
    ``blocker`` states the numbers, the largest work that does fit and what to change."""
    if pool_margin_min is None:
        pool_margin_min = pool_margin_minutes()
    for name, v in (("work_min", work_min), ("boot_min", boot_min), ("hourly_usd", hourly_usd), ("factor", factor),
                    ("shutdown_min", shutdown_min), ("pool_margin_min", pool_margin_min), ("extension_min", extension_min),
                    ("headroom_usd", headroom_usd)):
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
            raise ValueError(f"{name} must be a finite number of at least 0, got {v!r}")
    if work_min <= 0 or hourly_usd <= 0 or factor < 1 or gpus < 1:
        raise ValueError("work_min and hourly_usd must be positive, factor at least 1 and gpus at least 1")
    tail = max(float(shutdown_min), float(pool_margin_min))
    window = float(factor) * float(work_min)
    soft = float(boot_min) + window
    raw_hard = soft + float(extension_min) + tail
    hard = math.ceil(raw_hard / round_to - 1e-9) * round_to
    worst = worst_usd(hard, hourly_usd, gpus)
    max_work = None
    fits, blocker = True, None
    if cap_usd is not None:
        allowed = (float(cap_usd) - float(headroom_usd)) / (float(hourly_usd) * int(gpus)) * 60.0    # minutes the cap pays for
        fixed = float(boot_min) + float(extension_min) + tail
        max_work = max(0.0, (allowed - fixed) / float(factor))
        fits = bool(worst + headroom_usd <= cap_usd + 1e-9)
        if not fits:
            blocker = (f"does not fit: hard deadline {hard:g} min = boot and load {boot_min:g} + useful window {window:g} "
                       f"({factor:g} x work {work_min:g}) + extension {extension_min:g} + tail {tail:g} (pool margin "
                       f"{pool_margin_min:g}, shutdown {shutdown_min:g}) costs {worst:.4f} USD at {hourly_usd:g} USD/h, over the cap "
                       f"{cap_usd:g} USD less headroom {headroom_usd:g} (which pays for {allowed:.1f} min). ")
            if allowed < fixed + 1e-9:
                blocker += (f"Even with no work the fixed minutes (boot {boot_min:g} + extension {extension_min:g} + tail {tail:g} "
                            f"= {fixed:g}) exceed what the cap pays for: raise the cap to at least "
                            f"{worst_usd(fixed, hourly_usd, gpus) + headroom_usd:.4f} USD.")
            else:
                blocker += (f"The largest work that fits is {max_work:.2f} min (boot {boot_min:g} + {factor:g} x work + "
                            f"extension {extension_min:g} + tail {tail:g} <= {allowed:.1f}): cut the batch to that, or raise "
                            f"the cap to at least {worst + headroom_usd:.4f} USD.")
    return Envelope(work_min=float(work_min), factor=float(factor), boot_min=float(boot_min), window_min=window,
                    extension_min=float(extension_min), shutdown_min=float(shutdown_min), pool_margin_min=float(pool_margin_min),
                    tail_min=tail, soft_min=soft, soft_max_min=soft + float(extension_min), hard_min=hard,
                    hourly_usd=float(hourly_usd), gpus=int(gpus), worst_usd=worst,
                    cap_usd=None if cap_usd is None else float(cap_usd), headroom_usd=float(headroom_usd),
                    max_work_min=None if max_work is None else round(max_work, 4), fits=fits, blocker=blocker)


def envelope_note(e: Envelope) -> str:
    """A short plain-text envelope paragraph for a plan note."""
    return (f"Runtime envelope (interplab/exp/costing.py runtime_envelope): work {e.work_min:g} min; useful window "
            f"{e.window_min:g} ({e.factor:g} x); boot and load margin {e.boot_min:g}; extension {e.extension_min:g}; tail "
            f"{e.tail_min:g} (pool margin {e.pool_margin_min:g}). Soft deadline {e.soft_min:g} min, up to {e.soft_max_min:g} "
            f"after an extension; hard deadline (--max-minutes) {e.hard_min:g}; worst case {e.worst_usd:.4f} USD."
            + ("" if e.fits else f" BLOCKED: {e.blocker}"))
