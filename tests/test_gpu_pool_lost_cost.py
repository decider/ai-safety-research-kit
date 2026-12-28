"""A host lost before it was reachable is costed from its session receipt, never 0.0. Mocked backend, no network, no sleeps."""
import json
import os

import pytest

from interplab.common import io as cio
from interplab.infra import gpu_pool as GP
from interplab.infra import gpu_pool_toy as TOY
from tests.test_gpu_pool import Rig, quiet, no_leftover_hosts  # noqa: F401  (the autouse fixture comes with the import)
from tests.test_gpu_pool_launch_limit import run_joined


class ReceiptLost(TOY.FirstLost):
    """The first launch gives a dead host whose session folder holds ``receipt`` (a dict, a string written as is, or None for no file)."""

    def __init__(self, *a, folder, receipt, **kw):
        super().__init__(*a, **kw)
        self.folder, self.receipt = folder, receipt

    def session_info(self, run_id):
        info = super().session_info(run_id)
        os.makedirs(self.folder, exist_ok=True)
        info.update(backend="lambda", dir=self.folder)
        if self.receipt is not None:
            with open(os.path.join(self.folder, "receipt.json"), "w") as fh:
                fh.write(self.receipt if isinstance(self.receipt, str) else json.dumps(self.receipt))
        return info


def rig_with(tmp_path, receipt, **over):
    rig = Rig(tmp_path, [0, 0, 0], n=6, minutes=0.05, sleep_s=0.01, batch_minutes=0.5, min_work_minutes=0, max_gpus=1, give_up_minutes=0.5,
              max_launches=1, **over)
    rig.backend = ReceiptLost(rig.cfg, os.path.join(rig.work, "sessions"), rig.gate, hourly_usd=2.0, max_minutes=30,
                              folder=os.path.join(rig.work, "lambda_session"), receipt=receipt)
    rig.factory = lambda wid: rig.backend
    rig.pool = GP.Pool(rig.work, rig.adapter, rig.factory, **rig.kw)
    return rig


GOOD = dict(instance_id="i-1", termination_verified=True, cost_upper_bound_usd=1.5, type="gpu_1x_h100_pcie", hourly_usd=3.0)


def pool_receipt(rig):
    return json.load(open(os.path.join(rig.work, "pool_receipt.json")))


def test_a_boot_lost_worker_with_a_verified_receipt_costs_what_the_receipt_says(tmp_path):
    rig = rig_with(tmp_path, GOOD)
    run_joined(rig)
    r = pool_receipt(rig)
    [w] = r["workers"]
    assert w["worker"] == "w01" and w["cost_usd"] == 1.5 and not w["cost_unknown"] and w["closed"]
    assert r["total_usd"] == 1.5 and r["cost_unknown_workers"] == []
    assert rig.pool.committed_usd() == pytest.approx(1.5)                      # the projection counts it, not 0.0
    receipt = json.load(open(os.path.join(rig.work, "receipts", "w01.json")))
    assert receipt["termination_verified"] is True and receipt["instance_id"] == "i-1" and receipt["type"] == "gpu_1x_h100_pcie"
    assert receipt["hourly_usd"] == 3.0 and receipt["cost_upper_bound_usd"] == 1.5 and receipt["cost_usd"] == 1.5 and not receipt["cost_unknown"]


def test_no_instance_id_ever_recorded_stays_zero(tmp_path):
    rig = rig_with(tmp_path, dict(termination_verified=True))
    run_joined(rig)
    r = pool_receipt(rig)
    assert r["total_usd"] == 0.0 and r["workers"][0]["cost_usd"] == 0.0 and not r["workers"][0]["cost_unknown"]


def test_no_session_receipt_at_all_stays_zero(tmp_path):
    rig = rig_with(tmp_path, None)
    run_joined(rig)
    assert pool_receipt(rig)["total_usd"] == 0.0


@pytest.mark.parametrize("receipt", ["{broken", "[]", dict(GOOD, termination_verified=False), {k: v for k, v in GOOD.items() if k != "cost_upper_bound_usd"},
                                     dict(GOOD, cost_upper_bound_usd="1.5"), dict(GOOD, cost_upper_bound_usd=-1)])
def test_an_unreadable_or_unverified_receipt_is_an_unknown_cost_at_the_hard_limit(tmp_path, receipt):
    rig = rig_with(tmp_path, receipt)
    run_joined(rig)
    r = pool_receipt(rig)
    [w] = r["workers"]
    assert w["cost_unknown"] and not w["closed"] and r["cost_unknown_workers"] == ["w01"]
    assert w["cost_usd"] == pytest.approx(1.0)                                  # its hard limit: 30 min at 2 USD/h
    assert r["total_usd"] == pytest.approx(1.0)


def test_the_lost_entry_keeps_the_closed_info_so_the_cost_is_traceable(tmp_path):
    rig = rig_with(tmp_path, GOOD)
    run_joined(rig)
    st = cio.read_json(os.path.join(rig.work, "workers", "w01", "session.json"))
    [entry] = st["lost"]
    assert entry["info"]["dir"] == rig.backend.folder and "receipt" in entry and entry.get("unreachable")      # the info before the close, the close's own receipt
    assert st["status"] == "lost" and st["receipt"]["cost_usd"] == 1.5 and st["receipt"]["instance_id"] == "i-1"   # and the pool's costing of it


def test_the_pool_error_message_carries_the_last_real_error(tmp_path):
    rig = rig_with(tmp_path, GOOD)
    run_joined(rig)
    err = rig.pool.workers["w01"].error
    assert "never became reachable" in err and "last error OSError('jupyter never came up')" in err and "the instance ended first" in err


def test_flip_the_old_cleanup_recorded_zero_for_the_same_receipt(tmp_path, monkeypatch):
    """The old behaviour, put back: no lost-entry lookup. The same run then says 0.0, so the tests above can fail."""
    monkeypatch.setattr(GP.Worker, "_cost_from_lost_entry", lambda self, st: setattr(self, "cost", dict(cost_usd=0.0, note="no instance was launched"))
                        or setattr(self, "closed_ok", True))
    rig = rig_with(tmp_path, GOOD)
    run_joined(rig)
    assert pool_receipt(rig)["total_usd"] == 0.0 and rig.pool.committed_usd() == 0.0


def lost_entry(folder, receipt=None, with_info=True):
    if receipt is not None:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "receipt.json"), "w") as fh:
            json.dump(receipt, fh)
    e = dict(run_id="r", receipt={}, at=1.0, unreachable=True)
    if with_info:
        e["info"] = dict(backend="lambda", dir=folder, run_id="r")
    return e


def cost_of(tmp_path, entries):
    rig = rig_with(tmp_path, GOOD)
    w = GP.Worker(rig.pool, "w09")
    w.say = lambda *a, **k: None
    w._cost_from_lost_entry(dict(lost=entries))
    return w


@pytest.mark.parametrize("shape", ["missing", None, {}])
def test_a_lost_entry_without_its_info_is_an_unknown_cost_not_zero(tmp_path, shape):
    entry = lost_entry(str(tmp_path / "a"), with_info=False)
    if shape != "missing":
        entry["info"] = shape
    w = cost_of(tmp_path, [entry])
    assert w.cost["cost_unknown"] and not w.closed_ok and "without its info" in w.cost["cost_unknown_reason"]


def test_with_several_lost_hosts_the_receipt_files_bound_is_the_summed_cost(tmp_path):
    rig = rig_with(tmp_path, GOOD)
    w = GP.Worker(rig.pool, "w09")
    w.say = lambda *a, **k: None
    entries = [lost_entry(str(tmp_path / "a"), GOOD), lost_entry(str(tmp_path / "b"), dict(GOOD, instance_id="i-2", cost_upper_bound_usd=0.5))]
    w._cost_from_lost_entry(dict(lost=entries))
    w.units_done, w.opened_at, w.state = 0, None, "closed"
    w._write_receipt()
    out = json.load(open(os.path.join(rig.work, "receipts", "w09.json")))
    assert out["cost_usd"] == out["cost_upper_bound_usd"] == 2.0 and out["instance_id"] == "i-2"


def test_the_cost_is_the_sum_over_all_lost_entries_of_the_worker(tmp_path):
    w = cost_of(tmp_path, [lost_entry(str(tmp_path / "a"), GOOD), lost_entry(str(tmp_path / "b"), dict(GOOD, instance_id="i-2", cost_upper_bound_usd=0.5))])
    assert w.cost["cost_usd"] == pytest.approx(2.0) and w.cost["instance_ids"] == ["i-1", "i-2"] and w.closed_ok
    assert w.lost_info["dir"] == str(tmp_path / "b")                                   # the receipt file keeps the last host's facts


def test_one_unknown_entry_makes_the_whole_worker_unknown(tmp_path):
    w = cost_of(tmp_path, [lost_entry(str(tmp_path / "a"), GOOD), lost_entry(str(tmp_path / "b"), dict(GOOD, termination_verified=False))])
    assert w.cost["cost_unknown"] and not w.closed_ok and "entry 1" in w.cost["cost_unknown_reason"] and "entry 0" not in w.cost["cost_unknown_reason"]


def test_flip_only_the_last_entry_would_have_missed_the_first_hosts_cost(tmp_path):
    entries = [lost_entry(str(tmp_path / "a"), GOOD), lost_entry(str(tmp_path / "b"), dict(GOOD, instance_id="i-2", cost_upper_bound_usd=0.5))]
    assert cost_of(tmp_path, entries).cost["cost_usd"] != pytest.approx(0.5)             # the old last-entry-only rule gave 0.5
