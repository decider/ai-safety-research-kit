"""``Pool(max_launches=N)``: at most N instance allocations for a whole run, enforced in code, shown offline.

A host that goes provider-active but never serves Jupyter ends its worker, and the pool must not open a replacement past
the limit. Here a mocked backend counts every launch request (``posts``: one per ``backend.open``, the call that would
POST). No network, no GPU, no sleeps that decide a result: the lost host is dead at once, and each run is joined with a deadline.
"""
import json
import os
import threading
import time

import pytest

from interplab.common import io as cio
from interplab.infra import gpu_pool as GP
from interplab.infra import gpu_pool_toy as TOY
from interplab.infra import launch_counter as LC
from tests.test_gpu_pool import Rig, quiet, wait_for, write_units, no_leftover_hosts  # noqa: F401  (the autouse fixture comes with the import)

LIMIT_MSG = "launch limit reached: no replacement host"


def lost_rig(tmp_path, n=12, **over):
    """A pool whose first launch gives a dead host. ``rig.backend.posts`` is the launch-request count."""
    rig = Rig(tmp_path, [0, 0, 0, 0, 0], n=n, minutes=0.05, sleep_s=0.01, batch_minutes=0.5, min_work_minutes=0, max_gpus=1,
              give_up_minutes=0.5, **over)
    rig.backend = TOY.FirstLost(rig.cfg, os.path.join(rig.work, "sessions"), rig.gate, hourly_usd=2.0, max_minutes=30)
    rig.factory = lambda wid: rig.backend
    rig.pool = GP.Pool(rig.work, rig.adapter, rig.factory, **rig.kw)
    return rig


def run_joined(rig, seconds=60):
    """Run the pool in a thread and fail instead of hanging when it does not end (a wait loop is a failure here)."""
    out = {}

    def go():
        try:
            out["summary"] = rig.pool.run(rig.units_path)
        except BaseException as e:   # noqa: BLE001
            out["error"] = repr(e)
    t = threading.Thread(target=go, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), "the pool did not end: it is waiting, not ending"
    assert "error" not in out, out["error"]
    return out["summary"]


def receipt(rig):
    return json.load(open(os.path.join(rig.work, "pool_receipt.json")))


def launch_file(work):
    return json.load(open(os.path.join(work, GP.LAUNCH_LIMIT_FILE)))


# ---------------------------------------------------------------------------------------------------------------- (a) lost at boot
def test_a_worker_lost_at_boot_with_max_launches_1_makes_no_second_launch_and_the_pool_ends_with_its_units(tmp_path):
    rig = lost_rig(tmp_path, max_launches=1)
    out = run_joined(rig)
    p = rig.pool
    assert rig.backend.posts == 1 and rig.gate.taken == 0           # one launch request, no second one although capacity was free
    assert sorted(p.workers) == ["w01"] and p.workers["w01"].error and "never became reachable" in p.workers["w01"].error
    assert p.fatal is None                                           # not the setup-limit stop: the launch limit alone ended it
    assert out["left"] == 12 and out["why_stopped"] == LIMIT_MSG
    assert p.launch_note == LIMIT_MSG and p.can_launch() == (False, LIMIT_MSG, False)
    r = receipt(rig)
    assert r["leftover_units"] == [f"u{i:03d}" for i in range(12)] and r["units"]["pending"] == 12
    assert r["launch_limit"] == dict(max_launches=1, launches_made=1, reached=True, block=LIMIT_MSG, file=GP.LAUNCH_LIMIT_FILE)
    assert launch_file(rig.work)["allocations"] == 1 and launch_file(rig.work)["reserved"] == [] and launch_file(rig.work)["max_launches"] == 1
    st = json.load(open(os.path.join(rig.work, "pool_status.json")))
    assert st["max_launches"] == 1 and st["launches_made"] == 1 and st["ended"]


LAUNCHER_KW = dict(fatal_types=(Exception,), refused_limit=1, net_tries=1)      # what a guarded launcher pins


def test_a_launcher_style_kw_already_stops_a_replacement_after_a_boot_lost_but_not_after_a_running_host_dies(tmp_path):
    """Honest scope: with fatal_types=(Exception,) a boot-lost worker already sets p.fatal, so the limit is the second lock there.
    A host that dies while serving ends its worker with reason `lost`, not an exception: nothing but the limit stops its replacement."""
    (tmp_path / "boot").mkdir()
    (tmp_path / "run").mkdir()
    boot = lost_rig(tmp_path / "boot", **LAUNCHER_KW)
    run_joined(boot)
    assert boot.backend.posts == 1 and boot.pool.fatal                                         # fatal_types does it
    rig = Rig(tmp_path / "run", [0, 0, 0], n=40, minutes=0.05, sleep_s=0.02, max_gpus=1, **LAUNCHER_KW)
    t, out = rig.in_thread()
    wait_for(lambda: rig.my_hosts() and len(rig.my_hosts()[0].unit_runs()) >= 3)
    rig.my_hosts()[0].kill()
    t.join(60)
    assert not t.is_alive() and rig.gate.taken == 2 and out["summary"]["left"] == 0            # without the limit: a second allocation


def test_a_flip_the_same_lost_boot_with_the_limit_off_does_launch_a_second_host(tmp_path):
    rig = lost_rig(tmp_path)                                          # max_launches left at its default
    out = run_joined(rig)
    assert rig.backend.posts == 2 and sorted(rig.pool.workers) == ["w01", "w02"]      # the replacement the limit forbids
    assert out["left"] == 0
    assert "launch_limit" not in receipt(rig) and not os.path.exists(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE))
    assert "max_launches" not in json.load(open(os.path.join(rig.work, "pool_status.json")))


# ---------------------------------------------------------------------------------------------------------------- (b) other end states
def receipt_of(rig):
    return json.load(open(os.path.join(rig.work, "pool_receipt.json")))


def test_b_a_worker_that_closes_normally_with_units_left_ends_the_pool_instead_of_waiting_for_a_replacement(tmp_path):
    rig = Rig(tmp_path, [0, 0, 0], n=400, sleep_s=0.02, max_gpus=1, max_launches=1)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 5)
    cio.write_json(os.path.join(rig.work, "max_gpus.json"), dict(max_gpus=0))       # retire w01 after its batch: a normal close, units left
    t.join(60)
    assert not t.is_alive() and out["summary"]["left"] > 0
    w = rig.pool.workers["w01"]
    assert w.reason == "max_gpus lowered" and w.closed_ok and rig.gate.taken == 1
    assert out["summary"]["why_stopped"] == LIMIT_MSG                                # ended, not waiting on max_gpus
    assert receipt_of(rig)["leftover_units"] and receipt_of(rig)["launch_limit"]["reached"]


def test_b_flip_the_same_normal_close_with_the_limit_off_waits_and_then_launches_a_replacement(tmp_path):
    rig = Rig(tmp_path, [0, 0, 0], n=400, sleep_s=0.02, max_gpus=1)
    t, out = rig.in_thread()
    wait_for(lambda: rig.pool.queue.counts()["done"] >= 5)
    cio.write_json(os.path.join(rig.work, "max_gpus.json"), dict(max_gpus=0))
    wait_for(lambda: rig.pool.workers["w01"].state == "closed")
    assert t.is_alive()                                                              # still waiting: max_gpus 0 is a retry case
    cio.write_json(os.path.join(rig.work, "max_gpus.json"), dict(max_gpus=1))
    t.join(120)
    assert out["summary"]["left"] == 0 and rig.gate.taken == 2


def test_b_a_host_that_dies_mid_run_ends_the_pool_with_its_units_at_the_limit(tmp_path):
    rig = Rig(tmp_path, [0, 0, 0], n=40, minutes=0.05, sleep_s=0.02, max_gpus=1, max_launches=1)
    t, out = rig.in_thread()
    wait_for(lambda: rig.my_hosts() and len(rig.my_hosts()[0].unit_runs()) >= 3)
    rig.my_hosts()[0].kill()
    t.join(60)
    assert not t.is_alive() and out["summary"]["left"] > 0 and rig.gate.taken == 1
    assert rig.pool.workers["w01"].reason == "lost" and out["summary"]["why_stopped"] == LIMIT_MSG


def test_b_a_hold_open_pool_which_is_how_the_launchers_run_it_also_ends_at_the_limit(tmp_path):
    rig = lost_rig(tmp_path, max_launches=1, hold=True)
    assert rig.pool.holding()
    out = run_joined(rig)
    assert rig.backend.posts == 1 and out["left"] == 12 and out["why_stopped"] == LIMIT_MSG
    assert receipt(rig)["launch_limit"]["reached"] and receipt(rig)["leftover_units"]


def test_b_flip_a_hold_open_pool_without_the_limit_does_not_end_by_itself_with_no_worker(tmp_path):
    rig = lost_rig(tmp_path, hold=True)
    rig.pool.start(rig.units_path)
    assert rig.pool.holding() and not rig.pool.live_like() and rig.pool.finished() is False       # it would wait for a worker or a unit
    (tmp_path / "with").mkdir()
    with_limit = lost_rig(tmp_path / "with", max_launches=1, hold=True)
    cio.write_json(os.path.join(with_limit.work, GP.LAUNCH_LIMIT_FILE), LC.fresh(1) | dict(allocations=1))
    with_limit.pool.start(with_limit.units_path)
    assert with_limit.pool.holding() and with_limit.pool.finished() is True                          # the same state at the limit ends


# ---------------------------------------------------------------------------------------------------------------- (d) a restart
def test_d_a_restarted_controller_reads_the_count_and_launches_nothing(tmp_path):
    rig = lost_rig(tmp_path, max_launches=1)
    run_joined(rig)
    assert rig.backend.posts == 1
    pool2 = GP.Pool(rig.work, rig.adapter, rig.factory, **rig.kw)                   # a new process: new object, same work dir
    assert pool2.launches_made() == 1 and pool2.launch_limit_reached()
    rig.pool = pool2
    out = run_joined(rig)
    assert rig.backend.posts == 1 and sorted(pool2.workers) == [] and out["left"] == 12          # the count came from the file
    assert out["why_stopped"] == LIMIT_MSG


def test_d_a_slot_reserved_by_a_controller_that_died_before_its_launch_still_counts(tmp_path):
    rig = lost_rig(tmp_path, max_launches=1)
    cio.write_json(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE), LC.fresh(1) | dict(allocations=1, reserved=["w01"]))
    out = run_joined(rig)
    assert rig.backend.posts == 0 and out["left"] == 12 and out["why_stopped"] == LIMIT_MSG      # may have launched, so it counts


def dead_recorded_worker(work, run_id="r-old"):
    """What a crashed controller leaves: worker w01 recorded open on a host that is gone now."""
    folder = os.path.join(work, "workers", "w01")
    os.makedirs(folder, exist_ok=True)
    cio.write_json(os.path.join(folder, "session.json"), dict(status="open", run_id=run_id, info=dict(backend="toy", run_id=run_id,
                                                                                                    job=os.path.join(work, "sessions", run_id, "job"), started=time.time())))
    cio.write_json(os.path.join(folder, "worker.json"), dict(worker="w01", state="live"))


def test_d_a_re_attached_worker_whose_host_is_gone_may_not_launch_again_at_the_limit(tmp_path):
    rig = lost_rig(tmp_path, max_launches=1)
    cio.write_json(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE), LC.fresh(1) | dict(allocations=1))
    dead_recorded_worker(rig.work)
    out = run_joined(rig)
    assert rig.backend.posts == 0                                                    # the gate in HostSession._launch refused it
    w = rig.pool.workers["w01"]
    assert w.resumed and w.error and "launch limit reached" in w.error and out["left"] == 12


def test_d_flip_the_same_gone_host_with_the_limit_off_launches_a_new_one(tmp_path):
    rig = lost_rig(tmp_path)
    dead_recorded_worker(rig.work)
    run_joined(rig)
    assert rig.backend.posts >= 1                                                    # the recovery launch the limit forbids


def test_d_a_gone_host_costs_one_allocation_when_the_limit_has_room(tmp_path):
    rig = lost_rig(tmp_path, max_launches=2, n=12)
    cio.write_json(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE), LC.fresh(2) | dict(allocations=1))
    dead_recorded_worker(rig.work)
    rig.backend.lost_first = 0                                                        # the recovery launch gets a working host
    out = run_joined(rig)
    assert rig.backend.posts == 1 and out["left"] == 0 and launch_file(rig.work)["allocations"] == 2


def test_d_a_restart_with_a_larger_limit_does_not_raise_the_limit_in_the_file(tmp_path):
    rig = lost_rig(tmp_path, max_launches=5)
    cio.write_json(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE), LC.fresh(1) | dict(allocations=1))
    out = run_joined(rig)
    assert rig.backend.posts == 0 and out["left"] == 12 and out["why_stopped"] == LIMIT_MSG       # the smaller of the two numbers rules


# ---------------------------------------------------------------------------------------------------------------- fail closed
@pytest.mark.parametrize("content", ["{not json", "[]", "null", json.dumps(LC.fresh(1) | dict(allocations=-1)), json.dumps(LC.fresh(1) | dict(posts="x")),
                                     json.dumps(LC.fresh(1) | dict(reserved=[1])), json.dumps(dict(LC.fresh(1), schema="other")), ""])
def test_a_corrupt_or_unreadable_counter_means_no_launch_never_a_fresh_count(tmp_path, content):
    rig = lost_rig(tmp_path, max_launches=1)
    with open(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE), "w") as fh:
        fh.write(content)
    out = run_joined(rig)
    assert rig.backend.posts == 0 and out["left"] == 12 and "launch counter unreadable" in out["why_stopped"]
    with open(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE)) as fh:
        assert fh.read() == content                                                                # not repaired, not overwritten
    assert receipt(rig)["launch_limit"]["launches_made"] is None and receipt(rig)["launch_limit"]["reached"]


def test_a_missing_counter_with_a_recorded_launch_still_counts_the_launch(tmp_path):
    rig = lost_rig(tmp_path, max_launches=1)
    run_joined(rig)
    assert rig.backend.posts == 1
    os.remove(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE))                                         # the file is gone, the worker's session record is not
    pool2 = GP.Pool(rig.work, rig.adapter, rig.factory, **rig.kw)
    assert pool2.launches_made() == 1 and pool2.can_launch() == (False, LIMIT_MSG, False)
    rig.pool = pool2
    run_joined(rig)
    assert rig.backend.posts == 1


def test_the_gate_refuses_when_the_counter_cannot_be_read(tmp_path):
    rig = lost_rig(tmp_path, max_launches=1)
    with open(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE), "w") as fh:
        fh.write("{broken")
    for call in (lambda: rig.pool.launch_gate("w01"), lambda: rig.pool.start_worker()):
        with pytest.raises(GP.LaunchLimit, match="cannot be read"):
            call()
    assert rig.backend.posts == 0 and not rig.pool.workers


# ---------------------------------------------------------------------------------------------------------------- the argument
def test_the_default_is_off_and_a_bad_value_is_refused(tmp_path):
    import inspect
    assert inspect.signature(GP.Pool.__init__).parameters["max_launches"].default is None
    for i, bad in enumerate((0, -1, 1.5, True, "1")):
        (tmp_path / f"bad{i}").mkdir()
        with pytest.raises(ValueError, match="max_launches"):
            lost_rig(tmp_path / f"bad{i}", max_launches=bad)
    (tmp_path / "off").mkdir()
    rig = lost_rig(tmp_path / "off")
    assert rig.pool.launches_made() == 0 and not rig.pool.launch_limit_reached()
    rig.pool.launch_gate("w01")                                                       # a no-op when off
    assert not os.path.exists(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE))


def test_the_pool_hands_its_counter_to_launch_processes_and_takes_it_back(tmp_path, monkeypatch):
    monkeypatch.delenv(LC.ENV, raising=False)
    rig = lost_rig(tmp_path, max_launches=1)
    seen = []
    real_open = rig.backend.open

    def spy(run_id, max_minutes):
        seen.append(os.environ.get(LC.ENV))                                          # what a launch process started now would inherit
        return real_open(run_id, max_minutes)
    rig.backend.open = spy
    run_joined(rig)
    assert seen == [rig.pool.launch_limit_path] and LC.ENV not in os.environ         # restored when the pool ended
    (tmp_path / "off").mkdir()
    off = lost_rig(tmp_path / "off")
    seen.clear()
    off.backend.open = lambda run_id, max_minutes: (seen.append(os.environ.get(LC.ENV)), real_open(run_id, max_minutes))[1]
    run_joined(off)
    assert seen and set(seen) == {None}                                              # a pool without the limit sets nothing


def test_the_count_is_written_before_the_launch_request(tmp_path):
    rig = lost_rig(tmp_path, max_launches=1)
    seen = []
    real_open = rig.backend.open

    def spy(run_id, max_minutes):
        seen.append(launch_file(rig.work))                                           # what a crash right now would leave
        return real_open(run_id, max_minutes)
    rig.backend.open = spy
    run_joined(rig)
    assert seen and seen[0]["allocations"] == 1 and seen[0]["reserved"] == []        # counted, and the slot already consumed


# ---------------------------------------------------------------------------------------------------------------- scope: a guarded launcher must have the limit
class LambdaNamed(TOY.FirstLost):
    name = "lambda"                       # what the guard keys on; the host is still the toy one


def guarded_rig(tmp_path, monkeypatch, single="1", **over):
    if single is None:
        monkeypatch.delenv("INTERPLAB_SINGLE_LAUNCH_POST", raising=False)
    else:
        monkeypatch.setenv("INTERPLAB_SINGLE_LAUNCH_POST", single)
    rig = Rig(tmp_path, [0, 0, 0], n=6, minutes=0.05, sleep_s=0.01, batch_minutes=0.5, min_work_minutes=0, max_gpus=1, give_up_minutes=0.5, **over)
    rig.backend = LambdaNamed(rig.cfg, os.path.join(rig.work, "sessions"), rig.gate, hourly_usd=2.0, max_minutes=30, lost_first=0)
    rig.factory = lambda wid: rig.backend
    rig.pool = GP.Pool(rig.work, rig.adapter, rig.factory, **rig.kw)
    return rig


def test_a_guarded_launcher_without_the_limit_makes_zero_launch_requests_and_nothing_is_left_to_clean_up(tmp_path, monkeypatch):
    rig = guarded_rig(tmp_path, monkeypatch)
    out = run_joined(rig)
    p = rig.pool
    assert rig.backend.posts == 0 and rig.gate.taken == 0 and out["left"] == 6
    assert p.fatal and "no max_launches on a guarded launcher" in p.fatal and "max_launches=1" in p.fatal
    w = p.workers["w01"]
    assert w.host is None and w.session is None and w.cost["cost_usd"] == 0.0 and w.closed_ok and w.reason == "refused: no launch limit"
    r = receipt(rig)
    assert r["total_usd"] == 0.0 and r["cost_unknown_workers"] == [] and len(r["workers"]) == 1
    assert not os.path.exists(os.path.join(rig.work, GP.LAUNCH_LIMIT_FILE)) and not os.path.exists(os.path.join(rig.work, "workers", "w01", "session.json"))


def test_a_guarded_launcher_with_the_limit_launches_exactly_once(tmp_path, monkeypatch):
    rig = guarded_rig(tmp_path, monkeypatch, max_launches=1)
    out = run_joined(rig)
    assert rig.backend.posts == 1 and out["left"] == 0 and rig.pool.fatal is None


def test_flip_without_the_guard_marker_a_pool_without_the_limit_still_launches(tmp_path, monkeypatch):
    rig = guarded_rig(tmp_path, monkeypatch, single=None)
    out = run_joined(rig)
    assert rig.backend.posts == 1 and out["left"] == 0                              # an unguarded pool (tests, exp) is not affected


def test_a_guarded_pool_on_a_non_lambda_backend_is_not_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("INTERPLAB_SINGLE_LAUNCH_POST", "1")
    rig = Rig(tmp_path, [0, 0, 0], n=6, minutes=0.05, sleep_s=0.01, max_gpus=1)
    out = run_joined(rig)
    assert out["left"] == 0 and rig.pool.fatal is None                              # the toy backend is not a rental


# ---------------------------------------------------------------------------------------------------------------- the variable never leaks; the rename is synced
def test_a_start_that_raises_gives_the_variable_back(tmp_path, monkeypatch):
    monkeypatch.delenv(LC.ENV, raising=False)
    rig = lost_rig(tmp_path, max_launches=1)
    monkeypatch.setattr(GP.Pool, "_resume_workers", lambda self: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        rig.pool.run(rig.units_path)
    assert LC.ENV not in os.environ
    monkeypatch.setenv(LC.ENV, "/earlier/value")
    (tmp_path / "again").mkdir()
    rig2 = lost_rig(tmp_path / "again", max_launches=1)
    with pytest.raises(RuntimeError, match="boom"):
        rig2.pool.run(rig2.units_path)
    assert os.environ[LC.ENV] == "/earlier/value"


def test_the_counter_directory_is_synced_after_the_rename(tmp_path, monkeypatch):
    seen = []
    real = os.fsync

    def spy(fd):
        seen.append(os.path.isdir(f"/proc/self/fd/{fd}"))
        return real(fd)
    monkeypatch.setattr(LC.os, "fsync", spy)
    LC.start(str(tmp_path / "c.json"), 1)
    assert seen == [False, True]                                                     # the file, then its directory
