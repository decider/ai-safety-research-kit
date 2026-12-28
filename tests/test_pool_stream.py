"""Rows sent ahead and many rows in one download (interplab/infra/pool_stream.py), on real ``nm_job.py`` hosts on this machine.

``SlowLink`` makes every download wait as over a slow line, one at a time. The host's own op notes when each row starts and ends, so
the time the "GPU" stood still between rows is measured, not guessed. No GPU, no network, no money.
"""
import json
import os
import threading
import time
from types import SimpleNamespace

import pytest

from interplab.common import io as cio
from interplab.exp import hf_sync
from interplab.exp.compute import ExpAdapter
from interplab.host import nm_exp_ops, nm_job, nm_orders
from interplab.infra import gpu_pool as GP
from interplab.infra import lambda_session as ls
from interplab.infra import pool_stream as PS
from interplab.infra.backends import LocalBackend
from interplab.smoke.common import host_files, smoke_config

OP = '''"""A row of a known length and size; notes when it ran."""
import os
import time


def row(unit, ctx):
    import numpy as np
    a = unit["args"]
    t0 = time.time()
    time.sleep(a["seconds"])
    arrays = dict(x=np.random.default_rng(a["seed"]).random(int(a["kb"] * 128)))
    with open(os.path.join(ctx.out_dir, "rows.txt"), "a") as fh:
        fh.write(f"{t0} {time.time()} {unit['unit_id']}\\n")
    return dict(seed=a["seed"]), arrays


def bad(unit, ctx):
    return dict(x=float("nan")), None              # JSON refuses it when the host saves the row: the whole order fails


EXP_OPS = {"slow_row": row, "bad_row": bad}
'''


class SlowLink:
    """The host's transport with a line of ``mb_s`` and ``wait_s`` a request; one download at a time. ``spoil`` breaks the first copy of a pack."""

    def __init__(self, host, mb_s, wait_s, spoil=False):
        self.host, self.mb_s, self.wait_s, self.spoil, self.lock, self.got = host, mb_s, wait_s, spoil, threading.Lock(), []

    def __getattr__(self, name):
        return getattr(self.host, name)

    def jget(self, name, binary=False, timeout=None):
        with self.lock:
            data = self.host.jget(name)
            time.sleep(self.wait_s + len(data) / (self.mb_s * 1e6))
            self.got.append(name)
        if self.spoil and "_pack-" in name:
            self.spoil = False
            return data[:-200] + bytes(200)
        return data


class Backend(LocalBackend):
    def __init__(self, *a, link, **kw):
        super().__init__(*a, **kw)
        self.link, self.sessions = link, []

    def open(self, run_id, max_minutes):
        return self._wrap(super().open(run_id, max_minutes))

    def attach(self, st):
        return self._wrap(super().attach(st))

    def _wrap(self, s):
        s.transport = SlowLink(s.host, **self.link)
        self.sessions.append(s)
        return s


class Rig:
    def __init__(self, tmp_path, rows_ahead, n=24, seconds=0.05, kb=100, mb=0.5, link=None, before=None, work="work", units=None, **over):
        op = tmp_path / "slow_row_ops.py"
        op.write_text(OP)
        from interplab.exp import ops as O
        cfg = smoke_config({"job.handler_modules": [O.HOST_MODULE], "job.poll_seconds": 0.05, "exp.op_modules": ["slow_row_ops"]})
        self.work = str(tmp_path / work)
        self.units = units or [dict(unit_id=f"r.{i:03d}", op="slow_row", args=dict(seed=i, seconds=seconds, kb=kb)) for i in range(n)]
        adapter = ExpAdapter(cfg, op_files=[str(op)], before_order=before)
        adapter.pack, adapter.ahead_ops = dict(mb=mb, seconds=10), ("slow_row", "bad_row", "record")
        adapter.unit_minutes = lambda u: 1.0
        adapter.unit_results = lambda u: [GP.part_for(u["unit_id"]) + e for e in (".json", ".npz")]
        self.backend = Backend(cfg, adapter.host_files(), os.path.join(self.work, "sessions"), hourly_usd=2.0, link=link or dict(mb_s=1000, wait_s=0.0))
        self.log = []
        kw = dict(max_gpus=1, max_usd=100.0, max_minutes=600, hourly_usd=2.0, batch_minutes=5, tick_s=0.05, open_poll_s=0.05, net_wait_s=0.01,
                  index_wait_s=20, cancel_grace_s=20, instance_count=lambda: 0, log=self.log.append)
        self.pool = GP.Pool(self.work, adapter, lambda wid: self.backend, **dict(kw, rows_ahead=rows_ahead, **over))
        os.makedirs(self.work, exist_ok=True)
        self.units_path = os.path.join(self.work, "in.jsonl")
        with open(self.units_path, "w") as fh:
            fh.writelines(json.dumps(u) + "\n" for u in self.units)

    def run(self):
        return self.pool.run(self.units_path)

    def thread(self):
        def go():
            try:
                self.run()
            except GP.Crashed:
                pass
        t = threading.Thread(target=go, daemon=True)
        t.start()
        return t

    def rows(self):
        """[(start, end, unit)] of every row any host ran, in time order."""
        out = []
        for s in self.backend.sessions:
            p = os.path.join(s.host.dir, "rows.txt")
            out += [(float(a), float(b), u) for a, b, u in (ln.split() for ln in open(p))] if os.path.exists(p) else []
        return sorted(set(out))

    def still(self):
        """Seconds the host stood still between its first and its last row."""
        r = self.rows()
        return sum(max(0.0, b[0] - a[1]) for a, b in zip(r, r[1:]))

    def got(self):
        return [n for s in self.backend.sessions for n in s.transport.got]

    def files(self):
        """{unit: (its arrays file, its JSON without the clock time)}"""
        out = {}
        for u in self.units:
            base = self.pool.result_file(u["unit_id"], GP.part_for(u["unit_id"]))
            doc = cio.read_json(base + ".json")
            doc.pop("seconds")
            for row in doc.get("inputs", []):
                row.pop("seconds")
            out[u["unit_id"]] = (open(base + ".npz", "rb").read(), doc)
        return out

    def end(self):
        for s in self.backend.sessions:
            s.host.kill()


@pytest.fixture
def rigs():
    made = []
    yield lambda *a, **kw: made.append(Rig(*a, **kw)) or made[-1]
    for r in made:
        r.pool.crash()
        r.end()


def until(what, timeout=40.0):
    end = time.time() + timeout
    while not what():
        assert time.time() < end, "timed out"
        time.sleep(0.01)


def stray(rig):
    """Pack files left on this side: there must be none."""
    return [os.path.join(d, f) for d, _, fs in os.walk(rig.work) for f in fs if "_pack-" in f and not d.endswith("/job")]


def test_same_rows_same_bytes_and_the_gpu_stops_waiting(tmp_path, rigs):
    link = dict(mb_s=4.0, wait_s=0.08)                   # a row of 0.1 MB takes 0.05 s to make and 0.19 s to fetch as two files
    old, new = (rigs(tmp_path, ahead, link=link, work=f"work{ahead}") for ahead in (0, 2))
    assert old.run()["left"] == 0 and new.run()["left"] == 0
    assert old.files() == new.files()
    for r in (old, new):
        assert sorted(u for _, _, u in r.rows()) == [u["unit_id"] for u in r.units]          # each row ran once
    print(f"\nstill between rows: old {old.still():.2f} s, new {new.still():.2f} s; downloads: old {len(old.got())}, new {len(new.got())}")
    assert new.still() < old.still() / 3
    assert len([n for n in new.got() if n.endswith(".npz")]) < len([n for n in old.got() if n.endswith(".npz")]) / 2
    assert not stray(new)
    for u, s in new.pool.queue.st.items():
        for f in s["files"].values():
            assert f["pack"] and len(f["sha256"]) == 64


def test_real_recordings_are_the_same_bytes(tmp_path, rigs):
    ids = [[5 + i, 9, 12 + i, 7, 3, 21] for i in range(7)]
    units = [dict(unit_id=f"capture_{i}", op="record", args=dict(layers=None, inputs=[
        dict(id="x", ids=x, sha256=nm_orders.sha256_ids(x), spans=dict(reply=[2, 6]), last=dict(end=5))])) for i, x in enumerate(ids)]
    old, new = (rigs(tmp_path, ahead, units=units, work=f"work{ahead}") for ahead in (0, 1))
    assert old.run()["left"] == 0 and new.run()["left"] == 0
    assert old.files() == new.files() and all(doc["n_ok"] == 1 and len(npz) > 500 for npz, doc in new.files().values())
    assert any("_pack-" in n for n in new.got()) and not any("_pack-" in n for n in old.got())


def test_a_killed_host_loses_only_the_rows_it_held(tmp_path, rigs):
    r = rigs(tmp_path, 2, n=30, link=dict(mb_s=4.0, wait_s=0.05))
    t = r.thread()
    until(lambda: r.pool.queue.counts()["done"] >= 6)
    r.backend.sessions[0].host.kill()
    t.join(90)
    q = r.pool.queue
    assert not t.is_alive() and q.counts()["done"] == 30 and len(r.backend.sessions) == 2
    runs = [u for _, _, u in r.rows()]
    assert len(runs) - len(set(runs)) <= 15                       # at most the 3 batches of 5 the host held
    lost = [u for u in q.order if q.st[u]["losses"]]
    assert len(lost) <= 5 and all(q.st[u]["tries"] == 0 for u in q.order)        # only the running batch counts a loss


def test_a_spoiled_pack_is_fetched_again(tmp_path, rigs):
    r = rigs(tmp_path, 1, n=10, link=dict(mb_s=1000, wait_s=0.0, spoil=True))
    assert r.run()["left"] == 0
    packs = [n for n in r.got() if "_pack-" in n]
    assert len(packs) == len(set(packs)) + 1 and len(r.files()) == 10


def test_cancel_ends_every_queued_order_and_gives_the_rest_back(tmp_path, rigs):
    r = rigs(tmp_path, 2, n=60, link=dict(mb_s=1000, wait_s=0.0), seconds=0.1)
    t = r.thread()
    until(lambda: r.pool.queue.counts()["done"] >= 5)
    r.pool.cancel()
    t.join(60)
    c = r.pool.queue.counts()
    assert not t.is_alive() and c["claimed"] == 0 and c["failed"] == 0 and c["done"] + c["pending"] == 60 and c["pending"] > 0
    w = r.pool.workers["w01"]
    assert w.reason == "cancelled" and not w.cut_overdue
    assert not any(r.pool.queue.st[u]["losses"] or r.pool.queue.st[u]["tries"] for u in r.pool.queue.order)


def test_a_restarted_sender_goes_on_and_runs_nothing_twice(tmp_path, rigs):
    a = rigs(tmp_path, 2, n=40, link=dict(mb_s=4.0, wait_s=0.05))
    t = a.thread()
    until(lambda: a.pool.queue.counts()["done"] >= 6)
    a.pool.crash()
    t.join(30)
    b = rigs(tmp_path, 2, n=40, link=dict(mb_s=1000, wait_s=0.0))
    assert b.run()["left"] == 0
    assert len(b.backend.sessions) == 1 and b.backend.sessions[0].host.dir == a.backend.sessions[0].host.dir
    assert sorted(u for _, _, u in b.rows()) == [u["unit_id"] for u in b.units] and len(b.files()) == 40


def test_a_refused_batch_waits_for_the_rows_on_the_host(tmp_path, rigs):
    """The study's own hook says no (its time reserve): what the host holds is fetched first, then the refusal ends the run as before."""
    seen = []

    def before(hs, units):
        if len(seen) == 3:
            raise RuntimeError("shutdown reserve reached")
        seen.append(len(units))
    before.counts_held = True
    r = rigs(tmp_path, 2, n=30, before=before, max_launches=1, fatal_types=(Exception,), net_tries=1)
    r.run()
    c = r.pool.queue.counts()
    assert c["done"] == 15 and seen == [5, 5, 5] and "shutdown reserve" in r.pool.fatal


def test_the_hook_hears_how_much_work_waits_and_one_that_does_not_count_it_gets_no_rows_ahead(tmp_path, rigs):
    held = []

    def before(hs, units):
        held.append((hs.held_minutes, len(r.pool.workers["w01"].sent)))
    before.counts_held = True
    r = rigs(tmp_path, 2, n=15, before=before, link=dict(mb_s=1.0, wait_s=0.2))
    assert r.run()["left"] == 0
    assert held[:3] == [(0, 0), (5, 1), (10, 2)]                # a row is one minute here
    held.clear()
    del before.counts_held
    r = rigs(tmp_path, 2, n=15, before=before, work="work_uncounted")
    assert r.run()["left"] == 0 and held == [(0, 0)] * 3


def test_nothing_is_sent_behind_or_ahead_of_a_draw(tmp_path, rigs):
    held = []

    def before(hs, units):
        held.append(({u["op"] for u in units}, hs.held_minutes))
    before.counts_held = True
    units = [dict(unit_id=f"r.{i:03d}", op="slow_row", args=dict(seed=i, seconds=0.05, kb=10)) for i in range(20)]
    r = rigs(tmp_path, 2, units=units, before=before)
    r.pool.adapter.may_go_ahead = lambda us: not any(u["unit_id"] < "r.005" or "r.010" <= u["unit_id"] < "r.015" for u in us)      # batches 1 and 3
    assert r.run()["left"] == 0 and [h for _, h in held] == [0, 0, 0, 0] and len(r.files()) == 20
    a = ExpAdapter(None)
    assert a.may_go_ahead([dict(op="record")]) and not a.may_go_ahead([dict(op="record"), dict(op="generate_vllm")])
    assert not ExpAdapter(None, before_order=lambda hs, units: None).may_go_ahead([dict(op="record")])


def test_a_row_that_breaks_its_order_is_the_one_blamed_and_the_good_rows_stay(tmp_path, rigs):
    units = [dict(unit_id=f"r.{i:03d}", op="bad_row" if i == 3 else "slow_row", args=dict(seed=i, seconds=0.02, kb=10)) for i in range(10)]
    r = rigs(tmp_path, 1, units=units)
    r.run()
    q = r.pool.queue
    assert [u for u in q.order if q.st[u]["state"] != "done"] == ["r.003"] and q.st["r.003"]["state"] == "failed"
    assert not any(q.st[u]["tries"] for u in q.order if u != "r.003")
    assert all(n == 1 for n in [[u for _, _, u in r.rows()].count(f"r.{i:03d}") for i in range(3)])         # finished rows before it are not run again


def test_nothing_is_sent_ahead_that_does_not_fit_the_time_left(tmp_path, rigs):
    r = rigs(tmp_path, 2, n=30, max_minutes=10)                      # 9 of 10 minutes count; a batch is 5
    t = r.thread()
    until(lambda: r.pool.workers and r.pool.workers["w01"].batch)
    time.sleep(0.3)
    assert len(r.pool.queue.claimed_by("w01")) <= 8
    r.pool.cancel()
    t.join(60)


def test_a_full_disk_keeps_the_batches_for_a_restart(tmp_path, rigs, monkeypatch):
    r = rigs(tmp_path, 2, n=20)

    def full(self, name, data, expect=None):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(PS.StreamHandshake, "keep_pack", full)
    t = r.thread()
    until(lambda: r.pool.workers and r.pool.workers["w01"].keep_batch)
    assert len(r.pool.queue.claimed_by("w01")) == 15 and r.backend.sessions[0].alive()
    r.pool.crash()
    t.join(30)
    monkeypatch.undo()
    b = rigs(tmp_path, 2, n=20)
    assert b.run()["left"] == 0 and len(b.backend.sessions) == 1
    assert len(b.rows()) == 20


def test_a_full_disk_never_opens_a_second_gpu(tmp_path, rigs, monkeypatch):
    """The first GPU stays open for a re-attach, so it still counts: with work left and ``max_gpus`` 1 the pool ends by itself and says what to do."""
    r = rigs(tmp_path, 2, n=20)

    def full(self, name, data, expect=None):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(PS.StreamHandshake, "keep_pack", full)
    r.run()
    assert len(r.backend.sessions) == 1 and r.backend.sessions[0].alive() and "make room on this disk" in r.pool.final_note
    monkeypatch.undo()
    b = rigs(tmp_path, 2, n=20)
    assert b.run()["left"] == 0 and len(b.backend.sessions) == 1 and len(b.rows()) == 20


def handshake(tmp_path, transport=None):
    hs = PS.StreamHandshake(transport or SimpleNamespace(jlist=lambda: []), str(tmp_path / "hs"))
    hs.raw_root = str(tmp_path)
    return hs


def packed(tmp_path, n=3):
    """(name, bytes) of a pack the host's own packer wrote, and its files."""
    ctx = nm_job.Ctx.__new__(nm_job.Ctx)
    ctx.cfg, ctx.out_dir, ctx.restarts, ctx._results = {"orders.result_max_bytes": 2 ** 26}, str(tmp_path), 0, []
    ctx.order = dict(kind="exp_ops", order_id="0001-1")
    p = nm_exp_ops.Packer(ctx, mb=1, seconds=60)
    for i in range(n):
        p.put(dict(part=f"u{i}"), dict(i=i), None)
    p.flush()
    r = ctx._results[0]
    return r, open(os.path.join(str(tmp_path), r["name"]), "rb").read()


def test_the_index_check_accepts_an_evicted_row_and_refetches_a_changed_one(tmp_path, monkeypatch):
    r, data = packed(tmp_path)
    fetched = []
    hs = handshake(tmp_path, SimpleNamespace(jget=lambda n, binary: fetched.append(n) or data))
    for i in range(3):
        hs.dest[f"nm_exp_ops_0001-1_u{i}.json"] = str(tmp_path / f"results/{i}/u{i}.json")
    assert hs.take_pack(r["name"], None, lambda n: data)
    hs._fetch_verified_body(r, None, {})
    assert not fetched                                    # all three files are here and match
    os.remove(tmp_path / "results/1/u1.json")
    monkeypatch.setattr(hf_sync, "evicted_ok", lambda *a: True)
    hs._fetch_verified_body(r, None, {})
    assert not fetched                                    # uploaded, verified and evicted: no second download
    (tmp_path / "results/2/u2.json").write_text("changed")
    hs._fetch_verified_body(r, None, {})
    assert fetched == [r["name"]] and json.loads((tmp_path / "results/2/u2.json").read_text()) == dict(i=2)
    with pytest.raises(PS.BadPack):
        hs._fetch_verified_body(dict(r, sha256="0" * 64), None, {})


def test_the_pool_takes_the_side_fetchers_copy_and_neither_fetches_the_others(tmp_path):
    r, data = packed(tmp_path)
    early = tmp_path / "early"
    early.mkdir()
    hs, no = handshake(tmp_path), lambda n: pytest.fail("downloaded")
    assert ls.take_turn(str(early), r["name"])                                    # the side fetcher starts on it
    assert hs.take_pack(r["name"], str(early), no) is False
    (early / r["name"]).write_bytes(data)
    ls.end_turn(str(early), r["name"])
    assert hs.take_pack(r["name"], str(early), no) is True
    assert ls.is_taken(str(early), r["name"]) and os.listdir(early) == [r["name"]]          # an empty marker: no second copy
    assert ls.take_turn(str(early), "x") and not ls.take_turn(str(early), "x")
    assert ls.take_turn(str(early), "x", now=lambda: time.time() + ls.TURN_STALE_S + 1)      # its downloader died


def test_a_lost_hosts_packs_are_opened_from_the_side_fetchers_folder(tmp_path):
    r, data = packed(tmp_path)
    (tmp_path / "early").mkdir()
    (tmp_path / "early" / r["name"]).write_bytes(data)
    w = PS.StreamWorker.__new__(PS.StreamWorker)
    done, released = [], []
    w.pool = SimpleNamespace(queue=SimpleNamespace(done=lambda u, f, worker: done.append(u) or True, release=lambda u, k, why: released.append((u, k)) or []),
                             now=time.time, unit_done=lambda u: None, event=lambda *a, **k: None)
    w.wid, w.units_done, w.done_at, w.last_done_at, w.save, w.say = "w01", 0, [], None, lambda: None, lambda m: None
    w.path = lambda n: str(tmp_path / n)
    w.hs, w.batch, w.ahead = handshake(tmp_path), dict(batch_id="a"), []
    w.session = SimpleNamespace(local_dirs=lambda: [str(tmp_path / "early")])
    need = {u: [(f"nm_exp_ops_0001-1_{u}.json", str(tmp_path / f"results/{u}/{u}.json"))] for u in ("u0", "u1", "u2")}
    late = {"v0": [("nm_exp_ops_0002-1_v0.json", str(tmp_path / "results/v0/v0.json"))]}
    for pairs in (need | late).values():
        w.hs.dest.update(pairs)
    w.sent = dict(a=dict(num=1, kind="exp_ops", oid="0001-1", need=need, left=list(need)), b=dict(num=2, kind="exp_ops", oid="0002-1", need=late, left=["v0"]))
    later = {"x0": [("nm_exp_ops_0003-1_x0.json", str(tmp_path / "results/x0/x0.json"))]}
    w.sent["c"] = dict(num=3, kind="exp_ops", oid="0003-1", need=later, left=["x0"])
    w.hs.indexed["1"] = {}                         # the host had ended order 1: it was running order 2
    assert w._lost_all() == "lost"
    assert done == ["u0", "u1", "u2"] and (["v0"], "loss") in released and (["x0"], "free") in released


def test_a_cancel_does_not_wait_for_the_side_fetcher(tmp_path):
    r, data = packed(tmp_path)
    early = tmp_path / "early"
    early.mkdir()
    hs = handshake(tmp_path, SimpleNamespace(jget=lambda n, binary: data))
    assert ls.take_turn(str(early), r["name"])
    pauses = []
    hs.pause, hs.hurry = lambda: pauses.append(1), lambda: len(pauses) >= 2
    hs._fetch_verified_body(r, str(early), {})
    assert len(pauses) == 2 and hs.pack_ok(r["name"], (r["bytes"], r["sha256"]))


def test_the_packer_keeps_the_size_limit_and_new_names_after_a_restart(tmp_path):
    ctx = nm_job.Ctx.__new__(nm_job.Ctx)
    ctx.cfg, ctx.out_dir, ctx.restarts, ctx._results = {"orders.result_max_bytes": 2 ** 26}, str(tmp_path), 1, []
    ctx.order = dict(kind="exp_ops", order_id="0001-1")
    p = nm_exp_ops.Packer(ctx, mb=0.01, seconds=60)
    for i, n in enumerate((4000, 4000, 4000, 20000)):
        p.put(dict(part=f"u{i}"), dict(x="a" * n), None)
    p.flush()
    assert [r["name"] for r in ctx._results] == ["nm_exp_ops_0001-1_pack-1001.npz", "nm_exp_ops_0001-1_u3.json", "nm_exp_ops_0001-1_pack-1002.npz"]
    assert all(nm_orders.PACK_RE.match(n) and nm_orders.parse_result_name(n) for n in (r["name"] for r in ctx._results) if "pack" in n)
    slow = nm_exp_ops.Packer(ctx, mb=1, seconds=0)
    slow.put(dict(part="u9"), dict(i=9), None)
    assert not slow.files                                          # a slow row does not wait for the next one


@pytest.mark.parametrize("bad", [-1, 5, 1.0, True])
def test_the_pool_refuses_other_numbers(tmp_path, bad):
    with pytest.raises(ValueError, match="rows_ahead"):
        GP.Pool(str(tmp_path / "w"), SimpleNamespace(cfg=dict, unit_minutes=lambda u: 1), None, max_gpus=1, max_usd=1, max_minutes=1, hourly_usd=1, rows_ahead=bad)
