"""Send rows ahead, and fetch many rows in one download (off by default: ``Pool(rows_ahead=N)``, spec ``hardware.rows_ahead``).

Without it a worker sends the next batch only when the last file of the batch before it is here, so the GPU waits for every
download. With it N more batches wait on the host, which starts the next one by itself, and the host puts the files of many units
into one result file, a pack (``nm_exp_ops.Packer``).

- **Same files.** A pack is opened here and each unit's files are written to its own folder, byte for byte as without packs. The
  pack itself is not kept: one copy of each result, as before, and uploads and eviction see the same files.
- **Checks.** Each file inside is checked against the sha256 the host wrote beside it when it arrives, and each pack against the
  order's index, as every result file is. A pack that does not match is fetched again.
- **The side fetcher** (``early/``) still copies results. It and the pool ask ``lambda_session.take_turn`` first, so they
  fetch different packs side by side and none twice.
- **A lost host** loses at most the rows of the batches it holds (N + 1). Only the order it was running (the oldest without an
  index) counts as a loss for its units.
- **Limits.** A batch is sent ahead only when it and all the host still holds fit the worker's time (``Pool._claim_once``), and
  only between units the adapter allows (``may_go_ahead``: recordings, not draws). ``hs.held_minutes`` tells the study's
  ``before_order`` how much work the host already holds, so that its time reserve covers the wait too. If the
  study's ``before_order`` refuses a batch, nothing more is sent ahead: the rows on the host are fetched first, then the refusal
  counts as it does without this module.
"""
import io
import json
import os
import zipfile

from interplab.common import io as cio
from interplab.host import nm_orders
from interplab.infra import gpu_transport as GT
from interplab.infra import lambda_session as ls
from interplab.infra.gpu_pool import PoolHandshake, Worker, drop_early, is_disk_error


class BadPack(RuntimeError):
    pass


def open_pack(data):
    """{file name: bytes} of a pack; ``BadPack`` when a file is missing, extra or differs from its sha256."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            want = {f["name"]: (f["bytes"], f["sha256"]) for f in json.loads(z.read("index.json"))["files"]}
            files = {n: z.read(n) for n in z.namelist() if n != "index.json"}
    except (zipfile.BadZipFile, KeyError, ValueError, TypeError, EOFError) as e:
        raise BadPack(f"unreadable: {type(e).__name__}: {e}") from e
    if {n: (len(b), nm_orders.sha256_bytes(b)) for n, b in files.items()} != want:
        raise BadPack("a file inside is missing or does not match its sha256")
    return files


class StreamHandshake(PoolHandshake):
    """``packs``: what was opened, {pack: {bytes, sha256, files: {host name: [bytes, sha256, path]}}}, kept in ``packs.json``
    so that a restarted sender opens nothing twice."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.packs_path = os.path.join(self.dir, "packs.json")
        self.packs = cio.read_json(self.packs_path, {}, missing_ok=True) or {}

    def files(self):
        """{host name: (pack, bytes, sha256)} of every file that came in a pack."""
        return {n: (pack, f[0], f[1]) for pack, rec in self.packs.items() for n, f in rec["files"].items()}

    def pack_ok(self, name, expect):
        """Opened before, the same pack as the index names, and each file here still matches (or was evicted after a verified upload)."""
        rec = self.packs.get(name)
        if not rec or (rec["bytes"], rec["sha256"]) != tuple(expect):
            return False
        return all(os.path.getsize(path) == size and nm_orders.sha256_file(path) == sha if os.path.isfile(path)
                   else self.accepted_without_file(path, dict(bytes=size, sha256=sha)) for size, sha, path in rec["files"].values())

    def keep_pack(self, name, data, expect=None):
        """Check a pack, write its files to their units' folders, note it."""
        got = (len(data), nm_orders.sha256_bytes(data))
        if expect is not None and got != tuple(expect):
            raise BadPack(f"{name}: sha256 or size does not match its index")
        order = name[:name.rindex("_pack-") + 1]
        files = {}
        for part, b in open_pack(data).items():
            path = self.result_path(order + part)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            nm_orders.atomic_write(path, b)
            files[order + part] = [len(b), nm_orders.sha256_bytes(b), path]
        self.packs[name] = dict(bytes=got[0], sha256=got[1], files=files)
        nm_orders.atomic_json(self.packs_path, self.packs)

    def take_pack(self, name, early_dir, get, expect=None):
        """Open pack ``name``: the side fetcher's copy when it has one, else ``get(name)``. False when the side fetcher is downloading it now."""
        if not ls.take_turn(early_dir, name):
            return False
        try:
            try:
                with open(os.path.join(early_dir or "", name), "rb") as fh:
                    early = fh.read()
                self.keep_pack(name, early, expect)
            except (OSError, BadPack) as e:           # none, an empty one (a marker) or a bad one: fetch it
                if is_disk_error(e):
                    raise
                for left in (2, 1, 0):
                    self.before_download(None)
                    try:
                        self.keep_pack(name, get(name), expect)
                        break
                    except BadPack:
                        if not left:
                            raise
            drop_early(early_dir, name)
            return True
        finally:
            ls.end_turn(early_dir, name)

    def _fetch_verified_body(self, r, early_dir, metrics):
        name = r["name"]
        if not nm_orders.PACK_RE.match(name):
            return super()._fetch_verified_body(r, early_dir, metrics)
        expect = (r["bytes"], r["sha256"])
        metrics["state"] = "cached_local"
        if not self.pack_ok(name, expect):
            metrics["state"] = "downloaded"
            get = lambda n: self.t.jget(n, binary=True)      # noqa: E731
            while not self.take_pack(name, early_dir, get, expect):
                if self.hurry():                             # a cancel does not wait for the side fetcher: a second download is cheaper
                    self.take_pack(name, None, get, expect)
                    break
                self.pause()
        return self.result_path(name)

    pause = staticmethod(lambda: None)      # the worker sets it: one second
    hurry = staticmethod(lambda: False)     # the worker sets it: the pool is cancelling
    held_minutes = 0.0                      # estimated minutes of work on the host when an order is about to be sent

    def accepted_without_file(self, dst, r):
        """An opened pack counts as here: its files are."""
        name = os.path.basename(dst)
        if name in self.packs:
            return self.pack_ok(name, (r["bytes"], r["sha256"]))
        return super().accepted_without_file(dst, r)


class StreamWorker(Worker):
    """``self.batch`` is the batch the host is on (or the oldest one with files still to fetch), ``self.ahead`` those sent behind it
    (``ahead.json``). ``self.sent``: {batch id: {num, kind, oid, need, left}} of both, ``left`` being the units not here yet."""
    handshake_type = StreamHandshake

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.sent, self.refused = {}, False

    # -- records
    def _order(self, units):
        kind, args = super()._order(units)
        pack = getattr(self.pool.adapter, "pack", None)
        return kind, dict(args, pack=pack) if pack else args

    def _save_ahead(self):
        nm_orders.atomic_json(self.path("ahead.json"), self.ahead)

    def _save_sent(self, b):
        super()._save_sent(b) if b is self.batch else self._save_ahead()

    def _next_ahead(self):
        if not self.ahead:
            return False
        self.batch = self.ahead.pop(0)
        nm_orders.atomic_json(self.path("batch.json"), self.batch)      # first: a kill in between leaves it in both files
        self._save_ahead()
        return True

    def _resume_batch(self):
        run = self.host.state().get("run_id")
        front = cio.read_json(self.path("batch.json"), None, missing_ok=True)
        ahead = [b for b in cio.read_json(self.path("ahead.json"), [], missing_ok=True) or []
                 if b.get("run_id") == run and b["batch_id"] != (front or {}).get("batch_id")]
        if front is None and ahead:
            front = ahead.pop(0)
            nm_orders.atomic_json(self.path("batch.json"), front)
        self.ahead = ahead if front and front.get("run_id") == run else []
        self._save_ahead()
        for b in self.ahead:
            self.pool.queue.adopt(b["units"], self.wid, b["batch_id"])
        super()._resume_batch()

    # -- sending
    def _send(self, b):
        if b["batch_id"] not in self.sent:
            self.hs.held_minutes = sum(self.pool.queue.minutes[u] for s in self.sent.values() for u in s["left"])
            num, kind, oid, need = self._send_order(b)
            self.sent[b["batch_id"]] = dict(num=num, kind=kind, oid=oid, need=need,
                                            left=[u for u in b["units"] if self.pool.queue.state_of(u) == "claimed"])
        return self.sent[b["batch_id"]]

    def _may_go_ahead(self, b):
        may, units = getattr(self.pool.adapter, "may_go_ahead", None), self.pool.queue.units
        return may is None or may([units[u] for u in b["units"]])

    def _top_up(self):
        """Keep ``rows_ahead`` batches on the host behind the current one."""
        p = self.pool
        if not self._may_go_ahead(self.batch):
            return
        while not self.refused and not p.cancelling():
            b = next((b for b in self.ahead if b["batch_id"] not in self.sent), None)
            if b is None:
                if len(self.ahead) >= p.rows_ahead:
                    return
                _, ids = p._claim_once(self)
                if not ids:
                    return
                b = self._new_batch(ids, "ahead.json")
                self.ahead.append(b)
            if not self._may_go_ahead(b):          # claimed, but it waits here until the host is free
                return
            try:
                self._send(b)
            except Exception as e:   # noqa: BLE001  tried again, and raised, once this batch is the current one
                if is_disk_error(e):
                    raise
                self.refused = True
                self.say(f"{b['batch_id']} not sent ahead ({type(e).__name__}: {str(e)[:200]}); the rows on the host come first")

    # -- fetching
    def _collect(self, ed, top_up=False):
        """Fetch what the host has finished, oldest first; True when anything came."""
        moved = False
        names = self.net(self.hs.t.jlist)
        for s in list(self.sent.values()):
            start = nm_orders.result_name(s["kind"], s["oid"], "pack")[:-len(".json")] + "-"
            for name in sorted(n for n in names if n.startswith(start) and nm_orders.PACK_RE.match(n) and n not in self.hs.packs):
                if top_up and self.pool.cancelling():
                    return True
                if self.hs.take_pack(name, ed, lambda n: self.net(self.hs.t.jget, n, True)):
                    moved = True
                    self._note_done()
                    if top_up:
                        self._top_up()
            for uid in [u for u in s["left"] if all(h in names for h, _ in s["need"][u])]:       # written alone: a batch op's, or one too big for a pack
                self._fetch_unit(uid, s["need"][uid])
                s["left"].remove(uid)
                moved = True
        self.net(self.hs.poll, ed)
        self._sweep_early(ed)
        return self._note_done() or moved

    def _note_done(self):
        """Mark the units whose files all came in packs."""
        p, have, n = self.pool, self.hs.files(), 0
        for s in self.sent.values():
            for uid in [u for u in s["left"] if all(h in have for h, _ in s["need"][u])]:
                files = {os.path.basename(dest): dict(host_name=h, bytes=have[h][1], sha256=have[h][2], pack=have[h][0]) for h, dest in s["need"][uid]}
                s["left"].remove(uid)
                if p.queue.done(uid, files, worker=self.wid):
                    n += 1
                    self.units_done += 1
                    self.last_done_at = p.now()
                    self.done_at.append(self.last_done_at)
                    p.unit_done(uid)
        if n:
            self.save()
        return n > 0

    # -- one batch
    def _run_batch(self):
        p, b = self.pool, self.batch
        self.hs.pause, self.hs.hurry = lambda: p.sleep(1.0), p.cancelling
        self.refused = False
        front, since = self._send(b), p.now()
        for x in self.ahead:                      # after a restart: know every file's place before anything is fetched
            if x.get("sent_at"):
                self._send(x)
        ed = GT.early_dir(self.session)
        stall_s = p.stall_seconds([p.queue.minutes[u] for u in front["left"]])
        while front["left"]:
            self._top_up()
            moved = self._collect(ed, top_up=True)
            if not front["left"]:
                break
            if p.cancelling():
                return self._cut_all(ed)
            doc = self.hs.indexed.get(str(front["num"]))
            if doc is not None:
                self._collect(ed)              # a file written alone right before the index is not a missing one
                if not front["left"]:
                    break
                out = self._resolve_index(doc, front["left"], front["need"])
                self.sent.pop(b["batch_id"])
                return out
            if not self.session.alive():
                return self._lost_all()
            in_setup = p.setup_minutes is not None and self._in_setup()
            if in_setup and p.now() - self.setup_seen_at > p.setup_minutes * 60.0:
                return self._setup_timeout(front["left"], f"no serving phase {p.setup_minutes:g} min after the first setup sighting")
            if p.now() - max(since, self.last_done_at or 0) > stall_s:
                if in_setup:
                    return self._setup_timeout(front["left"], f"no serving phase {stall_s / 60:.1f} min after the order")
                return self._stalled(front["left"], stall_s)
            self.save()
            if not moved:
                p.sleep(p.tick_s)
        self.sent.pop(b["batch_id"])
        return "ok"

    def _drop_ahead(self):
        self.ahead, self.sent = [], {}
        self._save_ahead()

    def _cut_all(self, ed):
        """The pool is cancelled: as ``Worker._cut``, for every batch the host holds. A cut host ends the queued orders at once."""
        p = self.pool
        left = lambda: [u for s in self.sent.values() for u in s["left"]]        # noqa: E731
        t0, ended = p.now(), False
        try:
            self.net(self.hs.send_cut)
        except Exception as e:   # noqa: BLE001  the host is terminated below instead
            self.say(f"pool cancelled: the cut file was not sent ({repr(e)[:200]})")
        self.say(f"pool cancelled: waiting up to {p.cancel_grace_s:.0f} s for {len(self.sent)} orders ({len(left())} units) to end")
        p.event("worker_cut", worker=self.wid, batch=self.batch["batch_id"], units=len(left()))
        while True:
            try:
                self._collect(ed)
            except Exception as e:   # noqa: BLE001  (Crashed is a BaseException and passes)
                self.say(f"cut wait error {repr(e)[:200]}")
                break
            ended = all(str(s["num"]) in self.hs.indexed for s in self.sent.values()) or not self.session.alive()
            if ended or p.now() - t0 >= p.cancel_grace_s:
                if ended and self.session.alive():
                    try:
                        self._collect(ed)      # a file written alone right before the index
                    except Exception as e:   # noqa: BLE001
                        self.say(f"cut wait error {repr(e)[:200]}")
                break
            p.sleep(p.tick_s)
        self.cut_overdue = not ended
        n = len(p.queue.claimed_by(self.wid))
        p.queue.release_worker(self.wid, "free", "pool cancelled before this unit finished")
        self._drop_ahead()
        self.say(f"cut after {p.now() - t0:.1f} s: {n} units back to the queue{'' if ended else '; the host did not end its orders, so it is terminated now'}")
        return "cancelled"

    def _lost_all(self):
        """The host is gone: open the packs the side fetcher copied, then as ``Worker._lost`` for each batch."""
        for d in list(self.session.local_dirs() or []) if hasattr(self.session, "local_dirs") else []:
            for name in sorted(os.listdir(d)) if os.path.isdir(d) else []:
                if nm_orders.PACK_RE.match(name) and name not in self.hs.packs and os.path.getsize(os.path.join(d, name)):
                    try:
                        with open(os.path.join(d, name), "rb") as fh:
                            self.hs.keep_pack(name, fh.read())
                    except BadPack as e:
                        self.say(f"{name} in {os.path.basename(d)}/ not used: {e}")
        self._note_done()
        running = next((b for b, s in self.sent.items() if str(s["num"]) not in self.hs.indexed), None)
        for batch_id, s in self.sent.items():
            self._lost(s["left"], s["need"], s["kind"], s["oid"], "loss" if batch_id == running else "free")
        self._drop_ahead()
        return "lost"
