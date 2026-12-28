"""How long the GPU waits for downloads, with and without rows ahead (not a test; about 4 minutes): ``python tests/bench_pool_stream.py``

A row is a tenth of the real size: 0.075 s of work and 0.98 MB, packs of 6 MB, a 0.5 s poll and 0.04 s a request. The line's speed is not scaled.
So ten times the measured seconds is a full-size row. 9 MB/s and 0.4 s a request are assumed values."""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_pool_stream import Rig  # noqa: E402

N = 90

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        for mb_s in (9.0, 4.5):
            for ahead in (0, 1, 2, 3):
                here = Path(tmp) / f"{mb_s}-{ahead}"
                here.mkdir()
                r = Rig(here, ahead, n=N, seconds=0.075, kb=957, mb=6.0, link=dict(mb_s=mb_s, wait_s=0.04), batch_minutes=15, tick_s=0.5)
                assert r.run()["left"] == 0
                span = max(s["done_at"] for s in r.pool.queue.st.values()) - r.rows()[0][0]
                print(f"{mb_s} MB/s, {ahead} ahead: GPU still {r.still():.1f} s of {span:.1f} s; {10 * span / N:.2f} s a full-size row", flush=True)
                r.end()
