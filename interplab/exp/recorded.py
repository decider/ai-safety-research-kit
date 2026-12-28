"""Read a record-only run back for its analysis: the planned rows, the ones whose activations arrived, and each read as a flat vector.

A planned row is a JSON line with an `id`. Its recording is `<run>/results/capture_<id>/*.npz`, one array a read, named `<id>__<read>`."""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np


def recorded(run, rows_file):
    """(every planned row, the planned rows that were recorded, vector(row id, read name) -> flat array)."""
    planned = [json.loads(line) for line in Path(rows_file).read_text().splitlines()]
    files = {r["id"]: sorted(found) for r in planned if (found := glob.glob(f"{glob.escape(str(run))}/results/{glob.escape('capture_' + r['id'])}/*.npz"))}

    def vector(row_id, name):
        with np.load(files[row_id][0]) as got:
            return got[f"{row_id}__{name}"].reshape(-1)
    return planned, [r for r in planned if r["id"] in files], vector
