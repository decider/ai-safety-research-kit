"""Automatic admission, same shared ledger from independent CLI processes."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from interplab.ledger import api, gate
from interplab.ledger.__main__ import main


def test_parallel_cli_reservations_and_raise(tmp_path, capsys):
    root = str(tmp_path / "ledger")
    assert main(["--root", root, "init", "--ceiling", "10"]) == 0
    def reserve(i):
        return subprocess.Popen([sys.executable, "-m", "interplab.ledger", "--root", root,
                                 "reserve", "--step", str(i), "--usd", "3", "--auto"],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    procs = [reserve(i) for i in range(8)]
    for p in procs:
        p.communicate(timeout=15)
    assert sum(p.returncode == 0 for p in procs) == 3
    assert api.status(root)["state"] == "paused"
    assert api.status(root)["projected_usd"] == "9.0000"
    assert main(["--root", root, "init", "--raise-to", "15"]) == 0
    p = reserve(10)
    p.communicate(timeout=15)
    assert p.returncode == 0
    assert api.status(root)["state"] == "warning"
    capsys.readouterr()
    assert main(["--root", root, "status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["projected_percent"] == 80


def test_gate_refuses_despite_existing_reservation_after_overrun(tmp_path, monkeypatch):
    root = tmp_path / "ledger"
    monkeypatch.setenv("INTERPLAB_LEDGER", str(root))
    api.init("10", root=root)
    api.reserve("pending", "3", root=root)
    api.settle("other", "8", root=root)
    assert "above the ceiling" in gate.reservation_problem("pending", 2)
    assert api.status(root)["state"] == "over_cap"


def test_custom_thresholds_and_explicit_reserve(tmp_path):
    root = tmp_path / "ledger"
    api.init("10", root=root, warn_percent="50", stop_percent="80")
    api.reserve("a", "5", root=root, auto=True)
    assert api.status(root)["state"] == "warning"
    with pytest.raises(api.LedgerError, match="automatic launch paused"):
        api.reserve("b", "4", root=root, auto=True)
    api.reserve("b", "4", root=root)
    assert api.status(root)["state"] == "paused"
    api.init(root=root, raise_to="20")
    assert api.status(root)["warn_percent"] == 50
    assert api.status(root)["stop_percent"] == 80
    assert api.status(root)["state"] == "ok"


def test_rounded_up_worst_case():
    assert api.fmt(api.worst_case_amount(1.0000001)) == "1.0001"


def test_reserve_study_through_real_cli_and_launch_gate(tmp_path, monkeypatch):
    root = tmp_path / "ledger"
    monkeypatch.setenv("INTERPLAB_LEDGER", str(root))
    api.init("10", root=root)
    spec_path = Path(__file__).resolve().parents[1] / "studies/exp_demo/study.json"
    cmd = [sys.executable, "-m", "interplab.ledger", "reserve-study", str(spec_path)]
    ok = subprocess.run(cmd, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert api.reserved_usd("exp_demo", root) == 1.29
    assert gate.reservation_problem("exp_demo", 1.29) is None
    duplicate = subprocess.run(cmd, capture_output=True, text=True)
    assert duplicate.returncode == 1
    assert "already has an open reservation" in duplicate.stderr
    assert api.status(root)["projected_usd"] == "1.2900"


def test_bad_status_config_fails_closed(tmp_path):
    root = tmp_path / "ledger"
    api.init("10", root=root)
    (root / "config.json").write_text('{"ceiling_usd": "0"}')
    assert main(["--root", str(root), "status"]) == 1


def test_concurrent_approved_raise_never_admits_above_then_current_ceiling(tmp_path):
    root = str(tmp_path / "ledger")
    api.init("10", root=root)
    base = [sys.executable, "-m", "interplab.ledger", "--root", root]
    procs = []
    for i in range(12):
        if i == 4:
            raise_proc = subprocess.Popen(base + ["init", "--raise-to", "20"],
                                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        procs.append(subprocess.Popen(base + ["reserve", "--step", str(i), "--usd", "3", "--auto"],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE))
    for p in procs + [raise_proc]:
        p.communicate(timeout=15)
    assert raise_proc.returncode == 0
    cap, committed = 10, 0
    for row in api.load_rows(root):
        if row["kind"] == "ceiling":
            cap = float(row["new_usd"])
        else:
            committed += float(row["usd"])
            assert committed <= cap * .9
    assert 9 <= committed <= 18
    assert api.check(root) == []
