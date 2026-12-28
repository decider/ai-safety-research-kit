"""The generated boot script, run in bash with a fake network, uv, pip and clock (no network, no spend)."""
import argparse
import json
import os
import shutil
import subprocess
import sys

import pytest

from interplab.infra import lambda_session as ls

# What the script needs from the machine. No uv, curl, python or pip: those are the fakes.
TOOLS = ("bash", "sh", "base64", "tar", "xz", "mkdir", "chmod", "rm", "cat", "du", "cut", "seq", "timeout", "env", "touch", "printf", "cp", "grep")

FAKE_DATE = 'now=$(cat "$T/clock")\ncase "$1" in *%N*) echo "$now.0";; *) echo "$now";; esac\n'
FAKE_SLEEP = '[ "$1" = 10 ] && exec "$REAL_SLEEP" 0.2\necho "$1" >> "$T/sleeps"; echo $(( $(cat "$T/clock") + $1 )) > "$T/clock"\n'   # 10: the cache sampler
MAKE_UV = 'mkdir -p "$HOME/.local/bin"; cp "$T/uv.fake" "$HOME/.local/bin/uv"; chmod +x "$HOME/.local/bin/uv"'
FAKE_CURL = '''case "$*" in
  *install.sh*) echo try >> "$T/installs"; [ "$UV_BY_CURL" = 1 ] && [ "$(cat "$T/clock")" -ge "$NET_UP" ] || exit 6; cat "$T/make_uv.sh";;
  *) echo "$(cat "$T/clock")" >> "$T/probes"; [ "$(cat "$T/clock")" -ge "$NET_UP" ] || exit 6;;
esac
'''
FAKE_UV = '''echo "$*" >> "$T/uv.calls"
case "$1 $2" in
  "venv "*) echo v >> "$T/venvs"; [ "$(grep -c . "$T/venvs")" -gt "${VENV_FAILS:-0}" ] || exit 1; d="${@: -1}"; mkdir -p "$d/bin"; : > "$d/bin/activate";;
  "pip install") [ "$PIP_PKGS_OK" = 1 ] || exit 1;;
esac
'''
FAKE_PYTHON = '''case "$*" in
  "-m pip install"*) echo "$*" >> "$T/pip.calls"
    case "$*" in *--break-system-packages*) exit 2;; esac          # the image's pip does not know the flag
    [ "$UV_BY_PIP" = 1 ] && [ "$(cat "$T/clock")" -ge "$NET_UP" ] || exit 1; . "$T/make_uv.sh";;
  "-c "*) exit ${PREFETCH_RC:-0};;
esac
'''


def boot(tmp_path, monkeypatch, setup="uv pip install x", net_up=0, uv_by_curl=1, uv_by_pip=1, pkgs_ok=1, prefetch_rc=0, venv_fails=0):
    """Builds the script for a job that touches `ran`, runs it, and returns what happened."""
    T = tmp_path
    home, work, fake, real = T / "root", T / "work", T / "fake", T / "tools"
    job = T / "job"
    for d in (job, fake, real):
        d.mkdir()
    (job / "f.txt").write_text("x")
    for name in TOOLS:
        if found := shutil.which(name):
            os.symlink(found, real / name)
    for name, body in dict(date=FAKE_DATE, sleep=FAKE_SLEEP, curl=FAKE_CURL, python3=FAKE_PYTHON, python=FAKE_PYTHON, **{"nvidia-smi": "", "chown": ""}).items():
        (fake / name).write_text("#!/bin/bash\n" + body)
        (fake / name).chmod(0o755)
    (T / "uv.fake").write_text("#!/bin/bash\n" + FAKE_UV)
    (T / "make_uv.sh").write_text(MAKE_UV + "\n")
    (T / "clock").write_text("1000\n")
    monkeypatch.setattr(ls, "REMOTE", str(work))
    script = ls.boot_script(str(job), setup, [f"touch {T}/ran"]).replace("/root", str(home)).replace("/opt/venv", str(T / "venv"))
    env = dict(PATH=f"{fake}:{real}", T=str(T), REAL_SLEEP=shutil.which("sleep"), NET_UP=str(1000 + net_up), UV_BY_CURL=str(uv_by_curl),
               UV_BY_PIP=str(uv_by_pip), PIP_PKGS_OK=str(pkgs_ok), PREFETCH_RC=str(prefetch_rc), VENV_FAILS=str(venv_fails))
    subprocess.run([shutil.which("bash"), "-c", script], env=env, timeout=60, capture_output=True)
    lines = lambda name: (T / name).read_text().splitlines() if (T / name).exists() else []          # noqa: E731
    log = (work / "job.log").read_text()
    return dict(ran=(T / "ran").exists(), status=json.loads((work / "status.json").read_text()), log=log, waited=int((T / "clock").read_text()) - 1000,
                probes=lines("probes"), installs=len(lines("installs")), pip=lines("pip.calls"), uv=lines("uv.calls"),
                marks=[x.split()[1] for x in log.splitlines() if x.startswith("BOOT_T") and x.split()[1] != "hf_bytes"])


def test_network_up_at_once_costs_one_probe_and_no_sleep(tmp_path, monkeypatch):
    got = boot(tmp_path, monkeypatch)
    assert got["ran"] and got["waited"] == 0 and len(got["probes"]) == 1 and got["installs"] == 1 and not got["pip"]
    assert got["marks"].index("net_up") < got["marks"].index("uv_installed") < got["marks"].index("setup_done")
    assert got["status"]["phase"] == "setup"          # the job (here: touch) writes the next phases itself


def test_network_up_after_130_s_is_waited_for(tmp_path, monkeypatch):
    got = boot(tmp_path, monkeypatch, net_up=130)
    assert got["ran"] and 130 <= got["waited"] < 140 and "net_up" in got["marks"] and got["installs"] == 1


def test_network_never_up_ends_without_running_the_job(tmp_path, monkeypatch):
    got = boot(tmp_path, monkeypatch, net_up=10**6)
    assert not got["ran"] and "net_never" in got["marks"] and "setup_start" not in got["marks"]
    assert got["status"] == dict(phase="boot_failed", ok=False, error="uv could not be installed (net_never)")
    assert got["installs"] == 1 and 300 <= got["waited"] < 320 and len(got["pip"]) == 2          # one try (both forms of pip) after a dead wait


def test_five_tries_when_the_network_is_up_but_uv_will_not_install(tmp_path, monkeypatch):
    got = boot(tmp_path, monkeypatch, uv_by_curl=0, uv_by_pip=0)
    assert not got["ran"] and got["installs"] == 5 and len(got["pip"]) == 10 and got["status"]["error"] == "uv could not be installed (net_up)"


@pytest.mark.parametrize("fails, ran", [(1, True), (2, True), (3, False)])
def test_the_venv_is_tried_three_times(tmp_path, monkeypatch, fails, ran):
    got = boot(tmp_path, monkeypatch, venv_fails=fails)
    assert got["ran"] == ran and sum(c.startswith("venv ") for c in got["uv"]) == min(fails + 1, 3)
    assert ran or got["status"] == dict(phase="boot_failed", ok=False, error="the venv could not be made")


def test_the_filesystem_script_has_the_same_venv_retries(tmp_path):
    for fs in (None, "fb-test"):
        script = ls.boot_script(str(tmp_path), "true", ["x"], file_system=fs)
        assert "for i in 1 2 3; do rm -rf /opt/venv; uv venv" in script and "{build_venv}" not in script


def test_uv_only_by_pip_works_without_the_new_flag(tmp_path, monkeypatch):
    got = boot(tmp_path, monkeypatch, uv_by_curl=0)
    assert got["ran"] and got["installs"] == 1 and got["pip"] == ["-m pip install --user --break-system-packages uv", "-m pip install --user uv"]


def test_a_retry_loop_that_failed_three_times_stops_the_job_though_it_ends_zero(tmp_path, monkeypatch):
    setup = 'for i in 1 2 3; do timeout 9 uv pip install x && break; echo "setup retry $i"; [ "$i" -lt 3 ] || SETUP_FAILED=packages; done'
    got = boot(tmp_path, monkeypatch, setup=setup, pkgs_ok=0)
    assert not got["ran"] and sum(c.startswith("pip install") for c in got["uv"]) == 3 and "setup_done" not in got["marks"]
    assert got["status"]["phase"] == "boot_failed" and got["status"]["error"] == "setup failed (exit 0 packages)"


def test_a_setup_that_ends_non_zero_stops_the_job(tmp_path, monkeypatch):
    got = boot(tmp_path, monkeypatch, setup="uv pip install x", pkgs_ok=0)
    assert not got["ran"] and got["status"]["error"].startswith("setup failed (exit 1")


def test_the_host_job_setup_runs_the_job_and_a_failed_prefetch_stays_harmless(tmp_path, monkeypatch):
    from interplab.infra import gpu_session

    class Cfg(dict):
        def model_pin(self):
            return dict(repo="a/b", revision="0")
    cfg = Cfg({"pins.host_packages": ["x==1"], "job.prefetch_tries": 2, "job.prefetch_timeout_s": 5})
    got = boot(tmp_path, monkeypatch, setup=gpu_session.setup_command(cfg), prefetch_rc=1)
    assert got["ran"] and "boot_failed" not in got["marks"]


@pytest.mark.parametrize("done_phase", ["all_done", "ro_done"])
def test_the_controller_ends_the_session_on_a_failed_boot(tmp_path, monkeypatch, done_phase):
    monkeypatch.setattr(ls.time, "sleep", lambda s: None)
    s = ls.Session(str(tmp_path / "state"))
    s.r = dict(name="n", instance_id="i-1", deadline_unix=ls.time.time() + 10_000, hourly_usd=3.29)
    s.save()
    s.find = lambda: {"status": "active"}
    monkeypatch.setattr(ls, "jupyter", lambda inst: ("http://h", {}))
    monkeypatch.setattr(ls, "http", lambda *a, **k: {})
    reads = []
    monkeypatch.setattr(ls, "jget", lambda j, rel, binary=False, timeout=300: reads.append(rel) or json.dumps(dict(phase="boot_failed", ok=False, error="x")))
    monkeypatch.setattr(ls, "jlist", lambda j, sub="": [])
    closed = []
    s.terminate = closed.append
    ls.run_session(s, argparse.Namespace(upload=[], upload_binary=[], endpoint_wait=900, done_phase=done_phase, fail_phase=[], stop_on_error=False,
                                         fetch=[], state=str(tmp_path / "state")))
    assert closed == ["boot_failed"] and reads == ["status.json"] and s.r["final_phase"] == "boot_failed"
