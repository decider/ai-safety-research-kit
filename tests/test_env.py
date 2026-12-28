"""Settings under two names (interplab/common/env.py), and the key and address of the API client."""
import pytest

from interplab.common import env, live_lock, llm, no_batches


def test_the_new_name_wins_and_the_old_one_still_works():
    assert env.get("X", env={"FACTORY_X": "old"}) == "old"
    assert env.get("X", env={"FACTORY_X": "old", "INTERPLAB_X": "new"}) == "new"
    assert env.get("X", "none", env={}) == "none"


def test_a_switch_set_under_either_name_is_on():
    assert env.on("X", env={"FACTORY_X": "1", "INTERPLAB_X": "0"}) and env.on("X", env={"INTERPLAB_X": "1"})
    assert not env.on("X", env={"FACTORY_X": "yes"}) and not env.on("X", env={})


def test_batches_are_off_unless_the_user_lifts_the_ban(monkeypatch):
    for name in ("INTERPLAB_OWNER_ALLOWS_BATCHES", "FACTORY_OWNER_ALLOWS_BATCHES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OTHER_OWNER_ALLOWS_BATCHES", "1")                 # another project's name for the switch: no effect
    with pytest.raises(no_batches.BatchesBanned):
        llm.MockClient().messages.batches.create(requests=[])
    monkeypatch.setenv("INTERPLAB_OWNER_ALLOWS_BATCHES", "1")
    no_batches.check("here")


def test_the_new_key_never_follows_an_agents_own_address(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://elsewhere")
    monkeypatch.setenv("FACTORY_ANTHROPIC_KEY", "old")
    monkeypatch.delenv("INTERPLAB_ANTHROPIC_KEY", raising=False)
    monkeypatch.delenv("INTERPLAB_ANTHROPIC_BASE_URL", raising=False)
    assert llm.credentials() == {"api_key": "old"}
    monkeypatch.setenv("INTERPLAB_ANTHROPIC_KEY", "new")
    assert llm.credentials() == {"api_key": "new", "base_url": llm.DEFAULT_API_BASE}


def test_the_live_lock_sits_at_the_checkouts_root():
    root = live_lock.REPO_ROOT
    assert (root / ".git").exists() or root == live_lock.HERE.parents[2]
