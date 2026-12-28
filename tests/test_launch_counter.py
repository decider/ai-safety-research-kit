"""The launch counter at the POST itself: `lambda_session.Launcher.try_launch` counts each launch request before it is made, when a pool's
`max_launches` is on (env INTERPLAB_LAUNCH_LIMIT_FILE). A mocked API stands in for the provider: no network, nothing rented, no sleeps.

Covered: a refused POST (no second POST, in the single-request mode and in the many-region mode), a POST that errored after the instance existed (counted
before the call, never retried by a later controller), a corrupt or missing counter (no POST), a limit of 2 (the third request is refused), and the flips
(the same runs without the counter do post again, which shows each test can fail)."""
import io
import json
import os
import urllib.error

import pytest

from interplab.infra import lambda_session as ls
from interplab.infra import launch_counter as LC


def listing(price=429):
    return {'gpu': {'instance_type': {'price_cents_per_hour': price},
                    'regions_with_capacity_available': [{'name': 'a'}, {'name': 'b'}]}}


def launcher(tmp_path, name='state', **kwargs):
    job = tmp_path / 'job'
    job.mkdir(exist_ok=True)
    return ls.Launcher(str(tmp_path / name), str(job), '', [], 30, ['gpu'], ssh_key='test-key', sleep=lambda _: None, now=lambda: 100, **kwargs)


@pytest.fixture
def counter(tmp_path, monkeypatch):
    path = str(tmp_path / 'launch_limit.json')
    LC.start(path, 1)
    monkeypatch.setenv(LC.ENV, path)
    monkeypatch.delenv('INTERPLAB_SINGLE_LAUNCH_POST', raising=False)
    return path


def refusing_api(posts, code=400):
    def api(method, path, body=None):
        if method == 'GET':
            return {'data': []}
        posts.append(body)
        raise urllib.error.HTTPError('x', code, 'refused', {}, io.BytesIO(b'{}'))
    return api


def state(path):
    return json.load(open(path))


# ---- a refused POST: no second POST -----------------------------------------------------------------------------------------------------------------------
def test_a_refused_single_request_is_counted_and_a_later_try_posts_nothing(tmp_path, monkeypatch, counter):
    monkeypatch.setenv('INTERPLAB_SINGLE_LAUNCH_POST', '1')
    posts = []
    monkeypatch.setattr(ls, 'api', refusing_api(posts, 403))
    with pytest.raises(RuntimeError, match='single launch request refused'):
        launcher(tmp_path).try_launch(listing())
    assert len(posts) == 1 and state(counter)['posts'] == 1
    with pytest.raises(LC.LaunchLimit, match='launch limit reached'):
        launcher(tmp_path, 'state2').try_launch(listing())                                  # a controller retry, with a fresh session record
    assert len(posts) == 1


def test_a_refusal_in_one_region_does_not_let_the_second_region_be_tried(tmp_path, monkeypatch, counter):
    posts = []
    monkeypatch.setattr(ls, 'api', refusing_api(posts, 400))
    obj = launcher(tmp_path)
    with pytest.raises(LC.LaunchLimit):
        obj.try_launch(listing())                                                            # region a refused (counted); region b would be a second request
    assert len(posts) == 1 and state(counter)['posts'] == 1
    assert not ls.Session(obj.s.state).r.get('launch_pending')                               # the refused attempt leaves no pending receipt


def test_flip_without_the_counter_the_second_region_is_posted(tmp_path, monkeypatch):
    monkeypatch.delenv(LC.ENV, raising=False)
    monkeypatch.delenv('INTERPLAB_SINGLE_LAUNCH_POST', raising=False)
    posts = []

    def api(method, path, body=None):
        if method == 'GET':
            return {'data': []}
        posts.append(body)
        if len(posts) == 1:
            raise urllib.error.HTTPError('x', 400, 'refused', {}, io.BytesIO(b'{}'))
        return {'data': {'instance_ids': ['i-2']}}
    monkeypatch.setattr(ls, 'api', api)
    assert launcher(tmp_path).try_launch(listing()) is True and len(posts) == 2


# ---- a POST that errored after the instance existed: counted, never retried -----------------------------------------------------------------------------
def test_a_post_that_timed_out_after_the_instance_existed_is_counted_before_the_call_and_never_retried(tmp_path, monkeypatch, counter):
    seen, posts, names = [], [], []

    def api(method, path, body=None):
        if method == 'GET':
            return {'data': [{'name': names[0], 'id': 'i-1', 'status': 'booting'}]} if names else {'data': []}
        seen.append(state(counter)['posts'])                                                  # what a crash right now would leave
        posts.append(body)
        names.append(body['name'])
        raise TimeoutError('the answer never came; the instance exists')
    monkeypatch.setattr(ls, 'api', api)
    assert launcher(tmp_path).try_launch(listing()) is True                                   # resolved by name: the instance is ours
    assert seen == [1] and len(posts) == 1                                                    # counted before the request went out
    with pytest.raises(LC.LaunchLimit):
        launcher(tmp_path, 'state2').try_launch(listing())                                    # a new controller on a new record: no second instance
    assert len(posts) == 1 and state(counter)['posts'] == 1


def test_an_unresolved_timeout_is_one_request_and_the_retry_is_refused_by_the_counter_too(tmp_path, monkeypatch, counter):
    posts = []

    def api(method, path, body=None):
        if method == 'GET':
            return {'data': []}
        posts.append(body)
        raise TimeoutError('timeout')
    monkeypatch.setattr(ls, 'api', api)
    with pytest.raises(ls.LaunchUnknown):
        launcher(tmp_path).try_launch(listing())
    with pytest.raises(LC.LaunchLimit):
        launcher(tmp_path, 'state2').try_launch(listing())
    assert len(posts) == 1


# ---- fail closed ------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('content', ['{broken', '[]', json.dumps(LC.fresh(1) | dict(posts=-1)), json.dumps(LC.fresh(None)), ''])
def test_a_corrupt_counter_or_one_with_no_limit_means_no_post(tmp_path, monkeypatch, counter, content):
    with open(counter, 'w') as fh:
        fh.write(content)
    monkeypatch.setattr(ls, 'api', lambda *a, **k: pytest.fail('no request may be made'))
    obj = launcher(tmp_path)
    with pytest.raises(LC.LaunchLimit):
        obj.try_launch(listing())
    assert open(counter).read() == content and not ls.Session(obj.s.state).r.get('launch_pending')


def test_a_missing_counter_while_the_variable_is_set_means_no_post(tmp_path, monkeypatch, counter):
    os.remove(counter)
    monkeypatch.setattr(ls, 'api', lambda *a, **k: pytest.fail('no request may be made'))
    with pytest.raises(LC.LaunchLimit, match='missing'):
        launcher(tmp_path).try_launch(listing())


# ---- a limit of 2 -----------------------------------------------------------------------------------------------------------------------------------------------
def test_a_limit_of_two_allows_two_requests_and_refuses_the_third(tmp_path, monkeypatch, counter):
    os.remove(counter)                                                                        # the fixture's file says 1, and the smaller number rules: start a fresh one
    LC.start(counter, 2)
    posts = []
    monkeypatch.setattr(ls, 'api', refusing_api(posts, 409))
    monkeypatch.setenv('INTERPLAB_SINGLE_LAUNCH_POST', '1')
    for name in ('s1', 's2'):
        with pytest.raises(RuntimeError, match='single launch request refused'):
            launcher(tmp_path, name).try_launch(listing())
    with pytest.raises(LC.LaunchLimit):
        launcher(tmp_path, 's3').try_launch(listing())
    assert len(posts) == 2 and state(counter)['posts'] == 2


# ---- the counter module -----------------------------------------------------------------------------------------------------------------------------------------
def test_the_counter_rules(tmp_path):
    path = str(tmp_path / 'c.json')
    assert LC.load(path) == LC.fresh()                                                        # a missing file is a run that has not started
    assert LC.start(path, 3)['max_launches'] == 3 and LC.start(path, 5)['max_launches'] == 3      # a larger restart value does not raise it
    assert LC.take_slot(path, 'w01', 'start', 3, reserve=True) == 1 and LC.load(path)['reserved'] == ['w01']
    assert LC.take_slot(path, 'w01', 'launch', 3, reserve=False) == 1 and LC.load(path)['reserved'] == []      # the launch consumes its slot
    assert LC.take_slot(path, 'w01', 'again', 3, reserve=False) == 2                           # a second launch of the same worker is a new allocation
    LC.take_slot(path, 'w02', 'start', 3, reserve=True)
    with pytest.raises(LC.LaunchLimit, match='launch limit reached'):
        LC.take_slot(path, 'w03', 'start', 3, reserve=True)
    assert LC.take_post(path, 'x') == 1
    assert LC.load(path)['allocations'] == 3 and LC.load(path)['posts'] == 1
