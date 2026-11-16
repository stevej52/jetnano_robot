"""brain/look, 2026-11-15: pictures go to the local model (Gemma on the PC upstairs), shrunk to
what it can encode in time, and only her own pictures; never to the cloud.

From 2026-10-19 the whole path refused ("Cloud image transfers are disabled in the local Qwen
process"), and on 2026-11-15 a rescue in the dining room ended with no advice. Steve: "open
Gemma back up from the lockdown... make it so that they work together, Gemma and Rosie."
"""
import base64
import json
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip('rclpy')
cv2 = pytest.importorskip('cv2')
np = pytest.importorskip('numpy')
from jetnano_bringup import brain  # noqa: E402
from jetnano_bringup.brain import Brain  # noqa: E402


def picture(path, w, h):
    rng = np.random.default_rng(1)
    cv2.imwrite(str(path), rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    return str(path)


def decoded(part):
    raw = base64.standard_b64decode(part['image_url']['url'].split(',', 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def test_pictures_are_shrunk_to_what_the_model_can_encode_in_time(tmp_path):
    sheet = picture(tmp_path / 'cameras.jpg', 1200, 978)          # the camera sheet: over a minute at full size
    drawing = picture(tmp_path / 'close_up.png', 480, 480)
    parts = brain.look_content([{'path': sheet, 'label': '3. PHOTOS'}, {'path': drawing, 'label': '2. CLOSE-UP'}],
                               'What should she do?', 672, roots=[str(tmp_path)])
    assert [p['type'] for p in parts] == ['text', 'image_url', 'text', 'image_url', 'text']
    assert parts[0]['text'] == '3. PHOTOS' and parts[-1]['text'] == 'What should she do?'
    assert parts[1]['image_url']['url'].startswith('data:image/jpeg;base64,')
    assert parts[3]['image_url']['url'].startswith('data:image/png;base64,')
    assert decoded(parts[1]).shape[:2] == (548, 672)              # 1200 x 978 -> 672 wide, same shape
    assert decoded(parts[3]).shape[:2] == (480, 480)              # already small: as it is


def test_only_her_own_pictures_are_read(tmp_path):
    hers, other = tmp_path / 'audit', tmp_path / 'elsewhere'
    hers.mkdir()
    other.mkdir()
    ok = picture(hers / 'a.png', 64, 64)
    assert brain.look_content([{'path': ok}], 'q', 672, roots=[str(hers)])
    with pytest.raises(PermissionError):
        brain.look_content([{'path': picture(other / 'b.png', 64, 64)}], 'q', 672, roots=[str(hers)])
    with pytest.raises(PermissionError):                           # a way round through ..
        brain.look_content([{'path': str(hers / '..' / 'elsewhere' / 'b.png')}], 'q', 672, roots=[str(hers)])
    for bad in (str(hers / 'missing.png'), str(hers / 'notes.txt')):
        with pytest.raises(ValueError):
            brain.look_content([{'path': bad}], 'q', 672, roots=[str(hers)])
    assert '~/audit' in brain.LOOK_ROOTS and '/tmp/nav_helper' in brain.LOOK_ROOTS


class Reply:
    """What the local model's server streams back."""

    def __init__(self, words):
        self.lines = [b'data: ' + json.dumps({'choices': [{'delta': {'content': w}}]}).encode() + b'\n' for w in words]
        self.lines += [b'data: ' + json.dumps({'choices': [], 'usage': {'prompt_tokens': 1055, 'completion_tokens': 108}}).encode() + b'\n',
                       b'data: [DONE]\n']
        self.closed = False

    def __iter__(self):
        return iter(self.lines)

    def close(self):
        self.closed = True


def stand_in(tmp_path, monkeypatch, words=('{"action": "retrace",', ' "retrace_m": 0.8}'), up=True, sees=True):
    monkeypatch.setattr(brain, 'LOOK_ROOTS', (str(tmp_path),))
    log = SimpleNamespace(lines=[])
    log.info = log.warning = lambda m, **kw: log.lines.append(m)
    me = SimpleNamespace(backend='auto', local_up=up, local_url='http://local', local_model='rosie',
                         look_max_px=672, look_timeout=90.0, look_max_tokens=700,
                         _local_open=0, _local_open_lock=threading.Lock(), sent=[], reply=Reply(words),
                         get_logger=lambda: log, log=log)
    me._local_ok = lambda: up
    me._local_sees = lambda: sees

    def call(req, timeout):
        me.sent.append((req, timeout))
        me._local_open += 1
        return me.reply
    me._local_call = call
    me._local_closed = lambda: setattr(me, '_local_open', me._local_open - 1)

    class NoCloud:                                                 # anything asked of Claude fails the test
        def __getattr__(self, name):
            raise AssertionError('a picture request reached for Claude')
    me.client = NoCloud()
    return me


def test_a_rescue_question_goes_to_the_local_model_and_its_answer_comes_back(tmp_path, monkeypatch):
    me = stand_in(tmp_path, monkeypatch)
    req = {'id': 'r1', 'system': 'You help Rosie when she is stuck.', 'prompt': 'She is stuck. Choose.',
           'max_tokens': 4000, 'effort': 'medium',
           'images': [{'path': picture(tmp_path / 'house_map.png', 480, 480), 'label': '1. HOUSE MAP'},
                      {'path': picture(tmp_path / 'cameras.jpg', 1200, 978), 'label': '3. PHOTOS'}]}
    assert Brain._look(me, req) == '{"action": "retrace", "retrace_m": 0.8}'
    (sent, timeout), = me.sent
    assert sent.full_url == 'http://local/v1/chat/completions' and timeout == 90.0
    body = json.loads(sent.data)
    assert body['model'] == 'rosie' and body['stream'] is True and body['max_tokens'] == 700   # not Claude's 4000
    assert body['messages'][0] == {'role': 'system', 'content': 'You help Rosie when she is stuck.'}
    kinds = [p['type'] for p in body['messages'][1]['content']]
    assert kinds == ['text', 'image_url', 'text', 'image_url', 'text']
    assert me.reply.closed and me._local_open == 0                # the guard upstairs allows her two connections
    assert any('2 picture(s) to the local model' in m for m in me.log.lines)


def test_pictures_do_not_leave_the_house(tmp_path, monkeypatch):
    req = {'id': 'r2', 'prompt': 'q', 'images': [{'path': picture(tmp_path / 'a.png', 64, 64)}]}
    down = stand_in(tmp_path, monkeypatch, up=False)
    with pytest.raises(RuntimeError, match='do not leave the house'):
        Brain._look(down, req)
    blind = stand_in(tmp_path, monkeypatch, sees=False)
    with pytest.raises(RuntimeError, match='does not read pictures'):
        Brain._look(blind, req)
    silent = stand_in(tmp_path, monkeypatch, words=())
    with pytest.raises(RuntimeError, match='said nothing'):
        Brain._look(silent, req)
    assert not down.sent and not blind.sent and silent._local_open == 0
    claude_only = stand_in(tmp_path, monkeypatch)
    claude_only.backend = 'claude'
    with pytest.raises(RuntimeError, match='do not leave the house'):
        Brain._look(claude_only, req)
