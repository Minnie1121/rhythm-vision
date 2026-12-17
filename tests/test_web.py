"""The web version's Python side (web/rv_web.py): it must play the music exactly where the desktop renderer would."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'web'))

import player  # noqa: E402
import rv_web  # noqa: E402
from hud import video_rect  # noqa: E402
from player import CONTROL, NOTE_OFF, NOTE_ON, ConductorClock, Renderer, score_from_midi  # noqa: E402
from test_player import midi_with  # noqa: E402


class FakeSynth:
    """Stands in for FluidSynth: silent, and keeps the events it is sent, in order."""

    def __init__(self, **_):
        self.sent = []

    def sfload(self, _):
        return 1

    def program_select(self, *_):
        pass

    def get_samples(self, n):
        return np.zeros(2 * n, np.int16)

    def noteon(self, _, pitch, velocity):
        self.sent.append((NOTE_ON, pitch, velocity))

    def noteoff(self, _, pitch):
        self.sent.append((NOTE_OFF, pitch, 0))

    def cc(self, _, number, value):
        self.sent.append((CONTROL, number, value))

    def all_notes_off(self, _):
        self.sent.append('all off')

    def delete(self):
        pass


@pytest.fixture
def score(monkeypatch):
    monkeypatch.setattr(player, 'import_fluidsynth', lambda: SimpleNamespace(Synth=FakeSynth))
    monkeypatch.setattr(player, 'download_soundfont', lambda: 'none.sf2')
    notes = [(1.0 + 0.25 * i, 1.2 + 0.25 * i, 60 + i % 12) for i in range(40)]
    return score_from_midi(midi_with(notes, pedal=[(1.1, 127), (3.0, 0), (4.0, 127)]),
                           beats=list(np.arange(1.0, 12.0, 0.5)), downbeats=[1.0], meter='4/4')


def test_web_player_sends_the_renderers_events_at_the_renderers_times(score):
    """Same clock moves (a tempo change, a jump, a pause and a carry-on): the same events at the same times as
    player.Renderer, which the desktop app plays through the sound card."""
    clocks = []
    for _ in range(2):
        clock = ConductorClock()
        clock.set_grid(0, 0.0, 0.5, 0)
        clock.start(0.0, 2.0)
        clocks.append(clock)
    renderer = Renderer(score, clocks[0])
    start = 0.3
    web = rv_web.WebPlayer(score, clocks[1], now=lambda: start - rv_web.LOOKAHEAD, voice=1)
    assert web.start() == pytest.approx(start)
    changes = {200: ('grid', (4, 2.0, 0.4, 0)), 400: ('grid', (9, 4.1, 0.4, 0)), 600: ('hold', True),
               700: ('hold', False), 750: ('grid', (0, 6.0, 0.45, 1))}
    sent = []
    for block in range(1000):
        if block in changes:
            kind, value = changes[block]
            for clock in clocks:
                clock.set_grid(*value) if kind == 'grid' else clock.hold(value)
        t0 = web.t
        renderer.render(t0, player.PLAYER_BLOCK)
        sent += web.render(t0 + rv_web.BLOCK + 1e-9)
    # What the renderer sends when the music is held: every pedal up, then all notes off
    silence = [(CONTROL, number, 0) for number in player.PEDALS] + ['all off']
    expected = [x for e in sent for x in (silence if e[1] == rv_web.SILENCE else [e[1:]])]
    assert expected == renderer.synth.sent
    assert sum(e[1] == rv_web.SILENCE for e in sent) == 1     # the pause silenced the piano once
    notes = [e for e in sent if e[1] != rv_web.SILENCE]
    assert len(notes) == len(renderer.log) > 60
    sounded = np.array([s for _, s in renderer.log])            # the sample each event went out at
    assert np.abs(np.array([e[0] for e in notes]) - sounded).max() <= 1 / player.PLAYER_SAMPLE_RATE
    assert web.finished == renderer.finished


def test_scores_are_fetched_and_read_back(tmp_path, monkeypatch, score):
    monkeypatch.setattr(rv_web, 'SCORES', tmp_path)
    track = pd.Series({'meter': '4/4', 'composer': 'Bach', 'title': 'Test'}, name=7)
    asked = []

    def fetch(index):
        asked.append(index)
        np.savez_compressed(tmp_path / f'{index}.npz', beat=score.beat, kind=score.kind, a=score.a, b=score.b,
                            end=score.end)

    loader = rv_web.WebLoader(lambda index: asked.append(index))
    future = loader.get(track)
    assert asked == [7] and not future.done()
    assert loader.get(track) is future and asked == [7]       # asked for once
    fetch(7)
    assert future.done()
    read = future.result()
    assert np.array_equal(read.beat, score.beat) and np.array_equal(read.kind, score.kind)
    assert read.end == score.end and read.title == 'Bach: Test'


def test_screen_is_transparent_only_where_the_camera_goes():
    app = rv_web.WebApp(lambda i: None, lambda i: None, lambda: 0.0)
    rect = app.set_camera(1280, 720)
    rgba = app.frame(0.0, json.dumps({'pose': None, 'left_hand': None, 'right_hand': None}))
    x0, y0, x1, y1 = rect
    assert rect == list(video_rect((720, 1280)))
    assert rgba.shape == (720, 1280, 4)
    assert (rgba[y0 + 10:y1 - 10, x0 + 10:x1 - 10, 3] == 0).all()   # nothing drawn over the idle camera
    assert (rgba[:, x1 + 8:, 3] == 255).all() and (rgba[y1 + 8:, :, 3] == 255).all()
