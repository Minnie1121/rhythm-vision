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


def test_drum_channel_notes_go_to_the_drum_kit():
    """Drum-channel note-ons become DRUM hits, their note-offs are dropped (a hit rings out), other channels as before."""
    score = player.Score(meter='4/4', beat=np.array([0.0, 0.0, 0.5, 0.5, 1.0]),
                         kind=np.array([NOTE_ON, NOTE_ON, NOTE_OFF, NOTE_OFF, NOTE_ON]),
                         a=np.array([36, 60, 36, 60, 42]), b=np.array([100, 80, 0, 0, 90]), end=4.0,
                         channel=np.array([9, 0, 9, 0, 9]))
    clock = ConductorClock()
    clock.set_grid(0, 0.0, 0.5, 0)
    clock.start(0.0, 0.0)
    web = rv_web.WebPlayer(score, clock, now=lambda: -rv_web.LOOKAHEAD, voice=1)
    web.start()
    sent = [e[1:] for e in web.render(2.0)]
    assert sent == [(rv_web.DRUM, 36, 100), (NOTE_ON, 60, 80), (NOTE_OFF, 60, 0), (rv_web.DRUM, 42, 90)]


def test_rows_share_score_files_and_drum_grooves_loop(tmp_path, monkeypatch):
    monkeypatch.setattr(rv_web, 'SCORES', tmp_path)
    beat = np.arange(0.0, 8.0, 0.5)
    np.savez_compressed(tmp_path / '3.npz', beat=beat, kind=np.full(len(beat), NOTE_ON, np.uint8),
                        a=np.full(len(beat), 36, np.uint8), b=np.full(len(beat), 90, np.uint8), end=8.0,
                        channel=np.full(len(beat), 9, np.uint8))
    track = pd.Series({'meter': '4/4', 'composer': 'Drummer 1', 'title': 'Groove', 'genre': 'drums', 'bpm': 120.0,
                       'score': 3}, name=12)
    assert rv_web.score_number(track) == 3 and rv_web.score_path(track) == tmp_path / '3.npz'
    asked = []
    rv_web.WebLoader(asked.append).get(track.rename(13).copy())
    assert asked == []                                  # row 13 shares file 3, already here: nothing to fetch
    read = rv_web.read_score(track)
    looped = player.loop_groove(player.Score(meter='4/4', beat=beat, kind=np.full(len(beat), NOTE_ON),
                                             a=np.full(len(beat), 36), b=np.full(len(beat), 90), end=8.0,
                                             channel=np.full(len(beat), 9)), track)
    assert len(read.beat) == len(looped.beat) > len(beat) and np.array_equal(read.beat, looped.beat)
    assert (read.channel == 9).all()
    assert rv_web.score_number(pd.Series({'meter': '4/4'}, name=5)) == 5     # no score column: the row number


def test_search_reads_pinyin_from_the_table(tmp_path, monkeypatch):
    import search
    monkeypatch.setattr(search, 'pinyin', search.pinyin)
    table = tmp_path / 'pinyin.json'
    table.write_text(json.dumps({'晴天': 'qing tian'}, ensure_ascii=False), encoding='utf-8')
    rv_web.use_pinyin_table(table)
    assert search.pinyin('晴天') == 'qing tian'
    assert search.pinyin('Chopin') == ''


def test_black_drawn_over_the_camera_stays_opaque():
    """Only the untouched camera area is see-through: the search box's black field and selected row are not."""
    app = rv_web.WebApp(lambda i: None, lambda i: None, lambda: 0.0)
    x0, y0, x1, y1 = app.set_camera(1280, 720)
    empty = json.dumps({'pose': None, 'left_hand': None, 'right_hand': None})
    app.key('f', 0.0)
    rgba = app.frame(0.0, empty)[y0:y1, x0:x1]
    black = (rgba[..., :3] == 0).all(axis=2)
    assert black.sum() > 10000                              # the field and the selected row
    assert (rgba[..., 3][black] == 255).all()
