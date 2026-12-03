from dataclasses import replace

import numpy as np

from hud import (HEIGHT, PATTERN_BOX, WIDTH, Hud, _font, LABEL, NUMBER, pattern_dots, pattern_path, pattern_point,
                 video_rect, VIDEO_BOX)
from meter import MeterEstimator
from rhythm import RhythmTracker
from synthetic import generate
from test_app import FakePlayer, conducting, make_session, raised
from visuals import WristTrail


def test_bundled_pixel_fonts_load():
    for name in (LABEL, NUMBER):
        assert 'FreeType' in type(_font(name, 16)).__name__     # not Pillow's fallback font


def test_meter_scores_pick_the_same_meter_as_the_estimate():
    for meter in ('3/4', '4/4'):
        tracker = RhythmTracker()
        for frame in generate(meter, 100, bars=8).frames:
            tracker.update(frame)
        scores = tracker.meter.scores()
        assert max(scores, key=lambda m: scores[m][0]) == tracker.meter_name == meter
    assert MeterEstimator().scores() == {}


def test_accepted_beats_carry_their_timing_error():
    tracker, errors = RhythmTracker(), []
    for frame in generate('4/4', 100, bars=6, timing_jitter=0.02, seed=3).frames:
        errors += [b.error for b in tracker.update(frame)[0]]
    matched = [e for e in errors if e is not None]
    assert len(matched) >= len(errors) - 2         # only the beats that start the grid have none
    assert 0 < np.mean(np.abs(matched)) < 0.08


def test_video_keeps_its_shape_inside_its_box():
    for shape in ((720, 1280), (480, 640)):
        x0, y0, x1, y1 = video_rect(shape)
        assert VIDEO_BOX[0] <= x0 < x1 <= VIDEO_BOX[2] and VIDEO_BOX[1] <= y0 < y1 <= VIDEO_BOX[3]
        assert abs((x1 - x0) / (y1 - y0) - shape[1] / shape[0]) < 0.01


def test_pattern_starts_and_ends_each_bar_on_beat_one():
    for meter in ('2/4', '3/4', '4/4', '6/8'):
        n = {'2/4': 2, '3/4': 3, '4/4': 4, '6/8': 6}[meter]
        assert np.allclose(pattern_point(meter, 0, 0.0), pattern_point(meter, n - 1, 1.0))
        assert len(pattern_dots(meter)) > 20


def test_traced_patterns_fit_their_box_with_the_beats_in_order():
    x0, y0, x1, y1 = PATTERN_BOX
    for meter in ('2/4', '3/4', '4/4', '6/8'):
        path, beats, _ = pattern_path(meter)
        assert (path[:, 0] >= x0 - 1).all() and (path[:, 0] <= x1 + 1).all()
        assert (path[:, 1] >= y0 - 1).all() and (path[:, 1] <= y1 + 1).all()
        assert beats == sorted(beats) and len(set(beats)) == len(beats)
        assert np.allclose(path[0], path[-1])                   # the bar ends where it starts, at the top
        for i, k in enumerate(beats):                           # each beat's dot is where the hand is on that beat
            assert np.allclose(pattern_point(meter, i, 0.0), path[k])


def test_screen_draws_in_every_state(monkeypatch):
    session, players, states, _ = make_session(monkeypatch)
    hud, trail = Hud(), WristTrail()
    image = np.full((480, 640, 3), 80, np.uint8)
    frames = raised(0, 1.0) + conducting('4/4', 100, 8, 1.0)
    seen = set()
    for frame in frames:
        frame = replace(frame, side='right')
        FakePlayer.now = frame.t
        trail.update(frame)
        tempo = session.update(frame)
        if session.can_confirm:
            session.key('enter', frame.t)
        hud.update(session, frame, tempo)
        screen = hud.draw(session, tempo, image if frame.t < 5 else None, trail)
        assert screen.shape == (HEIGHT, WIDTH, 3)
        seen.add(session.state)
    assert {'idle', 'ready', 'conducting', 'playing'} <= seen
    assert hud.errors and max(hud.shares, key=hud.shares.get) == '4/4'


def test_meter_bars_stay_as_they_were_when_the_music_started(monkeypatch):
    session, players, states, feed = make_session(monkeypatch)
    hud = Hud()
    for frame in raised(0, 1.0) + conducting('4/4', 100, 8, 1.0):
        FakePlayer.now = frame.t
        tempo = session.update(frame)
        hud.update(session, frame, tempo)
    session.key('enter', t=frame.t)
    later = conducting('3/4', 100, 6, frame.t + 0.03)          # then a different pattern, as when changing tempo
    shares = None
    for frame in later:
        FakePlayer.now = frame.t
        hud.update(session, frame, session.update(frame))
        shares = shares or dict(hud.shares)                     # as on the music's first frame
    assert session.state == 'playing' and hud.shares == shares
    assert max(shares, key=shares.get) == '4/4' and abs(sum(shares.values()) - 1) < 1e-9
