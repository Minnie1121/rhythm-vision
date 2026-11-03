from dataclasses import replace

import numpy as np
import pandas as pd

from app import Session, StartGesture
from events import MotionFrame
from synthetic import generate

SHOULDER = (0.5, 0.5)


def raised(t0, seconds, wobble=0.0):
    """The conducting hand above the shoulder, nearly still (or wobbling by `wobble`)."""
    return [MotionFrame(t=t0 + t, wrist=(0.5 + wobble * np.sin(20 * t), 0.8), head=None, shoulder=SHOULDER)
            for t in np.arange(0, seconds, 1 / 30)]


def test_start_needs_the_hand_raised_and_still():
    gesture = StartGesture()
    assert not any(gesture.update(f) for f in raised(0, 0.4))       # not long enough yet
    gesture = StartGesture()
    assert any(gesture.update(f) for f in raised(0, 1.0))
    gesture = StartGesture()
    assert not any(gesture.update(f) for f in raised(0, 1.0, wobble=0.1))
    low = [replace(f, wrist=(0.5, 0.3)) for f in raised(0, 1.0)]  # below the shoulder
    assert not any(StartGesture().update(f) for f in low)


class FakePlayer:
    def __init__(self, score, clock):
        self.score, self.clock = score, clock
        self.renderer = type('R', (), {'finished': False})()
        self.latency, self.stopped = 0.02, False

    def start(self):
        return self.now

    def stop(self):
        self.stopped = True


def test_states_from_start_gesture_to_playing_paused_and_idle(monkeypatch):
    import app
    from player import Score
    score = Score('4/4', np.array([0.0, 0.5]), np.array([2, 0]), np.array([60, 60]), np.array([80, 0]), end=8.0)
    monkeypatch.setattr('player.load_track', lambda track: score)
    catalog = pd.DataFrame([{'composer': 'C', 'title': 'T', 'midi_filename': 'x.midi', 'start': 0.0, 'end': 9.0,
                             'meter': '4/4', 'bpm': 92.0, 'steady': 0.9, 'bars': 4, 'duration': 9.0}])
    players = []
    session = Session(catalog, make_player=lambda s, c: players.append(FakePlayer(s, c)) or players[-1])
    states = []

    def feed(frames):
        for f in frames:
            if players:
                players[-1].now = f.t
            FakePlayer.now = f.t
            session.update(f)
            states.append(session.state)

    feed(raised(0, 1.0))
    assert session.state == 'ready'
    take = generate('4/4', 90, bars=6)
    t0 = 1.0
    feed([replace(f, t=f.t + t0, shoulder=(0.5, 0.0)) for f in take.frames[:len(take.frames) // 2]])
    assert session.state == 'conducting'
    session.key('4', t=session.tracker.pll.grid_t)
    assert session.state == 'playing' and session.meter == '4/4' and session.track.title == 'T'
    # The music starts on a downbeat of the conductor's grid, at least a beat ahead
    start_grid = session.clock.offset
    assert (start_grid - session._downbeat('4/4')) % 4 == 0
    feed([replace(f, t=f.t + t0, shoulder=(0.5, 0.0)) for f in take.frames[len(take.frames) // 2:]])
    assert session.state == 'playing'
    # The conductor stops with the hand lowered: paused after a few beats, back to Idle after PAUSE_TO_IDLE
    last = t0 + take.frames[-1].t
    still = [MotionFrame(t=last + t, wrist=(0.5, 0.45), head=None, shoulder=(0.5, 0.6)) for t in np.arange(0.03, 12, 1 / 30)]
    feed(still)
    assert 'paused' in states
    assert session.state == 'idle' and players[-1].stopped
