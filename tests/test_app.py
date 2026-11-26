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
        self.volume = 1.0

    def start(self):
        return self.now

    def stop(self):
        self.stopped = True


def make_session(monkeypatch):
    from player import Score
    score = Score('4/4', np.array([0.0, 0.5]), np.array([2, 0]), np.array([60, 60]), np.array([80, 0]), end=400.0)
    monkeypatch.setattr('player.load_track', lambda track: score)
    catalog = pd.DataFrame([{'composer': 'C', 'title': 'T', 'midi_filename': 'x.midi', 'start': 0.0, 'end': 9.0,
                             'meter': '4/4', 'bpm': 92.0, 'steady': 0.9, 'bars': 4, 'duration': 9.0}])
    players = []
    session = Session(catalog, make_player=lambda s, c: players.append(FakePlayer(s, c)) or players[-1])
    states = []

    def feed(frames):
        for f in frames:
            FakePlayer.now = f.t
            session.update(f)
            states.append(session.state)
    return session, players, states, feed


def conducting(meter, bpm, bars, t0, palm=False):
    """A synthetic take shifted to t0, the shoulder low; with `palm`, the other hand shows an open palm throughout."""
    from test_gestures import hand
    hands = {'left': hand()} if palm else {}
    return [replace(f, t=f.t + t0, shoulder=(0.5, 0.0), hands=hands) for f in generate(meter, bpm, bars=bars).frames]


def gone(t0, seconds, palm=False):
    """The conducting wrist out of the image (optionally with the other hand's open palm raised)."""
    from test_gestures import hand
    return [MotionFrame(t=t0 + t, wrist=None, head=None, shoulder=(0.5, 0.0), hands={'left': hand()} if palm else {})
            for t in np.arange(0, seconds, 1 / 30)]


def test_open_palm_locks_in_pauses_and_carries_on(monkeypatch):
    session, players, states, feed = make_session(monkeypatch)
    feed(raised(0, 1.0))
    take = conducting('4/4', 90, 8, 1.0)
    i = next(k for k, f in enumerate(take) if feed([f]) or session.can_confirm)
    assert session.state == 'conducting'
    meter = session.tracker.meter_name
    # The other hand shows an open palm while conducting: the meter and tempo are locked in, the music starts
    feed([replace(f, hands={'left': __import__('test_gestures').hand()}) for f in take[i + 1:i + 30]])
    assert session.state == 'playing' and session.meter == meter
    feed(take[i + 30:])
    t = take[-1].t
    feed(gone(t, 0.5, palm=True))                               # palm: paused
    assert session.state == 'paused' and session.clock.held
    feed(gone(t + 0.5, 1.0))                                    # palm lowered
    feed(gone(t + 1.5, 0.5, palm=True))                         # palm again: carries on
    assert session.state == 'playing' and not session.clock.held
    session.key('esc')
    assert session.state == 'idle' and players[-1].stopped


def test_tempo_is_held_while_the_wrist_is_gone_and_changes_only_for_a_new_steady_beat(monkeypatch):
    session, players, states, feed = make_session(monkeypatch)
    feed(raised(0, 1.0))
    take = conducting('4/4', 90, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    assert session.state == 'playing'
    period = session.clock.grid[2]
    assert abs(60 / period - 90) < 5
    t = take[-1].t
    feed(gone(t, 3.0))                                          # wrist gone: the music keeps going at 90
    assert session.state == 'playing' and not session.following and session.clock.grid[2] == period
    feed(conducting('4/4', 120, 1, t + 3.0)[:20])               # back, but no steady beat yet: still 90
    assert abs(session.clock.grid[2] / period - 1) < 0.01     # (the right hand settling to rest moves it 0.2%)
    feed(conducting('4/4', 120, 6, t + 6.0))                    # a steady new beat: the music follows it
    assert session.following and abs(60 / session.clock.grid[2] - 120) < 5
    assert 'paused' not in states                               # the music never stopped by itself


def test_crossed_forearms_go_back_to_idle_like_esc(monkeypatch):
    from test_gestures import arms
    session, players, states, feed = make_session(monkeypatch)
    feed(raised(0, 1.0))
    take = conducting('4/4', 90, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    assert session.state == 'playing'
    t = take[-1].t
    feed([arms(t + s) for s in np.arange(0, 1.5, 1 / 30)])
    assert session.state == 'idle' and players[-1].stopped


def test_fist_sets_the_volume_while_playing(monkeypatch):
    from test_gestures import fist
    session, players, states, feed = make_session(monkeypatch)
    feed(raised(0, 1.0))
    take = conducting('4/4', 90, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    t = take[-1].t

    def held(t0, seconds, x):
        return [MotionFrame(t=t0 + s, wrist=None, head=None, shoulder=(0.5, 0.0), hands={'left': fist(x=x)})
                for s in np.arange(0, seconds, 1 / 30)]
    feed(held(t, 0.5, 0.5))
    assert session.fader_side == 'left' and session.fader.engaged
    feed(held(t + 0.5, 1.5, 0.4))                              # slid to the person's right (image left): louder
    assert players[-1].volume > 1.2 and session.state == 'playing'
    feed(gone(t + 2.0, 0.8))                                    # out of the frame: let go, the volume stays
    assert not session.fader.engaged and session.fader_side == 'left'   # still settling: cannot conduct yet
    level = players[-1].volume
    feed(gone(t + 2.8, 1.0))
    assert players[-1].volume == level and session.fader_side is None


def test_tempo_is_held_while_the_volume_is_held(monkeypatch):
    from test_gestures import fist
    session, players, states, feed = make_session(monkeypatch)
    feed(raised(0, 1.0))
    take = conducting('4/4', 90, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    period = session.clock.grid[2]
    t = take[-1].t
    # Keeps conducting, faster, while the free hand holds the volume: the music keeps 90 BPM
    faster = conducting('4/4', 120, 4, t)
    feed([replace(f, hands={'left': fist()}) for f in faster])
    assert session.fader.engaged and abs(session.clock.grid[2] / period - 1) < 0.01   # (moved only before the grab)
    # Volume let go: the music follows the conductor again
    feed(conducting('4/4', 120, 2, faster[-1].t + 0.03))
    assert not session.fader.engaged and abs(60 / session.clock.grid[2] - 120) < 6


def test_volume_hand_never_takes_over_conducting_or_the_tempo(monkeypatch):
    """Conduct with the right hand, stop, then the left hand rises, grabs the volume with a fist and drops out."""
    from rhythm import RhythmTracker
    from test_gestures import fist, hand
    from tracker import MotionFrameBuilder
    session, players, states, feed = make_session(monkeypatch)
    builder = MotionFrameBuilder()
    session.state, session.tracker = 'ready', RhythmTracker()

    def pose(right, left):
        p = [[0.5, 0.5, 0.0, 1.0] for _ in range(33)]
        p[0], p[11], p[12] = [0.5, 0.25, 0, 1], [0.62, 0.45, 0, 1], [0.38, 0.45, 0, 1]
        p[15] = [*left, 0, 1] if left else [0.7, 1.2, 0, 0.2]
        p[16] = [*right, 0, 1]
        return p

    def step(t, right, left=None):
        lm = {'pose': pose(right, left), 'left_hand': fist(x=left[0], y=left[1]) if left and left[1] < 1 else None,
              'right_hand': hand(x=right[0], y=right[1], open_=False)}   # the hand model sees the conducting hand
        feed([builder.update(t, lm)])
        builder.keep_off = session.hand_kept_off
        return builder.side

    take = generate('4/4', 90, bars=6)
    for f in take.frames:
        step(f.t, (1 - f.wrist[0], 1 - f.wrist[1]))
    session.key('4', t=take.frames[-1].t)
    period, t0 = session.clock.grid[2], take.frames[-1].t
    sides, held = set(), False
    for s in np.arange(0.03, 6, 1 / 30):
        y = 1.1 - 0.55 * min(s / 0.4, 1) if s < 2.0 else 0.43 if s < 4.0 else 0.43 + (s - 4.0) * 1.3
        sides.add(step(t0 + s, (0.4, 0.5), (0.68, y) if y < 1.3 else None))
        held |= session.fader.engaged
    assert sides == {'right'} and held
    assert abs(session.clock.grid[2] / period - 1) < 0.01     # (the right hand settling to rest moves it 0.2%)


def test_free_hand_cannot_take_over_while_the_music_follows(monkeypatch):
    """While the music follows the conductor, the picker is kept off the free hand, so moving the other arm cannot
    change the tempo; once the tempo is frozen (the conducting wrist gone), either hand may conduct again."""
    session, players, states, feed = make_session(monkeypatch)
    assert session.hand_kept_off is None
    feed(raised(0, 1.0))
    take = [replace(f, side='right') for f in conducting('4/4', 90, 6, 1.0)]
    feed(take)
    assert session.hand_kept_off is None                        # conducting, nothing playing yet
    session.key('4', t=take[-1].t)
    assert session.state == 'playing' and session.hand_kept_off == 'left'
    feed(gone(take[-1].t + 0.03, 1.5))                          # the conducting wrist leaves: tempo frozen
    assert not session.following and session.hand_kept_off is None


def test_saved_sound_lines_up_with_the_video(tmp_path):
    import wave
    from app import combine_video_and_sound, find_ffmpeg, save_sound
    rate = 1000
    blocks = [(10.5 + i * 0.1, np.full((100, 2), 0.5, np.float32)) for i in range(5)]   # heard from 0.5 s to 1.0 s
    save_sound(tmp_path / 'audio.wav', blocks, t0=10.0, duration=2.0, sample_rate=rate)
    with wave.open(str(tmp_path / 'audio.wav')) as f:
        assert (f.getnchannels(), f.getframerate()) == (2, rate)
        pcm = np.frombuffer(f.readframes(f.getnframes()), '<i2').reshape(-1, 2)
    assert len(pcm) == 2 * rate + 1
    loud = np.flatnonzero(pcm[:, 0])
    assert loud[0] == 500 and loud[-1] == 999
    if find_ffmpeg() is None:       # without ffmpeg the two files are kept as they are
        (tmp_path / 'screen.mp4').write_bytes(b'')
        combine_video_and_sound(tmp_path)
        assert (tmp_path / 'screen.mp4').exists() and (tmp_path / 'audio.wav').exists()
