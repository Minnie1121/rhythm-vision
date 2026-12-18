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


def make_session(monkeypatch, titles=('T',)):
    from player import Score
    score = Score('4/4', np.array([0.0, 0.5]), np.array([2, 0]), np.array([60, 60]), np.array([80, 0]), end=400.0)
    monkeypatch.setattr('player.load_track', lambda track: score)
    catalog = pd.DataFrame([{'composer': 'C', 'title': title, 'midi_filename': 'x.midi', 'start': 0.0, 'end': 9.0,
                             'meter': '4/4', 'bpm': 92.0 + i, 'steady': 0.9, 'bars': 4, 'duration': 9.0}
                            for i, title in enumerate(titles)])
    players = []
    from app import PieceLoader
    session = Session(catalog, make_player=lambda s, c: players.append(FakePlayer(s, c)) or players[-1],
                      loader=PieceLoader(inline=True))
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


def above_head(t0, seconds, palm=False):
    """The conducting hand raised above the head and held still (optionally as an open palm)."""
    from test_gestures import hand
    return [MotionFrame(t=t0 + t, wrist=(0.5, 0.85), head=(0.5, 0.7), shoulder=(0.5, 0.5), side='right',
                        hands={'right': hand()} if palm else {}) for t in np.arange(0, seconds, 1 / 30)]


def test_hand_above_head_asks_for_a_new_tempo_and_the_music_keeps_playing(monkeypatch):
    session, players, states, feed = make_session(monkeypatch)
    feed(raised(0, 1.0))
    take = conducting('4/4', 90, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    period, t = session.clock.grid[2], take[-1].t
    feed(above_head(t, 0.6))                                     # not held long enough yet (1 s)
    assert session.following
    feed(above_head(t + 0.6, 0.5))
    assert session.changing_tempo and not session.following and session.state == 'playing'
    assert session.clock.grid[2] == period and not players[-1].stopped
    faster = conducting('4/4', 120, 6, t + 1.1)
    feed(faster[:20])                                            # no steady new beat yet: the music keeps 90
    assert abs(session.clock.grid[2] / period - 1) < 0.01
    feed(faster[20:])
    assert session.following and not session.changing_tempo and abs(60 / session.clock.grid[2] - 120) < 5
    assert session.meter == '4/4' and 'paused' not in states and len(players) == 1


def test_open_palm_above_the_head_is_a_new_tempo_not_a_pause(monkeypatch):
    session, players, states, feed = make_session(monkeypatch)
    feed(raised(0, 1.0))
    take = conducting('4/4', 90, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    feed(above_head(take[-1].t, 1.2, palm=True))
    assert session.state == 'playing' and session.changing_tempo


def v_frames(t0, seconds, x=0.5, to=None, side='left'):
    """The free hand showing a V, still at x or moving to `to` over the time."""
    from test_gestures import v_hand
    return [MotionFrame(t=t0 + t, wrist=None, head=None, shoulder=(0.5, 0.0),
                        hands={side: v_hand(x=x + ((to - x) * t / seconds if to is not None else 0))})
            for t in np.arange(0, seconds, 1 / 30)]


def swipe(t0, to_right=True):
    """A quick V swipe (0.2 s) to the person's right (image left) or left, then the hand lowered out of view."""
    frames = v_frames(t0, 0.2, 0.5, 0.3 if to_right else 0.7)
    return frames + gone(t0 + 0.2, 0.8)


def playing_session(monkeypatch, titles=('A', 'B', 'C')):
    session, players, states, feed = make_session(monkeypatch, titles)
    feed(raised(0, 1.0))
    take = conducting('4/4', 92, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    return session, players, states, feed, take[-1].t


def test_v_swipes_pick_another_piece_held_still_plays_it(monkeypatch):
    session, players, states, feed, t = playing_session(monkeypatch)
    first, volume, period = session.track.title, players[-1].volume, session.clock.grid[2]
    order = list(session.choices.title)
    feed(swipe(t))
    assert session.browsing == 1 and len(players) == 1            # shown, not played yet
    feed(swipe(t + 1.0))
    feed(swipe(t + 2.0))                                          # the end of the line: stays on the last
    assert session.browsing == 2
    feed(swipe(t + 3.0, to_right=False))
    assert session.browsing == 1 and session.track.title == first
    assert players[-1].volume == volume and session.clock.grid[2] == period
    feed(v_frames(t + 4.0, 1.2))                                  # V held still: play it
    assert session.browsing is None and len(players) == 2 and session.track.title == order[1] != first
    assert players[-1].volume == volume and session.state == 'playing'
    assert not players[0].stopped and session.old_player is players[0]   # the old piece plays on until the new begins
    feed(gone(t + 5.2, 4.0))
    assert players[0].stopped and session.old_player is None


def test_open_palm_keeps_the_current_piece_while_picking(monkeypatch):
    session, players, states, feed, t = playing_session(monkeypatch)
    feed(swipe(t))
    assert session.browsing == 1
    feed(gone(t + 1.0, 0.5, palm=True))
    assert session.browsing is None and session.state == 'playing' and len(players) == 1


def test_slow_return_after_a_swipe_is_not_a_swipe_back(monkeypatch):
    session, players, states, feed, t = playing_session(monkeypatch)
    feed(v_frames(t, 0.2, 0.5, 0.3) + v_frames(t + 0.2, 1.5, 0.3, 0.5))     # out fast, back slowly, V still shown
    assert session.browsing == 1


def test_piece_picked_while_paused_waits_for_the_pause_to_end(monkeypatch):
    session, players, states, feed, t = playing_session(monkeypatch)
    feed(gone(t, 0.5, palm=True))
    assert session.state == 'paused'
    feed(swipe(t + 1.0))
    feed(v_frames(t + 2.0, 1.2))
    assert len(players) == 2 and players[0].stopped and session.clock.held and session.state == 'paused'



def test_conducting_hand_never_opens_the_picker_even_with_the_tempo_frozen(monkeypatch):
    """Dec 8, Ruby's Nov 26 sessions: the conducting hand looked like a V on one frame while it moved sideways."""
    from test_gestures import v_hand
    session, players, states, feed = make_session(monkeypatch, ('A', 'B', 'C'))
    feed(raised(0, 1.0))
    take = [replace(f, side='right') for f in conducting('4/4', 92, 6, 1.0)]
    feed(take)
    session.key('4', t=take[-1].t)
    t = take[-1].t
    feed([replace(f, side='right') for f in gone(t, 1.5)])         # wrist gone: the tempo is frozen
    assert not session.following
    feed([MotionFrame(t=t + 1.5 + s, wrist=None, head=None, shoulder=(0.5, 0.0), side='right',
                      hands={'right': v_hand(x=0.5 - s)}) for s in np.arange(0, 0.3, 1 / 30)])
    assert session.browsing is None


def test_unused_picker_closes_by_itself_and_the_tempo_gesture_works_while_it_is_open(monkeypatch):
    session, players, states, feed, t = playing_session(monkeypatch)
    feed(swipe(t))
    assert session.browsing == 1
    feed(above_head(t + 1.0, 1.2))                                  # the picker does not block a new tempo
    assert session.changing_tempo and session.browsing == 1
    feed(gone(t + 2.2, 19.0))
    assert session.browsing is None and len(players) == 1 and session.state == 'playing'


def genre_session(monkeypatch):
    """A session whose catalog has classical and pop pieces in 4/4 and drums only in 3/4."""
    session, players, states, feed = make_session(monkeypatch)
    rows = [('classical', 'A', '4/4'), ('classical', 'B', '4/4'), ('pop', 'P', '4/4'), ('drums', 'D', '3/4')]
    session.catalog = pd.DataFrame([{'composer': 'C', 'title': title, 'midi_filename': f'{title}.mid', 'start': 0.0,
                                     'end': 9.0, 'meter': meter, 'bpm': 92.0, 'steady': 0.9, 'bars': 4,
                                     'duration': 9.0, 'genre': genre} for genre, title, meter in rows])
    return session, players, states, feed


def test_genre_keys_choose_the_genre_of_the_next_piece(monkeypatch):
    session, players, states, feed = genre_session(monkeypatch)
    assert session.genre == 'classical'
    session.key('p', t=0.0)
    assert session.genre == 'pop'
    feed(raised(0, 1.0))
    take = conducting('4/4', 92, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    assert session.state == 'playing' and session.track.title == 'P'
    session.key('esc')
    assert session.genre == 'pop'                               # kept for the next piece


def test_a_genre_without_a_piece_in_the_meter_keeps_conducting_and_says_so(monkeypatch):
    session, players, states, feed = genre_session(monkeypatch)
    session.key('d', t=0.0)
    feed(raised(0, 1.0))
    take = conducting('4/4', 92, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    assert session.state == 'conducting' and not players
    assert 'No drums piece in 4/4' in session.notice_text
    assert any('No drums piece' in line for line in session.message(None))


def test_changing_genre_while_playing_switches_the_piece_from_a_downbeat(monkeypatch):
    session, players, states, feed = genre_session(monkeypatch)
    feed(raised(0, 1.0))
    take = conducting('4/4', 92, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    t = take[-1].t
    assert session.track.title == 'A'
    session.key('d', t=t)                                       # no drums in 4/4: nothing changes
    assert session.genre == 'classical' and session.pending is None and session.track.title == 'A'
    session.key('p', t=t)
    assert session.genre == 'pop' and session.pending == 0
    feed(gone(t, 0.1))                                          # loaded: it takes over, the old piece plays on a while
    assert session.track.title == 'P' and len(players) == 2 and session.old_player is players[0]
    assert session.clock.offset == int(session.clock.offset)    # beat 0 on a grid beat
    feed(gone(t + 0.1, 4.0))
    assert players[0].stopped and session.state == 'playing'


def test_genre_can_change_before_the_music_and_after_it(monkeypatch):
    session, players, states, feed = genre_session(monkeypatch)
    session.key('p', t=0.0)                                     # idle
    assert session.state == 'idle' and session.genre == 'pop'
    feed(raised(0, 1.0))
    session.key('c', t=1.0)                                     # ready
    assert session.state == 'ready' and session.genre == 'classical'
    take = conducting('4/4', 92, 6, 1.0)
    feed(take[:60])
    session.key('p', t=take[59].t)                              # conducting
    assert session.state == 'conducting' and session.genre == 'pop'
    feed(take[60:])
    session.key('4', t=take[-1].t)
    assert session.track.title == 'P'
    session.key('esc')                                          # after: back in idle
    session.key('c', t=take[-1].t)
    assert session.state == 'idle' and session.genre == 'classical'
    feed(raised(take[-1].t, 1.0))                               # and the next piece is classical
    take = conducting('4/4', 92, 6, take[-1].t + 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    assert session.track.title == 'A'
    players[-1].renderer.finished = True                        # the piece ends by itself: idle, genre still set
    feed(gone(take[-1].t, 0.1))
    assert session.state == 'idle'
    session.key('d', t=take[-1].t + 0.1)
    assert session.genre == 'drums' and 'Genre: drums' in session.message(None)[-1]


def search_session(monkeypatch):
    """genre_session plus a classical waltz in 3/4."""
    session, players, states, feed = genre_session(monkeypatch)
    waltz = {'composer': 'Chopin', 'title': 'Waltz', 'midi_filename': 'W.mid', 'start': 0.0, 'end': 9.0,
             'meter': '3/4', 'bpm': 92.0, 'steady': 0.9, 'bars': 4, 'duration': 9.0, 'genre': 'classical'}
    session.catalog = pd.concat([session.catalog, pd.DataFrame([waltz])], ignore_index=True)
    return session, players, states, feed


def type_text(session, text, t=0.0):
    for ch in text:
        session.key(ch, t)


def test_search_box_takes_every_key_while_open(monkeypatch):
    session, players, states, feed = search_session(monkeypatch)
    session.key('f')
    assert session.search is not None and len(session.search.results) == 5
    type_text(session, 'cpd4')                      # letters and digits are typed, not genre or meter keys
    assert session.search.query == 'cpd4' and session.genre == 'classical'
    for _ in range(4):
        session.key('backspace')
    type_text(session, 'walz')                      # a close spelling
    assert [p.title for p in session.search.results] == ['Waltz']
    session.key('esc')                              # Esc closes the box, nothing else
    assert session.search is None and session.state == 'idle'


def test_a_chosen_piece_plays_in_its_own_meter_when_confirmed(monkeypatch):
    session, players, states, feed = search_session(monkeypatch)
    session.key('f')
    type_text(session, 'waltz')
    session.key('enter')
    assert session.search is None and session.chosen.title == 'Waltz'
    assert any('Chosen: Chopin: Waltz' in line for line in session.message(None))
    feed(raised(0, 1.0))
    take = conducting('4/4', 92, 6, 1.0)            # conducted in 4, but the waltz is in 3/4
    feed(take)
    session.key('4', t=take[-1].t)                  # a meter the piece does not have: it says so
    assert session.state == 'conducting' and 'in 3/4' in session.notice_text
    session.key('enter', t=take[-1].t)
    assert session.state == 'playing' and session.meter == '3/4' and session.track.title == 'Waltz'
    assert session.chosen is None


def test_esc_clears_the_chosen_piece_first(monkeypatch):
    session, players, states, feed = search_session(monkeypatch)
    feed(raised(0, 1.0))
    session.key('f')
    type_text(session, 'waltz')
    session.key('enter')
    assert session.state == 'ready' and session.chosen is not None
    session.key('esc')
    assert session.chosen is None and session.state == 'ready'
    session.key('esc')
    assert session.state == 'idle'


def test_choosing_while_playing_same_meter_switches_another_meter_restarts(monkeypatch):
    session, players, states, feed = search_session(monkeypatch)
    feed(raised(0, 1.0))
    take = conducting('4/4', 92, 6, 1.0)
    feed(take)
    session.key('4', t=take[-1].t)
    t = take[-1].t
    assert session.track.title == 'A'
    session.key('f', t)
    assert session.search.results[0].meters == ['4/4']     # pieces in the playing meter come first
    type_text(session, 'P', t)
    session.key('enter', t)                                 # the pop song, also in 4/4: from the next downbeat
    feed(gone(t, 0.1))
    assert session.track.title == 'P' and session.state == 'playing' and session.genre == 'pop'
    session.key('f', t)
    type_text(session, 'waltz', t)
    session.key('enter', t)                                 # 3/4: the music stops, conduct the waltz
    assert session.state == 'ready' and session.chosen.title == 'Waltz' and players[-1].stopped


def test_key_names_from_opencv_codes():
    from app import key_name
    assert key_name(-1) == '' and key_name(ord('f')) == 'f'
    assert key_name(13) == key_name(0xFF0D) == 'enter' and key_name(27) == 'esc'
    assert key_name(127) == key_name(8) == key_name(0xFF08) == 'backspace'
    assert key_name(63232) == key_name(2490368) == key_name(65362) == 'up'
    assert key_name(63233) == key_name(2621440) == key_name(65364) == 'down'
