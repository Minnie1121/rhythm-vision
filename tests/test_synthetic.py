import numpy as np
import pytest

from config import BEATS_PER_BAR, METERS
from synthetic import generate

# Direction into each beat after beat 1, from reference/conducting_patterns.png (as listed in PLAN.md)
TEMPLATES = {'2/4': 'U', '3/4': 'RU', '4/4': 'LRU', '6/8': 'LLRRU'}


def wrist_at(take, t):
    frame = min(take.frames, key=lambda f: abs(f.t - t))
    return np.array(frame.wrist)


def direction(delta):
    dx, dy = delta
    return ('R' if dx > 0 else 'L') if abs(dx) > abs(dy) else ('U' if dy > 0 else 'D')


@pytest.mark.parametrize('meter', METERS)
@pytest.mark.parametrize('bpm', [60, 90, 120])
def test_beats_follow_meter_and_tempo(meter, bpm):
    take = generate(meter, bpm, bars=4)
    per_bar = BEATS_PER_BAR[meter]
    assert len(take.beats) == 4 * per_bar + 1
    assert np.allclose(np.diff(take.beats), 60 / bpm)
    assert np.allclose(take.downbeats, take.beats[::per_bar])
    assert take.frames[0].t == 0 and take.frames[-1].t <= take.beats[-1] + 1e-6
    assert take.frames[-1].t > take.beats[-1] - 1 / 30


@pytest.mark.parametrize('meter', METERS)
def test_each_beat_is_a_bounce(meter):
    """The wrist moves down into every beat and up out of it."""
    take = generate(meter, 90, bars=4, fps=240)
    t = np.array([f.t for f in take.frames])
    y = np.array([f.wrist[1] for f in take.frames])
    vy = np.gradient(y, t)
    for b in take.beats[1:-1]:
        i = np.searchsorted(t, b)
        assert vy[i - 3] < 0 < vy[i + 3]


@pytest.mark.parametrize('meter', METERS)
def test_pattern_matches_reference(meter):
    take = generate(meter, 90, bars=2)
    per_bar = BEATS_PER_BAR[meter]
    points = [wrist_at(take, b) for b in take.beats[:per_bar]]
    letters = ''.join(direction(b - a) for a, b in zip(points, points[1:]))
    assert letters == TEMPLATES[meter]


@pytest.mark.parametrize('meter', METERS)
def test_downbeat_ends_longest_downward_stroke(meter):
    take = generate(meter, 90, bars=3, fps=240)
    t = np.array([f.t for f in take.frames])
    y = np.array([f.wrist[1] for f in take.frames])
    drops = []
    for a, b in zip(take.beats, take.beats[1:]):
        segment = y[(t >= a) & (t <= b)]
        drops.append(segment.max() - segment[-1])
    per_bar = BEATS_PER_BAR[meter]
    for bar_start in range(0, len(drops) - per_bar + 1, per_bar):
        bar = drops[bar_start:bar_start + per_bar]   # strokes into beats 2..n and the next downbeat
        assert np.argmax(bar) == per_bar - 1


def test_tempo_ramp():
    take = generate('4/4', 60, bars=4, bpm_end=120)
    intervals = np.diff(take.beats)
    assert np.all(np.diff(intervals) < 0)
    # 17 beats with BPM rising in equal steps from 60 to 120; the last interval uses the second-to-last BPM
    assert intervals[0] == pytest.approx(1.0) and intervals[-1] == pytest.approx(60 / 116.25)


def test_noise_options_and_seed():
    clean = generate('3/4', 90, bars=8)
    noisy = generate('3/4', 90, bars=8, jitter=0.01, sloppiness=0.1, dropout=0.2, seed=1)
    assert np.array_equal(clean.beats, noisy.beats)
    lost = np.mean([f.wrist is None for f in noisy.frames])
    assert 0.1 < lost < 0.3
    again = generate('3/4', 90, bars=8, jitter=0.01, sloppiness=0.1, dropout=0.2, seed=1)
    assert [f.wrist for f in again.frames] == [f.wrist for f in noisy.frames]
    late = generate('3/4', 90, bars=8, timing_jitter=0.02, seed=2)
    assert 0.005 < np.std(late.beats - clean.beats) < 0.04
