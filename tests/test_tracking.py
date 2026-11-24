import numpy as np
import pytest

from config import BEATS_PER_BAR, METERS
from evaluate import track_take
from meter import MeterEstimator
from rhythm import stroke_sway
from synthetic import generate
from tempo import BeatPLL, LockDetector, fold_period


def feed(pll, times):
    return [pll.update(t) for t in times]


def test_pll_follows_a_steady_beat():
    pll = BeatPLL()
    feed(pll, np.arange(12) * 0.5)
    assert pll.bpm == pytest.approx(120, rel=0.01)
    assert pll.next_beat(5.6) == pytest.approx(6.0, abs=0.01)
    assert pll.phase(5.75) == pytest.approx(0.5, abs=0.05)


def test_pll_skips_a_missed_beat_and_ignores_an_extra_one():
    pll = BeatPLL()
    indices = feed(pll, [0.0, 0.5, 1.0, 1.5, 2.5, 2.75, 3.0, 3.5])
    assert indices[4] == indices[3] + 2      # 2.0 was missed
    assert indices[5] is None                # 2.75 sits between grid beats
    assert indices[6] == indices[4] + 1


def test_pll_follows_a_sudden_tempo_change():
    pll = BeatPLL()
    feed(pll, np.arange(8) * 0.5)
    feed(pll, 3.5 + np.arange(1, 12) * 0.8)
    assert pll.bpm == pytest.approx(75, rel=0.03)


def test_pll_keeps_a_late_downbeat():
    """Conductors land beat 1 about 0.4 of a beat late; the grid must keep it (the meter needs the downbeats)."""
    pll = BeatPLL()
    beats = np.arange(12) * 0.5
    beats[[4, 8]] += 0.22                       # each downbeat 0.44 of a beat late
    indices = feed(pll, beats)
    assert indices[4] is not None and indices[8] is not None
    assert indices[4] == indices[3] + 1 and indices[8] == indices[7] + 1


@pytest.mark.parametrize('before, after', [(120, 70), (90, 120), (120, 90), (60, 90)])
def test_pll_follows_a_big_sudden_tempo_jump(before, after):
    """The known cost of keeping late beats: a big jump no longer restarts the grid. It must still settle on the new
    tempo within 8 beats (it took 3-6 with the old 0.4 rule, 5-7 now; Nov 17 measurement)."""
    rng = np.random.default_rng(0)
    times = list(np.arange(16) * 60 / before)
    times += list(times[-1] + np.arange(1, 17) * 60 / after)
    times = np.array(times) + rng.normal(0, 0.02, len(times))
    pll = BeatPLL()
    bpms = []
    for t in times:
        pll.update(t)
        bpms.append(pll.bpm)
    assert all(abs(b / after - 1) <= 0.03 for b in bpms[16 + 8:])


def test_pll_recovers_from_starting_at_double_tempo():
    """Small movements before conducting can start the grid at twice the tempo; every real beat then lands two grid
    steps apart, which the grid alone never notices."""
    pll = BeatPLL()
    feed(pll, [0.0, 0.33, 0.66])                 # quick wiggles at about 180 BPM
    feed(pll, 0.66 + np.arange(1, 12) * 0.667)   # then conducting at 90 BPM
    assert pll.bpm == pytest.approx(90, rel=0.03)


def test_fold_period_keeps_tempo_in_range():
    assert 60 / fold_period(2.0) == pytest.approx(60)
    assert 60 / fold_period(0.2) == pytest.approx(150)


def test_lock_needs_four_steady_beats():
    lock = LockDetector()
    assert not any(lock.update(bpm) for bpm in (120, 121, 119))
    assert lock.update(120)
    assert not lock.update(130)


@pytest.mark.parametrize('meter', METERS)
def test_meter_from_drops(meter):
    per_bar = BEATS_PER_BAR[meter]
    estimator = MeterEstimator()
    for i in range(4 * per_bar + 13):
        estimator.add(i, 0.3 if (i - 1) % per_bar == 0 else 0.05 + 0.02 * (i % 3))
    found, downbeat = estimator.estimate()
    assert found == meter and (downbeat - 1) % per_bar == 0


def test_meter_waits_for_two_bars_of_the_longest_meter():
    estimator = MeterEstimator()
    for i in range(8):
        estimator.add(i, 0.3 if i % 2 == 0 else 0.05)
    assert estimator.estimate() == (None, None)


def test_stroke_sway_barely_moves_when_the_beat_time_is_off():
    # A stroke to the left then a stroke to the right, 0.67 s each (90 BPM), read with beat times 150 ms late
    t = np.arange(0, 1.34, 1 / 30)
    x = np.where(t < 0.67, -0.3 * t / 0.67, -0.3 + 0.6 * (t - 0.67) / 0.67)
    on_time, late = stroke_sway(t, x, 0.67, 1.34), stroke_sway(t, x, 0.82, 1.34)
    assert stroke_sway(t, x, 0.0, 0.67) < 0 < on_time
    assert late > 0 and abs(late - on_time) < 0.3 * on_time


def test_stroke_direction_tells_4_4_from_2_4_when_the_drops_do_not():
    # Beat 3 drops almost as far as beat 1, so the drops alone narrowly favour 2/4; the sideways strokes repeat
    # every 4 beats (4/4: down, left, right, back)
    pattern, drops = [0.0, -0.3, 0.6, -0.2], [0.30, 0.25, 0.28, 0.25]
    with_sway, drops_only = MeterEstimator(meters=('2/4', '4/4')), MeterEstimator(meters=('2/4', '4/4'))
    for i in range(16):
        drop = drops[i % 4]
        with_sway.add(i, drop, pattern[i % 4] + 0.01 * (i % 3))
        drops_only.add(i, drop)
    assert drops_only.estimate()[0] == '2/4'
    assert with_sway.estimate()[0] == '4/4'


def test_stroke_direction_is_ignored_while_too_few_strokes_have_one():
    estimator = MeterEstimator(meters=('2/4', '4/4'))
    for i in range(16):
        estimator.add(i, 0.3 if i % 2 == 0 else 0.05, -0.3 if i % 4 == 1 and i < 6 else None)
    assert estimator.direction_scores() == {}


@pytest.mark.parametrize('meter', METERS)
@pytest.mark.parametrize('bpm', [60, 90, 120])
def test_synthetic_tracking_gate(meter, bpm):
    """Phase 3 gate on clean synthetic takes: meter right, lock within 4 beats, predictions within 40 ms.

    6/8 is called 3/4 for one bar when the meter is first reported (two 6/8 bars against four 3/4 bars), so one of its
    downbeats is wrong."""
    take = generate(meter, bpm, bars=8)
    r = track_take(take.beats, take.downbeats, take.frames)
    assert r['meter'] == meter
    assert r['downbeat_accuracy'] >= (0.85 if meter == '6/8' else 0.9)
    assert r['time_to_lock'] <= 4
    assert r['prediction_error'] <= 0.04
    assert r['late_predictions'] == 0


def test_uneven_beats_are_evened_once_the_meter_is_known():
    """A 4/4 conductor at 90 BPM who lands beat 1 80 ms late and beat 4 60 ms early: after a few bars the times fed to
    the grid are within 25 ms of the even beat, and the grid's period stays on the true tempo."""
    import rhythm
    tracker = rhythm.RhythmTracker()
    period, habit = 60 / 90, {0: 0.08, 1: 0.0, 2: 0.0, 3: -0.06}
    even = [i * period for i in range(48)]
    fed = []
    for i, t in enumerate(even):
        landed = t + habit[i % 4]
        if i == 8:      # the meter becomes known: grid index of beat 1
            tracker.meter_name, tracker.downbeat = '4/4', 1
        fed.append(tracker._even_time(landed) - t)
        tracker.pll.update(t + fed[-1])
    late = np.array(fed[-12:])
    assert np.all(np.abs(late - late.mean()) < 0.025)
    assert abs(tracker.pll.period - period) < 0.01


def test_uneven_correction_can_be_switched_off(monkeypatch):
    import rhythm
    monkeypatch.setattr(rhythm, 'UNEVEN_CORRECTION', False)
    tracker = rhythm.RhythmTracker()
    tracker.meter_name, tracker.downbeat = '4/4', 1
    for t in (0.0, 0.5, 1.0, 1.5):
        tracker.pll.update(t)
    assert tracker._even_time(2.08) == 2.08
