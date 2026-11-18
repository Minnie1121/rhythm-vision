import numpy as np
import pytest

from config import METERS
from events import MotionFrame
from evaluate import f_measure, tempo_error
from rhythm import BeatDetector, detect_beats, tempo_bpm
from synthetic import generate


@pytest.mark.parametrize('meter', METERS)
@pytest.mark.parametrize('bpm', [60, 90, 120])
def test_synthetic_gate(meter, bpm):
    """Phase 2 gate on synthetic takes: F >= 0.95 and tempo error <= 2%."""
    take = generate(meter, bpm, bars=8)
    found = [e.t for e in detect_beats(take.frames)]
    assert f_measure(take.beats, found) >= 0.95
    assert tempo_error(take.beats, found) <= 0.02


@pytest.mark.parametrize('condition', [{'fps': 20.0}, {'jitter': 0.003}, {'sloppiness': 0.1}, {'dropout': 0.05}])
def test_synthetic_gate_with_noise(condition):
    take = generate('4/4', 90, bars=8, **condition)
    found = [e.t for e in detect_beats(take.frames)]
    assert f_measure(take.beats, found) >= 0.95


def test_beat_times_are_accurate_and_spaced():
    take = generate('3/4', 120, bars=6)
    found = np.array([e.t for e in detect_beats(take.frames)])
    assert np.all(np.diff(found) >= 0.25)
    errors = [np.min(np.abs(found - b)) for b in take.beats[:-1]]
    assert np.median(errors) < 0.02


def test_still_hand_gives_no_beats():
    rng = np.random.default_rng(0)
    frames = [MotionFrame(t=i / 30, wrist=(0.5 + rng.normal(0, 0.002), 0.5 + rng.normal(0, 0.002)), head=None)
              for i in range(300)]
    assert detect_beats(frames) == []


def test_lost_wrist_for_a_long_gap_restarts_the_track():
    take = generate('2/4', 90, bars=8)
    gap = [f if not 4.0 < f.t < 6.0 else MotionFrame(t=f.t, wrist=None, head=None) for f in take.frames]
    found = [e.t for e in detect_beats(gap)]
    assert any(b > 6.0 for b in found) and any(b < 4.0 for b in found)
    assert not any(4.2 < b < 5.8 for b in found)


def test_beat_events_carry_stroke_size():
    take = generate('4/4', 90, bars=4)
    events = detect_beats(take.frames)
    assert all(e.strength > 0 for e in events)
    assert not any(e.is_downbeat for e in events)  # downbeats are Phase 3


def test_tempo_is_median_of_last_four_intervals():
    beats = [0.0, 0.5, 1.0, 1.5, 2.0, 2.51, 3.0]
    assert tempo_bpm(beats) == pytest.approx(120, rel=0.02)
    assert tempo_bpm([0.0]) is None


@pytest.mark.parametrize('interval,expected', [(2.0, 60), (0.2, 150), (0.1, 150), (3.0, 40)])
def test_tempo_folds_into_range(interval, expected):
    beats = list(np.arange(6) * interval)
    assert tempo_bpm(beats) == pytest.approx(expected, rel=0.01)


def test_take_lag_finds_a_constant_delay():
    from evaluate import take_lag
    truth = np.arange(16) * 0.5
    found = truth + 0.12 + np.random.default_rng(0).normal(0, 0.01, 16)
    assert take_lag(truth, found) == pytest.approx(0.12, abs=0.01)
    assert take_lag(truth, np.array([])) == 0.0


def test_swaying_body_makes_no_beats():
    """The wrist is followed relative to the shoulder: the whole body swaying (wrist and shoulder moving together)
    makes no beats, and conducting while swaying gives the same beats as standing still."""
    from dataclasses import replace
    t = np.arange(0, 6, 1 / 30)
    sway = [(0.08 * np.sin(2 * np.pi * 0.9 * ti), 0.06 * np.abs(np.sin(2 * np.pi * 0.9 * ti))) for ti in t]
    still_hand = [MotionFrame(t=ti, wrist=(0.6 + dx, 0.4 + dy), head=None, shoulder=(0.5 + dx, 0.6 + dy), side='right')
                  for ti, (dx, dy) in zip(t, sway)]
    assert detect_beats(still_hand) == []
    take = generate('3/4', 90, bars=6)
    moving = lambda f: 0.08 * np.sin(2 * np.pi * 0.4 * f.t)
    swaying = [replace(f, wrist=(f.wrist[0] + moving(f), f.wrist[1]), shoulder=(0.5 + moving(f), 0.6), side='right')
               for f in take.frames]
    assert f_measure(take.beats, [e.t for e in detect_beats(swaying)]) >= 0.95
