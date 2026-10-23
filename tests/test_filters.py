import numpy as np

from config import METERS, WRIST_BETA, WRIST_D_CUTOFF, WRIST_MIN_CUTOFF
from filters import OneEuroFilter
from synthetic import generate


def wrist_filter():
    return OneEuroFilter(WRIST_MIN_CUTOFF, WRIST_BETA, WRIST_D_CUTOFF)


def test_reduces_jitter_on_a_still_hand():
    rng = np.random.default_rng(0)
    t = np.arange(0, 3, 1 / 30)
    x = 0.5 + rng.normal(0, 0.005, len(t))
    f = wrist_filter()
    smoothed = np.array([f(ti, xi) for ti, xi in zip(t, x)])
    # Settings favour beat timing over smoothness (see config.py), so at rest jitter drops ~45%, not more
    assert np.std(smoothed[30:]) < 0.6 * np.std(x[30:])


def lowest_points(take, ys):
    """Time of the lowest wrist height within ±100 ms of each true beat."""
    t = np.array([f.t for f in take.frames])
    out = []
    for b in take.beats[1:-1]:
        near = np.abs(t - b) <= 0.1
        out.append(t[near][np.argmin(ys[near])])
    return np.array(out)


def test_keeps_beat_timing():
    """Smoothing must barely move the bottom of each bounce, where beats are detected.

    Compared with the unfiltered noisy signal, since noise alone already moves the lowest point (most on
    sideways beats, whose vertical bounce is shallow).
    """
    shifts, raw_shifts = [], []
    for meter in METERS:
        for bpm in (60, 90, 120):
            for seed in range(3):
                clean = generate(meter, bpm, bars=6)
                noisy = generate(meter, bpm, bars=6, jitter=0.004, seed=seed)
                f = wrist_filter()
                y = np.array([f(fr.t, fr.wrist)[1] for fr in noisy.frames])
                raw_y = np.array([fr.wrist[1] for fr in noisy.frames])
                truth = lowest_points(clean, np.array([fr.wrist[1] for fr in clean.frames]))
                shifts += list(np.abs(lowest_points(clean, y) - truth))
                raw_shifts += list(np.abs(lowest_points(clean, raw_y) - truth))
    assert np.median(shifts) == 0
    assert np.mean(shifts) <= np.mean(raw_shifts) + 0.005   # at most 5 ms later on average than no filter


def test_handles_repeated_timestamps():
    f = wrist_filter()
    first = f(1.0, [0.5, 0.5])
    assert np.array_equal(f(1.0, [0.9, 0.9]), first)
