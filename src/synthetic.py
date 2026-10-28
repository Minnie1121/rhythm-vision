"""Synthetic conducting takes with exact beat times, built from reference/conducting_patterns.png.

Each beat is a bounce: the wrist falls into the beat point and rebounds, like a ball under gravity, so it is
fastest at the beat and changes direction sharply there. Sideways travel between beat points gives each meter
its shape. Coordinates are the conductor's view (x to their right, y up), as in MotionFrame.
"""

from dataclasses import dataclass

import numpy as np

from config import BEATS_PER_BAR
from events import MotionFrame


# Per meter: beat points (x, y) relative to beat 1, and the rebound height after each beat.
# The last rebound is the tall one that lifts the hand back to the top before the next downbeat.
PATTERNS = {
    '2/4': ([(0.0, 0.0), (0.1, 0.2)],
            [0.25, 1.0]),
    '3/4': ([(0.0, 0.0), (0.5, 0.02), (0.4, 0.35)],
            [0.2, 0.15, 0.9]),
    '4/4': ([(0.0, 0.0), (-0.4, 0.05), (0.45, 0.05), (0.35, 0.35)],
            [0.2, 0.25, 0.15, 0.9]),
    '6/8': ([(0.0, 0.0), (-0.25, 0.03), (-0.45, 0.05), (0.25, 0.03), (0.45, 0.05), (0.35, 0.35)],
            [0.15, 0.12, 0.25, 0.12, 0.15, 0.9]),
}
assert all(len(PATTERNS[m][0]) == n for m, n in BEATS_PER_BAR.items())


@dataclass
class SyntheticTake:
    frames: list          # MotionFrame per camera frame
    beats: np.ndarray     # true beat times, seconds
    downbeats: np.ndarray
    meter: str


def beat_times(n_beats, bpm, bpm_end=None, start=0.0):
    """Beat times for a steady tempo, or one ramping linearly (per beat) from bpm to bpm_end."""
    bpms = np.linspace(bpm, bpm if bpm_end is None else bpm_end, n_beats)
    return start + np.concatenate([[0.0], np.cumsum(60 / bpms[:-1])])


def generate(meter, bpm, bars=8, bpm_end=None, fps=30.0, size=0.25, center=(0.5, 0.45),
             jitter=0.0, timing_jitter=0.0, sloppiness=0.0, dropout=0.0, seed=0):
    """Generate a conducting take.

    jitter: tracking noise (std, in image units) added to every frame.
    timing_jitter: std of each beat's timing error, in seconds (a human not hitting the beat exactly).
    sloppiness: std of random changes to beat positions and rebound heights, relative to `size`.
    dropout: fraction of frames where the wrist is lost (None).
    """
    rng = np.random.default_rng(seed)
    points, rebounds = PATTERNS[meter]
    per_bar = len(points)
    n_beats = bars * per_bar + 1  # end on the downbeat after the last bar
    beats = beat_times(n_beats, bpm, bpm_end, start=0.5)
    beats = beats + rng.normal(0, timing_jitter, n_beats) * (np.arange(n_beats) > 0)
    beats = np.maximum.accumulate(beats)

    base = np.array(points * (bars + 1))[:n_beats] * size
    pos = base + rng.normal(0, sloppiness * size, base.shape) + center
    heights = np.array(rebounds * (bars + 1))[:n_beats] * size
    heights = heights * np.clip(1 + rng.normal(0, sloppiness, n_beats), 0.3, None)

    # Before the first beat the hand starts at the top of the pattern and falls into beat 1
    top = pos[0] + (0, rebounds[-1] * size)
    t = np.arange(0, beats[-1] + 1e-9, 1 / fps)
    frames = []
    for ti in t:
        k = min(np.searchsorted(beats, ti, side='right') - 1, n_beats - 2)
        if k < 0:
            u = ti / beats[0]
            xy = top + (pos[0] - top) * u ** 2   # free fall from rest at the top
        else:
            u = (ti - beats[k]) / (beats[k + 1] - beats[k])
            # Into a downbeat the sideways travel finishes by the top of the rebound, so beat 1 drops straight down
            ux = np.sin(np.pi / 2 * min(1.0, 2 * u)) ** 2 if (k + 1) % per_bar == 0 else u
            xy = pos[k] + (pos[k + 1] - pos[k]) * (ux, u) + (0, heights[k] * 4 * u * (1 - u))
        xy = xy + rng.normal(0, jitter, 2)
        wrist = None if rng.random() < dropout else (float(xy[0]), float(xy[1]))
        frames.append(MotionFrame(t=float(ti), wrist=wrist, head=None))
    return SyntheticTake(frames=frames, beats=beats, downbeats=beats[::per_bar], meter=meter)
