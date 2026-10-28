"""Plot a recorded take's wrist motion against the clicks and the detected beats (bars 2-4), saved under images/.

Example: python src/plot_take.py data/gestures/<take> [more takes...]
"""

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config import BEATS_PER_BAR, ROOT, WRIST_BETA, WRIST_D_CUTOFF, WRIST_MIN_CUTOFF
from filters import OneEuroFilter
from replay import load_session, motion_frames
from rhythm import detect_beats

IMAGES_DIR = ROOT / 'images'
COLORS = ['#d62728', '#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e', '#8c564b']


def plot_take(folder):
    folder = Path(folder)
    meta, samples = load_session(folder)
    start = samples[0][0]
    frames = [replace(f, t=f.t - start) for f in motion_frames(samples)]
    found = np.array([e.t for e in detect_beats(frames)])
    clicks = np.array(meta['beats']) - start
    per_bar = BEATS_PER_BAR[meta['meter']]
    tracked = [f for f in frames if f.wrist]
    t = np.array([f.t for f in tracked])
    raw = np.array([f.wrist for f in tracked])
    smooth = OneEuroFilter(WRIST_MIN_CUTOFF, WRIST_BETA, WRIST_D_CUTOFF)
    p = np.array([smooth(ti, xy) for ti, xy in zip(t, raw)])
    a, b = clicks[per_bar] - 0.3, clicks[4 * per_bar] + 0.2
    sel = (t >= a) & (t <= b)
    shown = found[(found >= a) & (found <= b)]

    fig = plt.figure(figsize=(15, 9))
    top = fig.add_subplot(2, 1, 1)
    top.plot(t[sel], p[sel, 1], color='black', lw=1.5, label='wrist height (smoothed)')
    top.plot(t[sel], raw[sel, 1], '.', color='gray', ms=4, label='tracked frames')
    top.plot(t[sel], p[sel, 0], color='#999', lw=1, ls='--', label='wrist x (sideways)')
    top.axhspan(min(top.get_ylim()[0], -0.05), 0, color='red', alpha=0.08, label='below the camera image')
    for i, c in enumerate(clicks):
        if a <= c <= b:
            top.axvline(c, color=COLORS[i % per_bar], lw=2, alpha=0.6)
            top.text(c, p[sel, 1].max() + 0.02, f'beat {i % per_bar + 1}', color=COLORS[i % per_bar], ha='center',
                     fontsize=9)
    top.plot(shown, np.interp(shown, t, p[:, 1]), 'v', color='black', ms=11, label='detected beat')
    top.set_xlabel('time (s)  -  colored lines = clicks')
    top.set_ylabel('position (image units, y up)')
    top.set_title(f'{folder.name}: bars 2-4')
    top.legend(loc='lower left', fontsize=8)

    path = fig.add_subplot(2, 2, 3)
    path.plot(p[sel, 0], p[sel, 1], color='#bbb', lw=1)
    for i, c in enumerate(clicks):
        if a <= c <= b:
            path.plot(np.interp(c, t, p[:, 0]), np.interp(c, t, p[:, 1]), 'o', color=COLORS[i % per_bar], ms=10)
    path.plot(np.interp(shown, t, p[:, 0]), np.interp(shown, t, p[:, 1]), 'v', color='black', ms=9)
    path.set_title('path in conductor view: dots = hand at each click, triangles = detected')
    path.set_aspect('equal', 'datalim')

    timing = fig.add_subplot(2, 2, 4)
    for pos in range(per_bar):
        offsets = [1000 * (found[np.argmin(np.abs(found - c))] - c) for c in clicks[per_bar:-per_bar][pos::per_bar]]
        timing.scatter([pos + 1] * len(offsets), offsets, color=COLORS[pos], s=30)
    timing.axhline(0, color='black', lw=0.8)
    timing.axhspan(-70, 70, color='green', alpha=0.08)
    timing.set_xlabel('beat in bar')
    timing.set_ylabel('nearest detected beat - click (ms)')
    timing.set_title('timing per beat position, bars 2-7 (green = +-70 ms)')

    fig.tight_layout()
    IMAGES_DIR.mkdir(exist_ok=True)
    out = IMAGES_DIR / f'{folder.name}.png'
    fig.savefig(out, dpi=80)
    plt.close(fig)
    return out


if __name__ == '__main__':
    for take in sys.argv[1:]:
        print(plot_take(take))
