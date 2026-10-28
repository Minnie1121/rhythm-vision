"""Beat detection on the conducting wrist, and tempo from beat times.

A beat is a sharp turn in the wrist's path: the hand arrives with one velocity and leaves with a very different one.
The turn score at time t compares the mean velocity over the BEAT_WINDOW before t with the one after t, so it needs
BEAT_WINDOW of lookahead; a beat is reported about BEAT_WINDOW + BEAT_PEAK_WINDOW after it happened, but with the
time of the beat itself. Phase 3 predicts ahead to hide that delay.
"""

import numpy as np

from config import (BEAT_PEAK_WINDOW, BEAT_WINDOW, MIN_BEAT_INTERVAL, MIN_BEAT_SCORE, MIN_BEAT_STROKE, TEMPO_BEATS,
                    TEMPO_RANGE, TRACK_GAP, WRIST_BETA, WRIST_D_CUTOFF, WRIST_MIN_CUTOFF)
from events import BeatEvent
from filters import OneEuroFilter


class BeatDetector:
    """Feed MotionFrames in time order; `update` returns the BeatEvents confirmed by that frame."""

    def __init__(self, window=BEAT_WINDOW, peak_window=BEAT_PEAK_WINDOW, min_interval=MIN_BEAT_INTERVAL,
                 min_score=MIN_BEAT_SCORE):
        self.window, self.peak_window = window, peak_window
        self.min_interval, self.min_score = min_interval, min_score
        self.filter = OneEuroFilter(WRIST_MIN_CUTOFF, WRIST_BETA, WRIST_D_CUTOFF)
        self.last_beat = None
        self._restart()

    def _restart(self):
        self.filter.reset()
        self.t, self.p = [], []     # smoothed wrist track
        self.scores = []            # (t, turn score) for every scored sample
        self.next_peak = 0          # first score not yet checked for being a peak
        self.last_scored = -np.inf

    def update(self, frame):
        if frame.wrist is None:
            return []
        if self.t and frame.t - self.t[-1] > TRACK_GAP:
            self._restart()
        self.t.append(frame.t)
        self.p.append(self.filter(frame.t, frame.wrist))
        self._score_new_samples()
        return self._confirm_peaks()

    def _score_new_samples(self):
        t, p = np.array(self.t), np.array(self.p)
        first = np.searchsorted(t, max(t[0] + self.window, self.last_scored), side='right')
        last = np.searchsorted(t, t[-1] - self.window, side='right')
        for i in range(first, last):
            before = np.array([np.interp(t[i] - self.window, t, p[:, k]) for k in (0, 1)])
            after = np.array([np.interp(t[i] + self.window, t, p[:, k]) for k in (0, 1)])
            v_in, v_out = (p[i] - before) / self.window, (after - p[i]) / self.window
            speed_in, speed_out = np.linalg.norm(v_in), np.linalg.norm(v_out)
            cos = v_in @ v_out / (speed_in * speed_out + 1e-12)
            # Geometric mean: a turn needs motion on both sides, so a hand that merely stops or starts scores low.
            # A beat is a bounce (down then up), so the velocity change must point up; the top of a rebound
            # turns just as sharply but the other way (up then down) and scores zero.
            change = v_out - v_in
            upward = max(0.0, change[1]) / (np.linalg.norm(change) + 1e-12)
            self.scores.append((t[i], np.sqrt(speed_in * speed_out) * (1 - cos) / 2 * upward))
            self.last_scored = t[i]
        # Keep a few seconds of history
        while self.t[0] < self.t[-1] - 3.0 and len(self.t) > 2:
            self.t.pop(0), self.p.pop(0)

    def _confirm_peaks(self):
        events, scores = [], self.scores
        while self.next_peak < len(scores) and scores[self.next_peak][0] + self.peak_window <= scores[-1][0]:
            k = self.next_peak
            self.next_peak += 1
            tk, sk = scores[k]
            around = [s for tj, s in scores if abs(tj - tk) <= self.peak_window]
            if sk < self.min_score or sk < max(around):
                continue
            if self.last_beat is not None and tk - self.last_beat < self.min_interval:
                continue
            event = self._make_event(k)
            if event.strength >= MIN_BEAT_STROKE:
                self.last_beat = event.t
                events.append(event)
        drop = self.next_peak - 20
        if drop > 0 and scores[drop][0] < scores[-1][0] - 2.0:
            del scores[:drop]
            self.next_peak -= drop
        return events

    def _make_event(self, k):
        scores = self.scores
        tk, sk = scores[k]
        if 0 < k < len(scores) - 1:  # parabola through the peak and its neighbours, to beat the frame spacing
            below, above = scores[k - 1][1], scores[k + 1][1]
            curve = below - 2 * sk + above
            if curve < 0:
                tk += np.clip(0.5 * (below - above) / curve, -0.5, 0.5) * (scores[k + 1][0] - scores[k - 1][0]) / 2
        # Stroke size: how far the hand was from the beat point at its farthest since the previous beat
        since = self.last_beat if self.last_beat is not None else tk - 1.0
        t, p = np.array(self.t), np.array(self.p)
        recent = p[(t >= since) & (t <= tk)]
        here = np.array([np.interp(tk, t, p[:, 0]), np.interp(tk, t, p[:, 1])])
        strength = float(np.linalg.norm(recent - here, axis=1).max()) if len(recent) else 0.0
        return BeatEvent(t=float(tk), strength=strength, is_downbeat=False)


def detect_beats(frames):
    """Run a fresh detector over a list of MotionFrames and return every BeatEvent."""
    detector = BeatDetector()
    return [event for frame in frames for event in detector.update(frame)]


def tempo_bpm(beat_times, count=TEMPO_BEATS, bpm_range=TEMPO_RANGE):
    """Median of the last `count` beat intervals as BPM, folded into `bpm_range` by doubling or halving."""
    if len(beat_times) < 2:
        return None
    bpm = 60 / float(np.median(np.diff(beat_times[-(count + 1):])))
    low, high = bpm_range
    while bpm < low:
        bpm *= 2
    while bpm > high:
        bpm /= 2
    return bpm
