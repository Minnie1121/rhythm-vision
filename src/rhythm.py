"""Beat detection on the conducting wrist, tempo from beat times, and the full rhythm tracker.

A beat is a sharp turn in the wrist's path: the hand arrives with one velocity and leaves with a very different one.
The turn score at time t compares the mean velocity over the BEAT_WINDOW before t with the one after t, so it needs
BEAT_WINDOW of lookahead; a beat is reported about BEAT_WINDOW + BEAT_PEAK_WINDOW after it happened, but with the
time of the beat itself. Phase 3 predicts ahead to hide that delay.
"""

import numpy as np

from config import (BEATS_PER_BAR, BEAT_PEAK_WINDOW, BEAT_WINDOW, MIN_BEAT_INTERVAL, MIN_BEAT_SCORE, MIN_BEAT_STROKE, TEMPO_BEATS,
                    TEMPO_RANGE, TRACK_GAP, UNEVEN_CORRECTION, UNEVEN_GAIN, UNEVEN_MAX, WRIST_BETA, WRIST_D_CUTOFF, WRIST_MIN_CUTOFF)
from events import BeatEvent, TempoState
from filters import OneEuroFilter
from meter import MeterEstimator
from tempo import BeatPLL, LockDetector


class BeatDetector:
    """Feed MotionFrames in time order; `update` returns the BeatEvents confirmed by that frame."""

    def __init__(self, window=BEAT_WINDOW, peak_window=BEAT_PEAK_WINDOW, min_interval=MIN_BEAT_INTERVAL,
                 min_score=MIN_BEAT_SCORE):
        self.window, self.peak_window = window, peak_window
        self.min_interval, self.min_score = min_interval, min_score
        self.filter = OneEuroFilter(WRIST_MIN_CUTOFF, WRIST_BETA, WRIST_D_CUTOFF)
        self.last_beat = None
        # The wrist is followed relative to the body: the shoulder's movement since it was first seen is taken off,
        # so swaying or stepping does not make beats (Nov 17: on the recordings it also raised beat F from 0.656 to
        # 0.688 and cut the prediction error from 45 to 38 ms). Without a shoulder the last body offset is kept.
        self.body_start, self.body = {}, (0.0, 0.0)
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
        if frame.shoulder is not None:      # one start point per hand: each side has its own shoulder
            start = self.body_start.setdefault(frame.side, frame.shoulder)
            self.body = (frame.shoulder[0] - start[0], frame.shoulder[1] - start[1])
        wrist = (frame.wrist[0] - self.body[0], frame.wrist[1] - self.body[1])
        self.t.append(frame.t)
        self.p.append(self.filter(frame.t, wrist))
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
        # Drop: from the highest point since the previous beat down to the lowest point after it, up to a window past
        # the beat (the bottom of a big drop often comes just after the turn is detected)
        drop = 0.0
        if len(recent):
            span = (t >= since) & (t <= tk)
            top = np.argmax(p[span, 1])
            t_top = t[span][top]
            after = (t >= t_top) & (t <= tk + self.window)
            drop = float(p[span, 1][top] - p[after, 1].min())
        sway = stroke_sway(t, p[:, 0], self.last_beat, tk) if self.last_beat is not None else None
        return BeatEvent(t=float(tk), strength=strength, is_downbeat=False, drop=drop, sway=sway)


def stroke_sway(t, x, start, end):
    """Which way the whole stroke from `start` to `end` went sideways: the mean x over its second half minus the mean
    x over its first half. Averages over the whole path, so a beat time off by 50-200 ms barely changes it (reading
    the hand at the beat times, as tried on Oct 26, picked up the start of the next stroke). None if too few samples."""
    seg = (t >= start) & (t <= end)
    ts, xs = t[seg], x[seg]
    if len(ts) < 4:
        return None
    mid = (ts[0] + ts[-1]) / 2
    first, second = ts <= mid, ts >= mid
    if first.sum() < 2 or second.sum() < 2:
        return None
    return float(np.trapezoid(xs[second], ts[second]) / (ts[second][-1] - ts[second][0])
                 - np.trapezoid(xs[first], ts[first]) / (ts[first][-1] - ts[first][0]))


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


class RhythmTracker:
    """Beats, tempo, phase, meter and downbeats from MotionFrames: the detector feeds a phase-locked loop, whose beat
    grid numbers the beats so the meter can be found from their drops.

    `update` returns (BeatEvents accepted on this frame, TempoState or None while there is no tempo yet).
    """

    def __init__(self):
        self.detector = BeatDetector()
        self.pll = BeatPLL()
        self.lock = LockDetector()
        self.meter = MeterEstimator()
        self.generation = self.pll.generation
        self.meter_name = self.downbeat = None
        self.last_index = None
        self.first_beat = None      # time of the first detected beat, for time-to-lock
        self.uneven = {}            # (meter, place in bar) -> usual landing, early (-) or late (+), as a share of a beat

    def _even_time(self, t):
        """The beat time with this conductor's usual landing for its place in the bar taken off, and that place's
        learned landing updated from this beat. Needs a known meter; the landings are kept centred on zero, so the
        conductor's overall lag stays (only the unevenness within the bar is removed)."""
        if not UNEVEN_CORRECTION or self.meter_name is None:
            return t
        peek = self.pll.peek(t)
        if peek is None:
            return t
        index, error = peek
        per_bar, period = BEATS_PER_BAR[self.meter_name], self.pll.period
        place = (self.meter_name, (index - self.downbeat) % per_bar)
        offset = self.uneven.get(place, 0.0)
        # The grid already sits on the corrected beats, so the raw error is this place's full landing
        self.uneven[place] = offset + UNEVEN_GAIN * (error / period - offset)
        places = [self.uneven.get((self.meter_name, k), 0.0) for k in range(per_bar)]
        centred = self.uneven[place] - float(np.mean(places))
        return t - float(np.clip(centred, -UNEVEN_MAX, UNEVEN_MAX)) * period

    def update(self, frame):
        accepted = []
        for event in self.detector.update(frame):
            self.first_beat = event.t if self.first_beat is None else self.first_beat
            meter_before, bar_before = self.meter_name, self._bar_key()
            even_t = self._even_time(event.t)
            index = self.pll.update(even_t)
            if self.pll.generation != self.generation:     # the grid restarted: its indices start over
                self.generation = self.pll.generation
                self.lock.reset()
                self.meter.reset()
                self.meter_name = self.downbeat = self.last_index = None
                self.uneven = {}
            if index is None:
                self.last_index = None      # the next stroke starts at an ignored beat, not at a grid beat
                continue
            # The sway counts only for a stroke from the previous grid beat: after a missed or ignored beat it covers
            # part of a stroke, or two
            sway = event.sway if self.last_index == index - 1 else None
            self.last_index = index
            self.lock.update(self.pll.bpm)
            self.meter.add(index, event.drop, sway)
            self.meter_name, self.downbeat = self.meter.estimate()
            if self._bar_key() != bar_before:
                self.uneven = {}    # a new meter, or beat 1 moved to another grid beat: learned afresh
            event.even_t = even_t if meter_before is not None else None
            event.is_downbeat = self.beat_in_bar(index) == 1
            accepted.append(event)
        return accepted, self.state(frame.t)

    def _bar_key(self):
        """The meter and which grid beats are beat 1 (the learned landings belong to these), or None."""
        if self.meter_name is None:
            return None
        return self.meter_name, self.downbeat % BEATS_PER_BAR[self.meter_name]

    def beat_in_bar(self, index):
        """1-based position of grid beat `index` in its bar, or 0 while the meter is unknown."""
        if self.meter_name is None:
            return 0
        return (index - self.downbeat) % BEATS_PER_BAR[self.meter_name] + 1

    def state(self, t):
        if self.pll.period is None:
            return None
        current = self.pll.index + int(np.floor((t - self.pll.grid_t) / self.pll.period))
        return TempoState(bpm=self.pll.bpm, phase=self.pll.phase(t), beat_in_bar=self.beat_in_bar(current),
                          meter=self.meter_name, next_beat_t=float(self.pll.next_beat(t)), locked=self.lock.locked)
