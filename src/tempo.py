"""Tempo and phase from detected beats: a phase-locked loop on a beat grid, and the locked state."""

import numpy as np

from config import (LOCK_BEATS, LOCK_TOLERANCE, PLL_OUTLIER, PLL_PERIOD_GAIN, PLL_PHASE_GAIN, PLL_RESET_AFTER,
                    RESTART_BEATS, TEMPO_RANGE)


def fold_period(period, bpm_range=TEMPO_RANGE):
    """Double or halve a beat period until its tempo is inside bpm_range."""
    low, high = bpm_range
    while 60 / period < low:
        period /= 2
    while 60 / period > high:
        period *= 2
    return period


class BeatPLL:
    """A beat grid (period and the time of its latest beat) pulled toward each detected beat: the phase by the beat's
    timing error, the period toward the median interval of the recent beats.

    A detected beat is matched to the nearest grid beat, so missed beats are skipped over. A beat far from every grid
    beat is treated as an extra and ignored; several extras in a row mean the tempo changed and the grid restarts from
    the median interval of the recent beats (real beats in a bar are uneven by up to about 20%, so two beats are not
    enough to restart from).
    """

    def __init__(self, phase_gain=PLL_PHASE_GAIN, period_gain=PLL_PERIOD_GAIN, outlier=PLL_OUTLIER,
                 reset_after=PLL_RESET_AFTER):
        self.phase_gain, self.period_gain = phase_gain, period_gain
        self.outlier, self.reset_after = outlier, reset_after
        self.generation = 0     # counts restarts, so users of the grid indices know when they start over
        self.recent = []        # the last few detected beat times, accepted or not
        self._restart()

    def _restart(self):
        self.period = self.grid_t = None
        self.index = 0          # grid index of grid_t
        self.extras = 0
        self.generation += 1

    def update(self, t):
        """Feed a detected beat time; return its grid index, or None if it started the grid or was ignored."""
        self.recent = self.recent[-(RESTART_BEATS - 1):] + [t]
        if self.period is None:
            if len(self.recent) < 2:
                return None
            self.period = fold_period(float(np.median(np.diff(self.recent))))
            self.grid_t, self.index = t, 1
            return 1
        steps = round((t - self.grid_t) / self.period)
        error = t - (self.grid_t + steps * self.period)
        if steps < 1 or abs(error) > self.outlier * self.period:
            self.extras += 1
            if self.extras >= self.reset_after:
                self._restart()
                self.recent = self.recent[-RESTART_BEATS:]
                if len(self.recent) >= 2:   # restart at once from the recent beats
                    self.period = fold_period(float(np.median(np.diff(self.recent))))
                    self.grid_t = t
            return None
        self.extras = 0
        observed = fold_period(float(np.median(np.diff(self.recent)))) if len(self.recent) >= 3 else self.period
        if not 0.625 < observed / self.period < 1.6:
            # The grid runs at double or half the beat (it can start that way from small movements before conducting):
            # restart it from the recent beats
            self._restart()
            self.period, self.grid_t, self.index = observed, t, 1
            return 1
        self.grid_t += steps * self.period + self.phase_gain * error
        # The period follows the median of the recent beat intervals (robust to one extra or missed beat)
        self.period += self.period_gain * (observed - self.period)
        self.index += steps
        return self.index

    def peek(self, t):
        """(grid index, timing error in s) that a beat at t would be matched to, without moving the grid; None while
        there is no grid or t would be treated as an extra."""
        if self.period is None:
            return None
        steps = round((t - self.grid_t) / self.period)
        error = t - (self.grid_t + steps * self.period)
        if steps < 1 or abs(error) > self.outlier * self.period:
            return None
        return self.index + steps, error

    @property
    def bpm(self):
        return None if self.period is None else 60 / self.period

    def next_beat(self, t):
        """Predicted time of the first grid beat after t."""
        return self.grid_t + self.period * max(1, np.ceil((t - self.grid_t) / self.period))

    def phase(self, t):
        """0..1 position within the current beat at time t."""
        return float(((t - self.grid_t) / self.period) % 1.0)


class LockDetector:
    """Locked once the tempo at LOCK_BEATS consecutive beats stays within LOCK_TOLERANCE of their median."""

    def __init__(self, beats=LOCK_BEATS, tolerance=LOCK_TOLERANCE):
        self.beats, self.tolerance = beats, tolerance
        self.reset()

    def reset(self):
        self.bpms = []
        self.locked = False

    def update(self, bpm):
        self.bpms = self.bpms[-(self.beats - 1):] + [bpm]
        recent = np.array(self.bpms)
        self.locked = len(recent) == self.beats and bool(np.all(np.abs(recent / np.median(recent) - 1) <= self.tolerance))
        return self.locked
