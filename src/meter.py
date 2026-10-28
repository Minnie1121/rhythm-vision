"""Meter and downbeat from how far the hand drops into each beat.

The downbeat ends the longest downward stroke of the bar. For each candidate meter and each possible downbeat position
on the beat grid, the separation is how much the downbeats' drops exceed the other beats' drops (a low quantile of
the first over a high quantile of the second). The true meter separates best: a meter that is too short calls some
weak beats downbeats, and one that is too long calls some downbeats weak beats.
"""

import numpy as np

from config import BEATS_PER_BAR, METER_HISTORY_BARS, METER_MIN_BARS, METER_MIN_SEPARATION, METERS


class MeterEstimator:
    def __init__(self, meters=METERS, history_bars=METER_HISTORY_BARS, min_bars=METER_MIN_BARS,
                 min_separation=METER_MIN_SEPARATION):
        self.meters, self.history_bars = meters, history_bars
        self.min_bars, self.min_separation = min_bars, min_separation
        self.reset()

    def reset(self):
        self.drops = {}         # beat grid index -> drop into that beat

    def add(self, index, drop):
        # Two detected beats on one grid beat: keep the bigger drop
        self.drops[index] = max(drop, self.drops.get(index, 0.0))

    def separations(self):
        """{(meter, downbeat index): separation} for every candidate with enough complete bars."""
        if not self.drops:
            return {}
        last = max(self.drops)
        out = {}
        for meter in self.meters:
            per_bar = BEATS_PER_BAR[meter]
            for offset in range(per_bar):
                end = last - (last - offset + 1) % per_bar   # last index of the most recent complete bar
                down, other, bars = [], [], 0
                for bar_end in range(end, end - self.history_bars * per_bar, -per_bar):
                    bar = [self.drops.get(i) for i in range(bar_end - per_bar + 1, bar_end + 1)]
                    if bar[0] is None or sum(d is None for d in bar) > 1:
                        continue        # a missed downbeat, or more than one missed beat: skip the bar
                    down.append(bar[0])
                    other += [d for d in bar[1:] if d is not None]
                    bars += 1
                if bars >= self.min_bars and other:
                    out[(meter, end - per_bar + 1)] = np.percentile(down, 25) / (np.percentile(other, 75) + 1e-6)
        return out

    def estimate(self):
        """Return (meter, index of a downbeat on the beat grid), or (None, None) while unsure."""
        scores = self.separations()
        # Wait until the longest meter has had time for its bars: before 4/4 has two bars, 2/4 would win by default.
        # Waiting on beats rather than on every meter being scored keeps missed beats from blocking the estimate.
        longest = max(BEATS_PER_BAR[meter] for meter in self.meters)
        if not scores or len(self.drops) < self.min_bars * longest:
            return None, None
        (meter, downbeat), best = max(scores.items(), key=lambda item: item[1])
        if best < self.min_separation:
            return None, None
        return meter, downbeat

