"""Meter and downbeat from how far the hand drops into each beat, and which way each stroke goes sideways.

The downbeat ends the longest downward stroke of the bar. For each candidate meter and each possible downbeat position
on the beat grid, the separation is how much the downbeats' drops exceed the other beats' drops (a low quantile of
the first over a high quantile of the second). The true meter separates best: a meter that is too short calls some
weak beats downbeats, and one that is too long calls some downbeats weak beats.

Each meter's pattern also has its own sideways strokes (4/4: left, right, back; 3/4: right, back; 2/4: almost none).
The direction score is how well each stroke's sideways direction is predicted by the other strokes at the same place
in the bar (leave one out, so a longer meter does not win just by having more places). The meter with the best drop
separation times (DIRECTION_WEIGHT + direction score) is chosen; the downbeat still comes from the drops.
"""

import numpy as np

from config import (BEATS_PER_BAR, METER_DIRECTION_STROKES, METER_DIRECTION_WEIGHT, METER_HISTORY_BARS,
                    METER_MIN_BARS, METER_MIN_SEPARATION, METERS)


class MeterEstimator:
    def __init__(self, meters=METERS, history_bars=METER_HISTORY_BARS, min_bars=METER_MIN_BARS,
                 min_separation=METER_MIN_SEPARATION):
        self.meters, self.history_bars = meters, history_bars
        self.min_bars, self.min_separation = min_bars, min_separation
        self.reset()

    def reset(self):
        self.drops = {}         # beat grid index -> drop into that beat
        self.sways = {}         # beat grid index -> sideways direction of the stroke into that beat

    def add(self, index, drop, sway=None):
        # Two detected beats on one grid beat: keep the bigger drop, and drop the sway (the stroke is split in two)
        if index in self.drops:
            self.sways.pop(index, None)
        elif sway is not None:
            self.sways[index] = sway
        self.drops[index] = max(drop, self.drops.get(index, 0.0))

    def direction_scores(self, strokes=METER_DIRECTION_STROKES):
        """{meter: score} from the last `strokes` grid beats: 1 - (leave-one-out error predicting each stroke's sway
        from the other strokes at the same place in the bar) / (error predicting it from all other strokes). Near 1
        when the sideways pattern repeats with that bar length, 0 or below when it does not. A meter is left out
        while fewer than 3/4 of the strokes have a sway, or a place in the bar has only one."""
        if not self.sways:
            return {}
        last = max(self.drops)
        index = [i for i in range(last - strokes + 1, last + 1) if i in self.sways]
        if len(index) < 0.75 * strokes:
            return {}
        sway = np.array([self.sways[i] for i in index])
        total, out = sway.sum(), {}
        for meter in self.meters:
            place = np.array(index) % BEATS_PER_BAR[meter]
            error = base = 0.0
            for j in range(len(index)):
                same = place == place[j]
                if same.sum() < 2:
                    break
                error += (sway[j] - (sway[same].sum() - sway[j]) / (same.sum() - 1)) ** 2
                base += (sway[j] - (total - sway[j]) / (len(index) - 1)) ** 2
            else:
                out[meter] = float(1 - error / (base + 1e-12))
        return out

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

    def scores(self):
        """{meter: (score, separation, downbeat)}: each meter's best-separated downbeat position, and its score, the
        separation times (DIRECTION_WEIGHT + direction score). The highest score is the estimate. Empty while too
        few beats have been seen."""
        separations = self.separations()
        # Wait until the longest meter has had time for its bars: before 4/4 has two bars, 2/4 would win by default.
        # Waiting on beats rather than on every meter being scored keeps missed beats from blocking the estimate.
        longest = max(BEATS_PER_BAR[meter] for meter in self.meters)
        if not separations or len(self.drops) < self.min_bars * longest:
            return {}
        best = {}               # meter -> (separation, downbeat) of its best-separated downbeat position
        for (meter, downbeat), separation in separations.items():
            if separation > best.get(meter, (-np.inf, None))[0]:
                best[meter] = (separation, downbeat)
        direction = self.direction_scores()
        return {m: (s * (METER_DIRECTION_WEIGHT + max(0.0, direction.get(m, 0.0))), s, d) for m, (s, d) in best.items()}

    def estimate(self):
        """Return (meter, index of a downbeat on the beat grid), or (None, None) while unsure."""
        scores = self.scores()
        if not scores:
            return None, None
        meter = max(scores, key=lambda m: scores[m][0])
        _, separation, downbeat = scores[meter]
        if separation < self.min_separation:
            return None, None
        return meter, downbeat

