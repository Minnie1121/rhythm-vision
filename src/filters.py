"""Signal smoothing for tracked points."""

import math

import numpy as np


class OneEuroFilter:
    """One Euro filter (Casiez et al., CHI 2012): smooths jitter when slow, follows closely when fast.

    Each call takes a timestamp in seconds and a value (scalar or array); each dimension is filtered separately.
    """

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.t_prev = self.x_prev = self.dx_prev = None

    @staticmethod
    def _alpha(dt, cutoff):
        tau = 1 / (2 * math.pi * cutoff)
        return 1 / (1 + tau / dt)

    def __call__(self, t, x):
        x = np.asarray(x, dtype=float)
        if self.t_prev is None:
            self.t_prev, self.x_prev, self.dx_prev = t, x, np.zeros_like(x)
            return x
        dt = t - self.t_prev
        if dt <= 0:
            return self.x_prev
        a_d = self._alpha(dt, self.d_cutoff)
        dx = a_d * (x - self.x_prev) / dt + (1 - a_d) * self.dx_prev
        a = self._alpha(dt, self.min_cutoff + self.beta * np.abs(dx))
        x_hat = a * x + (1 - a) * self.x_prev
        self.t_prev, self.x_prev, self.dx_prev = t, x_hat, dx
        return x_hat
