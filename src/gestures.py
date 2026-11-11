"""Playback command recognition: an open palm (lock in, pause, carry on), a flat hand as a volume fader and crossed
forearms (back to Idle)."""

import math
from collections import deque

import numpy as np

from config import (CROSS_HOLD, FADER_DEAD_ZONE, FADER_HOLD, FADER_MAX, FADER_RATE, FADER_RELEASE, FADER_SETTLE,
                    FADER_SIDEWAYS,
                    FADER_TOGETHER, PALM_BELOW_SHOULDER, PALM_COOLDOWN, PALM_EXTENDED, PALM_FAN, PALM_GAP, PALM_HOLD,
                    PALM_REARM, PALM_STILL, PALM_THUMB, PALM_UPRIGHT)

# MediaPipe hand landmarks: 0 is the wrist; (PIP joint, fingertip) of the index, middle, ring and little fingers
HAND_WRIST = 0
FINGERS = ((6, 8), (10, 12), (14, 16), (18, 20))
KNUCKLES = (5, 9, 13, 17)           # the fingers' base joints (MCP), in the same order
THUMB_BASE, THUMB_TIP = 2, 4


def _direction(hand, base, tip):
    return np.subtract(hand[tip][:2], hand[base][:2])


def _angle(u, v):
    """Degrees between two 2D directions."""
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def finger_spread(hand):
    """(index-to-little fan, smallest gap between neighbouring fingers, thumb-to-index), in degrees; each finger's
    direction runs from its base joint to its tip."""
    fingers = [_direction(hand, base, tip) for base, (_, tip) in zip(KNUCKLES, FINGERS)]
    thumb = _direction(hand, THUMB_BASE, THUMB_TIP)
    gaps = [_angle(a, b) for a, b in zip(fingers, fingers[1:])]
    return _angle(fingers[0], fingers[-1]), min(gaps), _angle(thumb, fingers[0])


def is_open_palm(hand, extended=PALM_EXTENDED, fan=PALM_FAN, gap=PALM_GAP, thumb=PALM_THUMB, upright=PALM_UPRIGHT):
    """A fully open hand: all four fingers straight (each fingertip at least `extended` times as far from the wrist
    as its middle joint; a curled finger folds its tip back toward the palm) and spread apart (fingers side by side
    do not count), with the thumb out, pointing up (a sideways hand is the volume fader). Image x, y only, so the palm
    must face the camera."""
    wrist = hand[HAND_WRIST][:2]
    if not all(math.dist(wrist, hand[tip][:2]) >= extended * math.dist(wrist, hand[pip][:2]) for pip, tip in FINGERS):
        return False
    spread, smallest, thumb_out = finger_spread(hand)
    middle = _direction(hand, KNUCKLES[1], FINGERS[1][1])
    up = _angle(middle, (0.0, -1.0))                # image y grows downward
    return spread >= fan and smallest >= gap and thumb_out >= thumb and up <= upright


class PalmGesture:
    """Fires once when either hand shows an open palm, raised (wrist no more than PALM_BELOW_SHOULDER under the
    shoulder) and still (within PALM_STILL of its mean) for PALM_HOLD s.

    Either hand counts: a conducting hand is never still that long while it conducts, and the hand picker may hand
    the conducting role to the raised hand when the other one leaves the frame. After firing, the palm must be gone
    for PALM_REARM s and PALM_COOLDOWN s must pass before it fires again, so one long hold is one command.
    """

    def __init__(self, hold=PALM_HOLD, still=PALM_STILL, cooldown=PALM_COOLDOWN, rearm=PALM_REARM,
                 below_shoulder=PALM_BELOW_SHOULDER):
        self.hold, self.still, self.cooldown, self.rearm = hold, still, cooldown, rearm
        self.below_shoulder = below_shoulder
        self.recent = {'left': deque(), 'right': deque()}
        self.last_seen = None       # last time an open, raised palm was seen
        self.fired_at = None
        self.armed = True

    def _palm_at(self, frame, hand):
        """The palm's wrist (image x, y) if `hand` is an open palm raised high enough, else None."""
        if hand is None or not is_open_palm(hand):
            return None
        x, y = hand[HAND_WRIST][:2]
        if frame.shoulder is not None and 1 - y < frame.shoulder[1] - self.below_shoulder:
            return None
        return x, y

    def update(self, frame):
        """Feed one frame; True on the frame the command fires."""
        t, seen = frame.t, False
        for side, recent in self.recent.items():
            palm = self._palm_at(frame, frame.hands.get(side))
            if palm is None:
                recent.clear()
                continue
            seen = True
            recent.append((t, palm))
            while len(recent) > 1 and recent[1][0] <= t - self.hold:   # keep one point at or before the window start
                recent.popleft()
        if seen:
            self.last_seen = t
        elif self.last_seen is None or t - self.last_seen >= self.rearm:
            self.armed = True
        if not self.armed or (self.fired_at is not None and t - self.fired_at < self.cooldown):
            return False
        for recent in self.recent.values():
            if recent and t - recent[0][0] >= self.hold - 1e-6:
                points = np.array([p for _, p in recent])
                if np.linalg.norm(points - points.mean(0), axis=1).max() <= self.still:
                    self.fired_at, self.armed = t, False
                    for r in self.recent.values():
                        r.clear()
                    return True
        return False


def _segments_cross(a, b, c, d):
    """True if segment a-b crosses segment c-d."""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0


def forearms_crossed(frame):
    """Both forearms seen, pointing up (each wrist above its elbow) and crossing each other in an X."""
    if len(frame.forearms) < 2:
        return False
    (le, lw), (re, rw) = frame.forearms['left'], frame.forearms['right']
    return lw[1] > le[1] and rw[1] > re[1] and _segments_cross(le, lw, re, rw)


class CrossedArms:
    """Fires once when the forearms stay crossed in an X for CROSS_HOLD s; they must be uncrossed before it fires
    again. Each forearm must point up, so a resting arm hanging down never counts, even when the conducting arm
    sweeps across it."""

    def __init__(self, hold=CROSS_HOLD):
        self.hold = hold
        self.since = None           # time the current crossing started
        self.fired = False
        self.crossed = False        # crossed on the latest frame

    def update(self, frame):
        self.crossed = forearms_crossed(frame)
        if not self.crossed:
            self.since, self.fired = None, False
            return False
        self.since = frame.t if self.since is None else self.since
        if not self.fired and frame.t - self.since >= self.hold:
            self.fired = True
            return True
        return False


def is_flat_hand(hand, extended=PALM_EXTENDED, together=FADER_TOGETHER, sideways=FADER_SIDEWAYS):
    """Four fingers straight and side by side, pointing sideways: the conductor's flat hand for louder and softer.
    Spread fingers (the open palm) or fingers pointing up do not count."""
    wrist = hand[HAND_WRIST][:2]
    if not all(math.dist(wrist, hand[tip][:2]) >= extended * math.dist(wrist, hand[pip][:2]) for pip, tip in FINGERS):
        return False
    fan, _, _ = finger_spread(hand)
    middle = _direction(hand, KNUCKLES[1], FINGERS[1][1])
    tilt = _angle(middle, (middle[0], 0.0))         # against the horizontal, pointing left or right
    return fan <= together and tilt <= sideways


class VolumeFader:
    """The volume moved by a flat hand (see `is_flat_hand`), like a lever.

    Held still for FADER_HOLD s, the flat hand grabs the volume and its height is the starting point. Moved up from
    there (more than FADER_DEAD_ZONE) and held still, the volume keeps rising by FADER_RATE per s; moved down and held
    still, it keeps falling; held still back near the starting point, it stops. It goes on rising or falling while
    the hand moves, until the hand leaves the frame or changes shape for FADER_RELEASE s, which lets go of the volume.
    Between 0 and FADER_MAX. `direction` is +1 (rising), -1 (falling) or 0.

    The conducting hand cannot grab it (pass it as `exclude`): it is often flat and sideways, and still for a moment
    at slow beats. `busy_side` is the free hand from the moment it shows the flat shape until FADER_SETTLE s after it
    lets go: raising it, holding it and dropping it out of the frame all move it more than a resting conducting hand,
    so the hand picker must keep away from it and the tempo must not follow meanwhile.
    """

    def __init__(self, hold=FADER_HOLD, still=PALM_STILL, dead_zone=FADER_DEAD_ZONE, rate=FADER_RATE,
                 release=FADER_RELEASE, top=FADER_MAX, settle=FADER_SETTLE):
        self.hold, self.still, self.dead_zone, self.rate = hold, still, dead_zone, rate
        self.release, self.top, self.settle = release, top, settle
        self.busy_side = None
        self.let_go = None          # (side, time) of the last let-go
        self.recent = {'left': deque(), 'right': deque()}
        self.side = None            # the hand holding the volume, None when let go
        self.lost_at = None
        self.direction = 0

    @property
    def engaged(self):
        return self.side is not None

    def _held_still(self, recent, t, point):
        """Add a wrist point; True once the points of the last `hold` s stay within `still` of their mean."""
        recent.append((t, point))
        while len(recent) > 1 and recent[1][0] <= t - self.hold:   # keep one point at or before the window start
            recent.popleft()
        points = np.array([p for _, p in recent])
        return t - recent[0][0] >= self.hold - 1e-6 and np.linalg.norm(points - points.mean(0), axis=1).max() <= self.still

    def update(self, frame, volume, exclude=None):
        """Feed one frame and the current volume; return the new volume while engaged, else None. The hand named by
        `exclude` cannot grab the volume."""
        t = frame.t
        volume = self._update(frame, volume, exclude)
        candidates = [s for s, r in self.recent.items() if r and s != exclude]
        settling = self.let_go is not None and t - self.let_go[1] < self.settle
        self.busy_side = self.side or (candidates[0] if candidates else None) or (self.let_go[0] if settling else None)
        return volume

    def _update(self, frame, volume, exclude):
        t = frame.t
        if self.side is not None:
            hand = frame.hands.get(self.side)
            if hand is None or not is_flat_hand(hand):
                self.lost_at = t if self.lost_at is None else self.lost_at
                if t - self.lost_at >= self.release:
                    self.let_go = (self.side, t)
                    self.side, self.direction = None, 0
                    for r in self.recent.values():
                        r.clear()
                return None
            self.lost_at = None
            dt, self.t = t - self.t, t
            wrist = tuple(hand[HAND_WRIST][:2])
            if self._held_still(self.recent[self.side], t, wrist):
                rise = self.y0 - wrist[1]               # image y grows downward
                self.direction = 0 if abs(rise) <= self.dead_zone else (1 if rise > 0 else -1)
            self.volume = float(np.clip(self.volume + self.direction * self.rate * dt, 0.0, self.top))
            return self.volume
        for side, recent in self.recent.items():
            hand = frame.hands.get(side)
            if side == exclude or hand is None or not is_flat_hand(hand):
                recent.clear()
                continue
            if self._held_still(recent, t, tuple(hand[HAND_WRIST][:2])):
                self.side, self.lost_at, self.direction, self.t = side, None, 0, t
                self.volume, self.y0 = volume, hand[HAND_WRIST][1]
                for r in self.recent.values():
                    r.clear()
                return volume
        return None
