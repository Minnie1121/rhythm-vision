"""Playback command recognition: an open palm (lock in, pause, carry on), a fist as a volume slider, V-sign swipes to
pick another piece and crossed forearms (back to Idle)."""

import math
from collections import deque

import numpy as np

from config import (CROSS_HOLD, FADER_HOLD, FADER_MAX, FADER_RELEASE, FADER_SETTLE, FADER_SPAN, FIST_FINGERS,
                    FIST_FOLDED, HAND_ON_WRIST, PALM_BELOW_SHOULDER, PALM_COOLDOWN, PALM_EXTENDED, PALM_FAN, PALM_GAP,
                    PALM_HOLD, PALM_REARM, PALM_STILL, PALM_THUMB, PALM_UPRIGHT, PICK_HOLD, SWIPE_COOLDOWN,
                    SWIPE_DISTANCE, SWIPE_TIME, SWIPE_V_FRAMES, SWIPE_V_RECENT, V_SPREAD)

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
    do not count), with the thumb out, pointing up (a sideways hand does not count). Image x, y only, so the palm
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


def is_fist(hand, folded=FIST_FOLDED, fingers=FIST_FINGERS):
    """A closed hand: at least `fingers` of the four fingers curled, each fingertip no farther from the wrist than
    `folded` times its middle joint (a straight finger's tip is well beyond it; see is_open_palm). The thumb is not
    checked: it may lie across the fingers or beside them."""
    wrist = hand[HAND_WRIST][:2]
    curled = sum(math.dist(wrist, hand[tip][:2]) <= folded * math.dist(wrist, hand[pip][:2]) for pip, tip in FINGERS)
    return curled >= fingers


class VolumeFader:
    """The volume moved by a fist of the free hand, like a slider.

    Held still for FADER_HOLD s, the fist grabs the volume where it is. Then, while it stays closed, the volume
    follows its sideways distance from where it grabbed: moved to the person's right it gets louder, to their left
    softer, the whole range (0 to FADER_MAX) over FADER_SPAN of the image width. Opened, or out of the frame, for
    FADER_RELEASE s, it lets go and the volume stays where it was.

    The conducting hand cannot grab it (pass it as `exclude`): a hand holding a baton, or a loose conducting hand, is
    a fist too. `busy_side` is the free hand from the moment it shows a fist until FADER_SETTLE s after it lets go:
    raising it, holding it and dropping it out of the frame all move it more than a resting conducting hand, so the
    hand picker must keep away from it and the tempo must not follow meanwhile.
    """

    def __init__(self, hold=FADER_HOLD, still=PALM_STILL, span=FADER_SPAN, release=FADER_RELEASE, top=FADER_MAX,
                 settle=FADER_SETTLE):
        self.hold, self.still, self.span = hold, still, span
        self.release, self.top, self.settle = release, top, settle
        self.busy_side = None
        self.let_go = None          # (side, time) of the last let-go
        self.recent = {'left': deque(), 'right': deque()}
        self.side = None            # the hand holding the volume, None when let go
        self.lost_at = None
        self.x0 = self.volume0 = None   # image x of the fist's wrist and the volume when it grabbed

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
            if hand is None or not is_fist(hand):
                self.lost_at = t if self.lost_at is None else self.lost_at
                if t - self.lost_at >= self.release:
                    self.let_go = (self.side, t)
                    self.side = None
                    for r in self.recent.values():
                        r.clear()
                return None
            self.lost_at = None
            # The camera faces the person, so moving to their right lowers the image x
            moved = self.x0 - hand[HAND_WRIST][0]
            return float(np.clip(self.volume0 + moved / self.span * self.top, 0.0, self.top))
        for side, recent in self.recent.items():
            hand = frame.hands.get(side)
            if side == exclude or hand is None or not is_fist(hand):
                recent.clear()
                continue
            if self._held_still(recent, t, tuple(hand[HAND_WRIST][:2])):
                self.side, self.lost_at = side, None
                self.x0, self.volume0 = hand[HAND_WRIST][0], volume
                for r in self.recent.values():
                    r.clear()
                return volume
        return None


def is_v_sign(hand, extended=PALM_EXTENDED, folded=FIST_FOLDED, spread=V_SPREAD):
    """A V: the index and middle fingers straight (as in is_open_palm) and at least `spread` degrees apart, the ring
    and little fingers curled (as in is_fist). The thumb is not checked."""
    wrist = hand[HAND_WRIST][:2]
    reach = [math.dist(wrist, hand[tip][:2]) / (math.dist(wrist, hand[pip][:2]) + 1e-9) for pip, tip in FINGERS]
    if not (reach[0] >= extended and reach[1] >= extended and reach[2] <= folded and reach[3] <= folded):
        return False
    index = _direction(hand, KNUCKLES[0], FINGERS[0][1])
    middle = _direction(hand, KNUCKLES[1], FINGERS[1][1])
    return _angle(index, middle) >= spread


class PieceSwipe:
    """V-sign swipes of the free hand, for picking another piece, and the V held still, to play it.

    A swipe: the hand showed a V on SWIPE_V_FRAMES frames within SWIPE_V_RECENT s and its wrist moved at least SWIPE_DISTANCE of the image width
    sideways within SWIPE_TIME s; to the person's right is +1 (next), to their left -1. The wrist is followed on the
    pose model (MotionFrame.wrists), which keeps a fast hand that the hand model loses to motion blur: mid-swipe the
    fingers cannot be read. After a swipe, movement is ignored for SWIPE_COOLDOWN s and the V must be seen again, so
    bringing the hand back slowly, or lowering it, is not a swipe back.

    `hold_share` is how far (0-1) the V has been held still towards PICK_HOLD; `busy_side` is a hand that showed a V
    in the last second, which must not be taken for the conducting hand or grab the volume. Sides are the pose wrists
    the V hands are on (their hand-model labels when a frame has no pose wrists, as in tests).
    """

    def __init__(self, distance=SWIPE_DISTANCE, time=SWIPE_TIME, recent=SWIPE_V_RECENT, frames=SWIPE_V_FRAMES,
                 cooldown=SWIPE_COOLDOWN, hold=PICK_HOLD, still=PALM_STILL):
        self.distance, self.time, self.recent, self.cooldown = distance, time, recent, cooldown
        self.frames = frames
        self.hold, self.still = hold, still
        self.seen = {'left': deque(), 'right': deque()}  # times a V was on each side (forgotten after a swipe)
        self.active = {}                # side -> last time it showed a V or swiped
        self.track = {'left': deque(), 'right': deque()}    # (t, image x of the wrist)
        self.held = {'left': deque(), 'right': deque()}     # (t, V hand's wrist) while the V is still
        self.quiet_until = -np.inf
        self.hold_share = 0.0
        self.busy_side = None

    @staticmethod
    def _wrist_x(frame, side):
        if frame.wrists:
            return frame.wrists[side][0] if side in frame.wrists else None
        return frame.hands[side][HAND_WRIST][0] if side in frame.hands else None

    @staticmethod
    def _v_hands(frame):
        """{side: hand} of the hands showing a V."""
        found = {}
        for label, hand in frame.hands.items():
            if not is_v_sign(hand):
                continue
            if not frame.wrists:
                found[label] = hand
                continue
            point = hand[HAND_WRIST][:2]
            side = min(frame.wrists, key=lambda s: math.dist(frame.wrists[s], point))
            if math.dist(frame.wrists[side], point) <= HAND_ON_WRIST:
                found[side] = hand
        return found

    def _clear(self):
        for d in (*self.track.values(), *self.held.values()):
            d.clear()

    def update(self, frame, exclude=None):
        """Feed one frame; return (step, held): step is +1, -1 or 0, held True on the frame the V has been held still
        for PICK_HOLD s. The hand named by `exclude` (the conducting hand) is ignored."""
        t, step, held = frame.t, 0, False
        hands = {s: h for s, h in self._v_hands(frame).items() if s != exclude}
        for side in hands:
            self.seen.setdefault(side, deque()).append(t)
            self.active[side] = t
        for side, track in self.track.items():
            x = None if side == exclude else self._wrist_x(frame, side)
            if x is None:
                track.clear()
                continue
            track.append((t, x))
            while track[0][0] < t - self.time:
                track.popleft()
            seen = self.seen.setdefault(side, deque())
            while seen and seen[0] < t - self.recent:
                seen.popleft()
            if t < self.quiet_until or len(seen) < self.frames:
                continue
            moved = track[0][1] - x         # the camera faces the person: moving to their right lowers the image x
            if abs(moved) >= self.distance:
                step = 1 if moved > 0 else -1
                self.quiet_until, self.active[side] = t + self.cooldown, t
                seen.clear()
                self._clear()
                break
        self.hold_share = 0.0
        for side, recent in self.held.items():
            hand = hands.get(side)
            if step or hand is None:
                recent.clear()
                continue
            recent.append((t, tuple(hand[HAND_WRIST][:2])))
            while len(recent) > 1 and recent[1][0] <= t - self.hold:
                recent.popleft()
            points = np.array([p for _, p in recent])
            if np.linalg.norm(points - points.mean(0), axis=1).max() > self.still:
                recent.clear()
                recent.append((t, tuple(hand[HAND_WRIST][:2])))
            self.hold_share = max(self.hold_share, min(1.0, (t - recent[0][0]) / self.hold))
            if t - recent[0][0] >= self.hold - 1e-6:
                held = True
                self._clear()
                self.hold_share = 0.0
                break
        busy = [s for s, seen in self.active.items() if t - seen <= 1.0]
        self.busy_side = max(busy, key=self.active.get) if busy else None
        return step, held
