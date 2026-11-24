"""Landmark overlays, motion trails, and beat indicators."""

from collections import deque

import cv2

from config import MIN_VISIBILITY
from tracker import POSE_LEFT_WRIST, POSE_RIGHT_WRIST, MotionFrameBuilder

EDGE = 0.05     # image units: a wrist this close to the image border is warned about before it leaves
TRAIL = 1.0     # s of wrist path drawn

# Status of the conducting wrist in one frame, from best to worst. The last three count as missing in
# replay.wrist_missing_share, so the live counter matches the check after the take.
OK, NEAR_EDGE, OUTSIDE, NO_HAND, NO_WRIST = 'ok', 'near edge', 'outside', 'no hand', 'no wrist'
MISSING = (OUTSIDE, NO_HAND, NO_WRIST)

MESSAGES = {
    OK: 'wrist OK',
    NEAR_EDGE: 'wrist near the edge of the frame',
    OUTSIDE: 'WRIST OUT OF FRAME - step back or keep the stroke smaller',
    NO_HAND: 'HAND NOT SEEN - keep the hand open, fingers visible, in good light',
    NO_WRIST: 'WRIST NOT SEEN - arm or body not found',
}
COLORS = {OK: (0, 200, 0), NEAR_EDGE: (0, 220, 255), OUTSIDE: (0, 0, 255), NO_HAND: (0, 0, 255), NO_WRIST: (0, 0, 255)}


def wrist_status(frame, landmarks, edge=EDGE):
    """(status, conducting wrist in camera image coords or None) for a MotionFrame and the landmarks it came from."""
    pose = landmarks['pose']
    index = POSE_LEFT_WRIST if frame.side == 'left' else POSE_RIGHT_WRIST
    raw = (pose[index][0], pose[index][1]) if pose is not None and pose[index][3] >= MIN_VISIBILITY else None
    if frame.wrist is None:
        # The pose model placed the wrist but the hand model has not seen a hand on it lately (see MotionFrameBuilder)
        return (NO_WRIST if raw is None else NO_HAND), raw
    x, y = raw
    if not (0 <= x <= 1 and 0 <= y <= 1):
        return OUTSIDE, raw
    if min(x, y, 1 - x, 1 - y) < edge:
        return NEAR_EDGE, raw
    return OK, raw


def preview_point(frame):
    """A MotionFrame's conducting wrist (conductor's view) -> mirrored (selfie) preview coords (0-1, y down), or None.
    The conductor's view mirrors a left hand once more (tracker.conductor_view), so that is undone here."""
    if frame.wrist is None:
        return None
    x, y = frame.wrist
    return (1 - x if frame.side == 'left' else x), 1 - y


class WristTrail:
    """The app's view of the conducting wrist while testing: a dot where it is and its last `trail` s of path, with
    gaps where the wrist was not seen. Drawing only; it changes nothing the app does."""

    def __init__(self, trail=TRAIL):
        self.trail, self.path = trail, deque()    # (t, preview point or None)

    def update(self, frame):
        self.path.append((frame.t, preview_point(frame)))
        while self.path and self.path[0][0] < frame.t - self.trail:
            self.path.popleft()

    OLD, NEW = (190, 70, 120), (60, 190, 255)   # BGR: the trail runs from violet (oldest) to warm amber (now)

    def draw(self, screen):
        """A glowing trail that warms and thickens toward the present, and a ringed dot with a soft halo."""
        height, width = screen.shape[:2]
        scale = height / 720                    # sizes are set for a 720-pixel-high preview
        pixels = [None if p is None else (int(round(p[0] * width)), int(round(p[1] * height))) for _, p in self.path]

        def size(n):
            return max(1, int(round(n * scale)))

        def mix(share):
            return tuple(int(round(o + (n - o) * share)) for o, n in zip(self.OLD, self.NEW))

        seen = [p for p in pixels if p is not None]
        if not seen:
            return
        # Wide strokes blended in at low opacity give the glow; only the box around the trail is blended (the whole
        # frame took about 10 ms at 1080p)
        pad = size(40)
        x0, y0 = max(0, min(p[0] for p in seen) - pad), max(0, min(p[1] for p in seen) - pad)
        x1, y1 = min(width, max(p[0] for p in seen) + pad), min(height, max(p[1] for p in seen) + pad)
        if x1 > x0 and y1 > y0:
            box = screen[y0:y1, x0:x1]
            glow = box.copy()
            for i in range(1, len(pixels)):
                if pixels[i - 1] is not None and pixels[i] is not None:
                    share = i / len(pixels)
                    a, b = (pixels[i - 1][0] - x0, pixels[i - 1][1] - y0), (pixels[i][0] - x0, pixels[i][1] - y0)
                    cv2.line(glow, a, b, mix(share), size(4 + 14 * share), cv2.LINE_AA)
            dot = pixels[-1]
            if dot is not None:
                cv2.circle(glow, (dot[0] - x0, dot[1] - y0), size(34), self.NEW, -1, cv2.LINE_AA)
            cv2.addWeighted(glow, 0.35, box, 0.65, 0, box)
        dot = pixels[-1]
        for i in range(1, len(pixels)):
            if pixels[i - 1] is not None and pixels[i] is not None:
                share = i / len(pixels)
                cv2.line(screen, pixels[i - 1], pixels[i], mix(share), size(1 + 4 * share), cv2.LINE_AA)
        if dot is not None:
            cv2.circle(screen, dot, size(13), self.NEW, -1, cv2.LINE_AA)
            cv2.circle(screen, dot, size(13), (255, 255, 255), size(3), cv2.LINE_AA)


class WristOverlay:
    """Live view of the conducting wrist for the recorder: where it is, its recent path, and why it is lost.

    Uses the same MotionFrameBuilder as replay, so a fresh overlay fed every recorded sample agrees with
    replay.wrist_missing_share on which frames miss the wrist.
    """

    def __init__(self, trail=TRAIL):
        self.builder, self.trail = MotionFrameBuilder(), trail
        self.path = deque()     # (t, image point or None, status)
        self.status = NO_WRIST
        self.counted = self.missing = 0

    def update(self, t, landmarks, counting=False):
        """Add one frame; `counting` frames (the conducting part of a take) go into the live missing share."""
        self.status, point = wrist_status(self.builder.update(t, landmarks), landmarks)
        self.path.append((t, point, self.status))
        while self.path and self.path[0][0] < t - self.trail:
            self.path.popleft()
        if counting:
            self.counted += 1
            self.missing += self.status in MISSING
        return self.status

    def draw(self, screen):
        """Draw on a mirrored (selfie) preview of the camera image."""
        height, width = screen.shape[:2]

        def pixel(point):   # camera image coords -> mirrored preview pixels
            return int(round((1 - point[0]) * width)), int(round(point[1] * height))

        inset = (int(EDGE * width), int(EDGE * height))
        cv2.rectangle(screen, inset, (width - inset[0], height - inset[1]), (160, 160, 160), 1)
        previous = None
        for _, point, status in self.path:
            if point is not None and previous is not None:
                cv2.line(screen, pixel(previous), pixel(point), COLORS[status], 3)
            previous = point
        point = self.path[-1][1] if self.path else None
        color = COLORS[self.status]
        if point is not None:
            cv2.circle(screen, pixel(point), 14, color, -1 if self.status in (OK, NEAR_EDGE) else 3)
        if self.status in MISSING:
            cv2.rectangle(screen, (0, 0), (width - 1, height - 1), color, 12)
        text = MESSAGES[self.status]
        if self.counted:
            text += f'   |   lost so far: {100 * self.missing / self.counted:.1f}%'
        cv2.rectangle(screen, (0, height - 50), (width, height), (0, 0, 0), -1)
        cv2.putText(screen, text, (20, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
