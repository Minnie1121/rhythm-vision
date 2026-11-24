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
