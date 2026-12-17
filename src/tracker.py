"""Track hands, pose, and face with MediaPipe Holistic; run directly for a local webcam preview."""

import math
from collections import deque
from pathlib import Path
from time import monotonic_ns

from config import (HAND_DUPLICATE, HAND_ON_WRIST, HAND_PICK_MARGIN, HAND_PICK_MIN_MOVE, HAND_PICK_WINDOW, HAND_SEEN,
                    MIN_VISIBILITY)
from events import MotionFrame


MODEL_PATH = Path(__file__).resolve().parents[1] / 'data/models/holistic_landmarker.task'

# Pose landmark indices; MediaPipe names them from the person's own point of view
POSE_NOSE, POSE_LEFT_WRIST, POSE_RIGHT_WRIST = 0, 15, 16
POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER = 11, 12
POSE_LEFT_ELBOW, POSE_RIGHT_ELBOW = 13, 14


def landmarks_dict(result):
    """Plain, JSON-ready landmarks from a Holistic result: what recordings store and replay reads back."""
    def points(landmarks, with_visibility=False):
        if not landmarks:
            return None
        if with_visibility:
            return [[p.x, p.y, p.z, p.visibility if p.visibility is not None else 1.0] for p in landmarks]
        return [[p.x, p.y, p.z] for p in landmarks]
    return {
        'pose': points(result.pose_landmarks, with_visibility=True),
        'left_hand': points(result.left_hand_landmarks),
        'right_hand': points(result.right_hand_landmarks),
    }


def conductor_view(x, y, left_handed=False):
    """Camera image coords (x right, y down, as the camera sees) -> conductor's view (x to their right, y up).

    The camera faces the conductor, so their right is the image's left. Left-handed conductors are mirrored
    once more so every meter pattern has the same shape for either hand.
    """
    return (x if left_handed else 1 - x), 1 - y


class MotionFrameBuilder:
    """Turn landmark dicts into MotionFrames, choosing the conducting hand from recent movement.

    The same builder runs live and on replayed recordings, so both give identical frames.
    """

    def __init__(self, window=HAND_PICK_WINDOW, margin=HAND_PICK_MARGIN, min_move=HAND_PICK_MIN_MOVE):
        self.window, self.margin, self.min_move = window, margin, min_move
        self.side = 'right'
        self.keep_off = None        # a hand never to become the conducting hand: the one busy with the volume, or while
                                    # the music plays, the free hand
        self.history = deque()  # (t, left wrist or None, right wrist or None)
        self.hand_seen = {'left': None, 'right': None}  # last time the hand model saw a hand on each pose wrist

    def _path_length(self, index):
        """Path of one wrist over the window; a jump across missing frames (e.g. back into view) does not count."""
        total, prev = 0.0, None
        for _, *wrists in self.history:
            point = wrists[index]
            if point is not None and prev is not None:
                total += math.dist(point, prev)
            prev = point
        return total

    def _drop_duplicate(self, left, right):
        """When the conducting hand crosses the body, MediaPipe can put the other wrist on top of it: the other
        wrist is then the same hand, and counts as missing."""
        if left is not None and right is not None and math.dist(left, right) < HAND_DUPLICATE:
            return (left, None) if self.side == 'left' else (None, right)
        return left, right

    def _pick_side(self, t, left, right):
        self.history.append((t, *self._drop_duplicate(left, right)))
        while self.history and self.history[0][0] < t - self.window:
            self.history.popleft()
        moved = {'left': self._path_length(0), 'right': self._path_length(1)}
        other = 'left' if self.side == 'right' else 'right'
        if self.keep_off is not None:
            self.side = 'left' if self.keep_off == 'right' else 'right'
            return self.side
        # Only clear movement switches hands: a conducting hand that drops out for a moment keeps its place (the frame
        # is missing instead), and a resting hand's jitter is too small to take over
        # The current hand not seen at all for a whole window (or never, as at the start) gives way to a visible one
        index = {'left': 0, 'right': 1}
        unseen = all(wrists[index[self.side]] is None for _, *wrists in self.history)
        seen_other = (left, right)[index[other]] is not None
        if moved[other] > max(self.margin * moved[self.side], self.min_move) or (unseen and seen_other):
            self.side = other
        return self.side

    def update(self, t, landmarks):
        pose = landmarks['pose']

        def visible(index):
            if pose is None or pose[index][3] < MIN_VISIBILITY:
                return None
            return pose[index][0], pose[index][1]

        def in_image(point):
            return point if point is not None and 0 <= point[0] <= 1 and 0 <= point[1] <= 1 else None

        left, right = visible(POSE_LEFT_WRIST), visible(POSE_RIGHT_WRIST)
        # Outside the image MediaPipe only guesses where a wrist is. A resting hand below the frame jumps around and
        # would look like the moving hand, so guesses play no part in picking the hand; for the conducting hand the
        # guess still follows the bottom of its stroke, so it is kept as its position.
        side = self._pick_side(t, in_image(left), in_image(right))
        # The pose model places a wrist even when the hand is out of view or hidden, following the body; only a hand
        # the hand model saw recently makes it the conducting wrist. (MediaPipe's hand labels do not reliably match
        # the pose sides, so any hand on the wrist counts.)
        hands = [landmarks[k][0] for k in ('left_hand', 'right_hand') if landmarks.get(k)]
        for label, point in (('left', left), ('right', right)):
            if point is not None and any(math.dist(h[:2], point) < HAND_ON_WRIST for h in hands):
                self.hand_seen[label] = t
        wrist = left if side == 'left' else right
        if self.hand_seen[side] is None or t - self.hand_seen[side] > HAND_SEEN:
            wrist = None
        nose = visible(POSE_NOSE)
        shoulder = visible(POSE_LEFT_SHOULDER if side == 'left' else POSE_RIGHT_SHOULDER)
        left_handed = side == 'left'
        forearms = {}
        for label, elbow, wrist_index in (('left', POSE_LEFT_ELBOW, POSE_LEFT_WRIST),
                                          ('right', POSE_RIGHT_ELBOW, POSE_RIGHT_WRIST)):
            ends = visible(elbow), visible(wrist_index)
            if None not in ends:    # conductor view, no left-handed flip: crossing and "above" do not depend on it
                forearms[label] = tuple(conductor_view(*p) for p in ends)
        return MotionFrame(
            t=t,
            wrist=conductor_view(*wrist, left_handed) if wrist else None,
            head=conductor_view(*nose, left_handed) if nose else None,
            hands={label: landmarks[f'{label}_hand'] for label in ('left', 'right') if landmarks[f'{label}_hand']},
            shoulder=conductor_view(*shoulder, left_handed) if shoulder else None,
            side=side,
            forearms=forearms,
            wrists={label: p for label, p in (('left', in_image(left)), ('right', in_image(right))) if p is not None},
        )


class HolisticTracker:
    # MediaPipe and OpenCV are imported here, not at the top, so MotionFrameBuilder also runs without them (the web
    # version tracks in JavaScript and runs the rest of the app in the browser's Python)
    def __init__(self, model_path=MODEL_PATH):
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        options = vision.HolisticLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
        )
        self.landmarker = vision.HolisticLandmarker.create_from_options(options)

    def process(self, frame, timestamp_ms):
        """Return landmarks for a BGR frame; timestamps must strictly increase."""
        import cv2
        import mediapipe as mp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self.landmarker.detect_for_video(image, timestamp_ms)

    def close(self):
        self.landmarker.close()


def main():
    import cv2
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f'Download the Holistic Landmarker model to {MODEL_PATH}')

    tracker = HolisticTracker()
    camera = cv2.VideoCapture(0)
    last_timestamp = -1
    try:
        if not camera.isOpened():
            raise RuntimeError('Cannot open webcam. Check camera permissions.')
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError('Cannot read a webcam frame.')
            timestamp_ms = max(monotonic_ns() // 1_000_000, last_timestamp + 1)
            last_timestamp = timestamp_ms
            result = tracker.process(frame, timestamp_ms)
            height, width = frame.shape[:2]
            groups = (
                (result.face_landmarks, (160, 160, 160), 1, False),
                (result.pose_landmarks, (255, 0, 0), 4, False),
                (result.left_hand_landmarks, (0, 255, 0), 3, True),
                (result.right_hand_landmarks, (0, 255, 255), 3, True),
            )
            for landmarks, color, radius, is_hand in groups:
                for index, point in enumerate(landmarks):
                    pixel = (int(point.x * width), int(point.y * height))
                    wrist = is_hand and index == 0
                    cv2.circle(frame, pixel, 7 if wrist else radius,
                               (0, 0, 255) if wrist else color, -1)
            cv2.imshow('Rhythm Vision - press q to quit', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
