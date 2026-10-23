"""Track hands, pose, and face with MediaPipe Holistic; run directly for a local webcam preview."""

import math
from collections import deque
from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from config import HAND_PICK_MARGIN, HAND_PICK_WINDOW, MIN_VISIBILITY
from events import MotionFrame


MODEL_PATH = Path(__file__).resolve().parents[1] / 'data/models/holistic_landmarker.task'

# Pose landmark indices; MediaPipe names them from the person's own point of view
POSE_NOSE, POSE_LEFT_WRIST, POSE_RIGHT_WRIST = 0, 15, 16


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

    def __init__(self, window=HAND_PICK_WINDOW, margin=HAND_PICK_MARGIN):
        self.window, self.margin = window, margin
        self.side = 'right'
        self.history = deque()  # (t, left wrist or None, right wrist or None)

    def _path_length(self, index):
        total, prev = 0.0, None
        for _, *wrists in self.history:
            point = wrists[index]
            if point is not None and prev is not None:
                total += math.dist(point, prev)
            prev = point
        return total

    def _pick_side(self, t, left, right):
        self.history.append((t, left, right))
        while self.history and self.history[0][0] < t - self.window:
            self.history.popleft()
        moved = {'left': self._path_length(0), 'right': self._path_length(1)}
        visible = {'left': left is not None, 'right': right is not None}
        other = 'left' if self.side == 'right' else 'right'
        if (visible[other] and not visible[self.side]) or moved[other] > self.margin * moved[self.side]:
            self.side = other
        return self.side

    def update(self, t, landmarks):
        pose = landmarks['pose']

        def visible(index):
            if pose is None or pose[index][3] < MIN_VISIBILITY:
                return None
            return pose[index][0], pose[index][1]

        left, right = visible(POSE_LEFT_WRIST), visible(POSE_RIGHT_WRIST)
        side = self._pick_side(t, left, right)
        wrist = left if side == 'left' else right
        nose = visible(POSE_NOSE)
        left_handed = side == 'left'
        return MotionFrame(
            t=t,
            wrist=conductor_view(*wrist, left_handed) if wrist else None,
            head=conductor_view(*nose, left_handed) if nose else None,
            hands={label: landmarks[f'{label}_hand'] for label in ('left', 'right') if landmarks[f'{label}_hand']},
        )


class HolisticTracker:
    def __init__(self, model_path=MODEL_PATH):
        options = vision.HolisticLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
        )
        self.landmarker = vision.HolisticLandmarker.create_from_options(options)

    def process(self, frame, timestamp_ms):
        """Return landmarks for a BGR frame; timestamps must strictly increase."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        return self.landmarker.detect_for_video(image, timestamp_ms)

    def close(self):
        self.landmarker.close()


def main():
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
