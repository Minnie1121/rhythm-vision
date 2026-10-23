"""Track hands, pose, and face with MediaPipe Holistic; run directly for a local webcam preview."""

from pathlib import Path
from time import monotonic_ns

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = Path(__file__).resolve().parents[1] / 'data/models/holistic_landmarker.task'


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
