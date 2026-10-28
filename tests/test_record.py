import threading
import time

import numpy as np

from record import LatestFrame


class FakeCamera:
    """Delivers numbered frames at 30 fps, like a webcam."""

    def __init__(self, frames=60):
        self.n, self.frames = 0, frames

    def read(self):
        time.sleep(1 / 30)
        self.n += 1
        return self.n <= self.frames, np.full((2, 2), self.n)


def test_slow_reader_gets_the_newest_frame_not_a_stale_one():
    reader = LatestFrame(FakeCamera())
    seen, got = 0, []
    try:
        for _ in range(5):
            seen, t, frame = reader.next(seen)
            got.append((seen, frame[0, 0]))
            time.sleep(0.1)  # tracking slower than the camera
            assert reader.count - seen >= 2  # frames arrived meanwhile and will be skipped
    finally:
        reader.stop()
    assert all(n == value for n, value in got)
    assert all(b - a >= 2 for (a, _), (b, _) in zip(got, got[1:]))


def test_camera_failure_is_reported():
    reader = LatestFrame(FakeCamera(frames=1))
    reader.next(0)
    time.sleep(0.2)
    try:
        reader.next(reader.count)
        raise AssertionError('expected an error')
    except RuntimeError as error:
        assert 'webcam' in str(error)
    finally:
        reader.stop()
