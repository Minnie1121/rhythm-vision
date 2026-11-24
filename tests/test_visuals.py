import numpy as np
import pytest

from replay import motion_frames, wrist_missing_share
from synthetic import generate
from test_tracker import image_take, pose_with
from tracker import MotionFrameBuilder
from events import MotionFrame
from tracker import conductor_view
from visuals import NEAR_EDGE, NO_HAND, NO_WRIST, OK, OUTSIDE, WristOverlay, WristTrail, preview_point, wrist_status


def status_of(landmarks):
    builder = MotionFrameBuilder()
    return wrist_status(builder.update(0.0, landmarks), landmarks)[0]


def test_wrist_status_says_why_the_wrist_is_missing():
    assert status_of(pose_with(right=(0.5, 0.5))) == OK
    assert status_of(pose_with(right=(0.5, 0.98))) == NEAR_EDGE
    assert status_of(pose_with(right=(0.5, 0.5), hands=False)) == NO_HAND
    assert status_of(pose_with(right=(0.5, 0.5), visibility=0.1)) == NO_WRIST


def test_wrist_outside_the_image_is_reported():
    """The hand model saw the hand inside the image a moment ago; the stroke then leaves the frame."""
    builder = MotionFrameBuilder()
    builder.update(0.0, pose_with(right=(0.5, 0.9)))
    landmarks = pose_with(right=(0.5, 1.1))
    assert wrist_status(builder.update(0.1, landmarks), landmarks)[0] == OUTSIDE


def test_live_share_matches_the_check_after_the_take():
    samples = image_take(generate('3/4', 90, bars=4, seed=1), left_handed=False)
    for i in range(40, 60):     # the hand model loses the hand for a while, then the stroke leaves the image
        samples[i][1]['right_hand'] = None
    for i in range(100, 110):
        samples[i][1]['pose'][16][1] = 1.2
    meta = {'beats': [samples[5][0], samples[-5][0]]}
    overlay = WristOverlay()
    for t, landmarks in samples:
        overlay.update(t, landmarks, counting=meta['beats'][0] <= t <= meta['beats'][-1])
    want = wrist_missing_share(meta, motion_frames(samples))
    assert want > 0
    assert overlay.missing / overlay.counted == pytest.approx(want)


def test_draw_on_a_preview():
    overlay = WristOverlay()
    for i, landmarks in enumerate([pose_with(right=(0.3, 0.5)), pose_with(right=(0.4, 0.5)), pose_with()]):
        overlay.update(0.1 * i, landmarks, counting=True)
    screen = np.zeros((480, 640, 3), np.uint8)
    overlay.draw(screen)
    assert screen.any()


@pytest.mark.parametrize('side', ['left', 'right'])
def test_trail_dot_sits_on_the_wrist_in_the_mirrored_preview(side):
    """A wrist at image (0.2, 0.3) shows at (0.8, 0.3) in the mirrored preview, for either conducting hand."""
    wrist = conductor_view(0.2, 0.3, left_handed=side == 'left')
    assert preview_point(MotionFrame(t=0.0, wrist=wrist, head=None, side=side)) == pytest.approx((0.8, 0.3))
    assert preview_point(MotionFrame(t=0.0, wrist=None, head=None, side=side)) is None


def test_trail_keeps_one_second_and_draws_on_a_preview():
    trail = WristTrail()
    for i, t in enumerate(np.arange(0, 3, 1 / 30)):
        wrist = None if 40 <= i < 45 else (0.5 + 0.2 * np.sin(t), 0.5)
        trail.update(MotionFrame(t=float(t), wrist=wrist, head=None, side='right'))
    assert trail.path[-1][0] - trail.path[0][0] <= 1.0
    screen = np.zeros((480, 640, 3), np.uint8)
    trail.draw(screen)
    assert screen.any()
