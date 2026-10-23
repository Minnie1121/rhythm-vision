import numpy as np
import pytest

from synthetic import generate
from tracker import POSE_LEFT_WRIST, POSE_NOSE, POSE_RIGHT_WRIST, MotionFrameBuilder, conductor_view


def pose_with(left=None, right=None, visibility=0.9):
    """A 33-point pose in image coords with only the nose and given wrists filled in."""
    pose = [[0.5, 0.5, 0.0, 0.0] for _ in range(33)]
    pose[POSE_NOSE] = [0.5, 0.2, 0.0, 0.99]
    if left is not None:
        pose[POSE_LEFT_WRIST] = [*left, 0.0, visibility]
    if right is not None:
        pose[POSE_RIGHT_WRIST] = [*right, 0.0, visibility]
    return {'pose': pose, 'left_hand': None, 'right_hand': None}


def test_conductor_view_mirrors_camera():
    # The conductor's right hand appears on the image's left; image y grows downward
    assert conductor_view(0.2, 0.3) == pytest.approx((0.8, 0.7))
    assert conductor_view(0.2, 0.3, left_handed=True) == pytest.approx((0.2, 0.7))


def test_picks_the_moving_hand_and_resists_flicker():
    builder = MotionFrameBuilder()
    t = np.arange(0, 3, 1 / 30)
    sides = []
    for i, ti in enumerate(t):
        left_moving = ti >= 1.5
        wobble = 0.1 * np.sin(2 * np.pi * 2 * ti)
        still, small = 0.3, 0.005 * np.sin(2 * np.pi * 5 * ti)
        left = (0.7, 0.5 + (wobble if left_moving else small))
        right = (still, 0.5 + (small if left_moving else wobble))
        builder.update(ti, pose_with(left, right))
        sides.append(builder.side)
    assert sides[20:45] == ['right'] * 25
    assert sides[-1] == 'left'
    switches = sum(a != b for a, b in zip(sides, sides[1:]))
    assert switches == 1


def test_low_visibility_wrist_is_missing():
    builder = MotionFrameBuilder()
    frame = builder.update(0.0, pose_with(right=(0.4, 0.4), visibility=0.2))
    assert frame.wrist is None and frame.head is not None


def image_take(take, left_handed):
    """Turn a synthetic conductor-view take into camera-image pose landmarks for one hand."""
    samples = []
    for f in take.frames:
        x, y = f.wrist
        if left_handed:   # a left-handed conductor mirrors the pattern: their own-view x is 1 - x
            image = (x, 1 - y)
        else:
            image = (1 - x, 1 - y)
        samples.append((f.t, pose_with(left=image) if left_handed else pose_with(right=image)))
    return samples


@pytest.mark.parametrize('left_handed', [False, True])
def test_pattern_shape_is_the_same_for_either_hand(left_handed):
    take = generate('4/4', 90, bars=2)
    builder = MotionFrameBuilder()
    frames = [builder.update(t, lm) for t, lm in image_take(take, left_handed)]
    got = np.array([f.wrist for f in frames])
    want = np.array([f.wrist for f in take.frames])
    assert np.allclose(got, want)
