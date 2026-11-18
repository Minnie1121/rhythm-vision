import numpy as np
import pytest

from synthetic import generate
from tracker import POSE_LEFT_WRIST, POSE_NOSE, POSE_RIGHT_WRIST, MotionFrameBuilder, conductor_view


def pose_with(left=None, right=None, visibility=0.9, hands=True):
    """A 33-point pose in image coords with only the nose and given wrists filled in. With `hands`, the hand model
    also sees each given wrist that is inside the image (only its wrist point is filled in)."""
    pose = [[0.5, 0.5, 0.0, 0.0] for _ in range(33)]
    pose[POSE_NOSE] = [0.5, 0.2, 0.0, 0.99]
    seen = {}
    for label, wrist, index in (('left', left, POSE_LEFT_WRIST), ('right', right, POSE_RIGHT_WRIST)):
        if wrist is not None:
            pose[index] = [*wrist, 0.0, visibility]
            if hands and 0 <= wrist[0] <= 1 and 0 <= wrist[1] <= 1:
                seen[label] = [[*wrist, 0.0]] * 21
    return {'pose': pose, 'left_hand': seen.get('left'), 'right_hand': seen.get('right')}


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


def test_guessed_wrist_outside_the_image_is_kept_for_the_conducting_hand():
    """The bottom of a stroke can leave the frame; MediaPipe's guess still follows it, so it is kept."""
    builder = MotionFrameBuilder()
    builder.update(0.0, pose_with(right=(0.4, 0.9)))                     # the hand model sees the hand ...
    frame = builder.update(0.3, pose_with(right=(0.4, 1.2)))             # ... then it dips below the frame
    assert frame.wrist == pytest.approx(conductor_view(0.4, 1.2))


def test_wrist_the_hand_model_has_not_seen_is_ignored():
    """The pose model places a wrist that follows the body even when the hand is out of view or hidden; without a
    hand-model sighting in the last HAND_SEEN s it is not the conducting wrist, so it makes no beats."""
    from config import HAND_SEEN
    from rhythm import detect_beats
    take = generate('4/4', 90, bars=4)
    builder = MotionFrameBuilder()
    unseen = [builder.update(t, {**lm, 'left_hand': None, 'right_hand': None}) for t, lm in image_take(take, False)]
    assert all(f.wrist is None for f in unseen) and detect_beats(unseen) == []
    # Seen once, the wrist counts for HAND_SEEN s even if the hand model loses it (it does, near fast beats)
    builder = MotionFrameBuilder()
    builder.update(0.0, pose_with(right=(0.4, 0.5)))
    assert builder.update(0.9 * HAND_SEEN, pose_with(right=(0.4, 0.6), hands=False)).wrist is not None
    assert builder.update(1.1 * HAND_SEEN, pose_with(right=(0.4, 0.6), hands=False)).wrist is None


def test_resting_hand_below_the_frame_does_not_take_over():
    """The resting hand's guessed position jumps around below the frame, and its wrist briefly lands on the
    conducting hand when that hand crosses the body: neither may switch the tracker to the resting hand."""
    builder = MotionFrameBuilder()
    rng = np.random.default_rng(0)
    sides = []
    for ti in np.arange(0, 6, 1 / 30):
        right = (0.4 + 0.15 * np.sin(2 * np.pi * 1.5 * ti), 0.6 + 0.1 * np.cos(2 * np.pi * 3 * ti))
        left = (0.75 + rng.normal(0, 0.05), 1.25 + rng.normal(0, 0.1))     # guessed, below the frame
        if int(ti * 2) % 4 == 3:                                            # now and then: on top of the right wrist
            left = (right[0] + 0.03, right[1] + 0.03)
        builder.update(ti, pose_with(left, right))
        sides.append(builder.side)
    assert set(sides) == {'right'}



def test_hand_busy_with_the_volume_never_becomes_the_conducting_hand():
    from tracker import MotionFrameBuilder
    pose = [[0.5, 0.5, 0.0, 1.0] for _ in range(33)]

    def landmarks(t):
        p = [row[:] for row in pose]
        p[15] = [0.7 + 0.2 * np.sin(6 * t), 0.5, 0.0, 1.0]     # left wrist moving a lot
        p[16] = [0.3, 0.5, 0.0, 1.0]                            # right wrist still
        return {'pose': p, 'left_hand': None, 'right_hand': None}

    builder = MotionFrameBuilder()
    builder.keep_off = 'left'
    sides = []
    for t in np.arange(0, 2, 1 / 30):
        builder.update(t, landmarks(t))
        sides.append(builder.side)
    assert set(sides) == {'right'}
    builder.keep_off = None
    for t in np.arange(2, 3, 1 / 30):
        builder.update(t, landmarks(t))
    assert builder.side == 'left'                               # let go: the moving hand conducts again
