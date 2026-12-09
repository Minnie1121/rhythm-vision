import numpy as np

from events import MotionFrame
from gestures import PalmGesture, PieceSwipe, is_fist, is_open_palm, is_v_sign

SHOULDER = (0.5, 0.5)       # conductor view, y up


def hand(x=0.3, y=0.4, open_=True, spread=True):
    """21 image-space landmarks of a hand pointing up. Open: straight fingers fanned out (or side by side with
    `spread=False`) and the thumb out; closed: each fingertip folded back below its middle joint."""
    points = [[x, y, 0.0]] * 21
    angles = (-24, -8, 8, 24) if spread else (-3, -1, 1, 3)
    for k, (dx, a) in enumerate(zip((-0.03, -0.01, 0.01, 0.03), angles)):
        base = (x + dx, y - 0.06)
        ux, uy = np.sin(np.radians(a)), -np.cos(np.radians(a))
        for joint, length in zip(range(5 + 4 * k, 9 + 4 * k), (0.0, 0.03, 0.05, 0.07)):
            points[joint] = [base[0] + ux * length, base[1] + uy * length, 0.0]
        if not open_:
            points[8 + 4 * k] = [base[0], base[1] + 0.01, 0.0]
    thumb = -70 if spread else -20
    for joint, length in zip((1, 2, 3, 4), (0.01, 0.02, 0.035, 0.05)):
        points[joint] = [x - 0.02 + np.sin(np.radians(thumb)) * length, y - 0.02 - np.cos(np.radians(thumb)) * length, 0.0]
    return points


def frames(seconds, t0=0.0, side='left', **kw):
    return [MotionFrame(t=t0 + t, wrist=(0.5, 0.5), head=None, hands={side: hand(**kw)}, shoulder=SHOULDER)
            for t in np.arange(0, seconds, 1 / 30)]


def fired(gesture, seq):
    return [f.t for f in seq if gesture.update(f)]


def test_open_and_closed_hands():
    assert is_open_palm(hand())
    assert not is_open_palm(hand(open_=False))
    assert not is_open_palm(hand(spread=False))                 # straight fingers side by side are not enough
    together = hand()
    index = np.subtract(together[8][:2], together[5][:2])      # spread fingers, thumb held along the index
    together[4] = [*(np.add(together[2][:2], 0.6 * index)), 0.0]
    assert not is_open_palm(together)


def test_palm_fires_once_per_hold_after_being_held_still():
    gesture = PalmGesture()
    assert not fired(gesture, frames(0.3))                      # not held long enough
    times = fired(PalmGesture(), frames(3.0))
    assert len(times) == 1 and 0.3 < times[0] < 0.5             # a long hold is one command
    assert not fired(PalmGesture(), frames(1.0, open_=False))   # a fist
    assert not fired(PalmGesture(), frames(1.0, spread=False))  # fingers together
    assert not fired(PalmGesture(), frames(1.0, y=0.9))         # hand low, far below the shoulder


def test_palm_fires_again_after_it_was_lowered():
    gesture = PalmGesture()
    seq = frames(1.5) + [MotionFrame(t=1.5 + t, wrist=None, head=None, shoulder=SHOULDER)
                         for t in np.arange(0, 0.5, 1 / 30)] + frames(1.0, t0=2.0, side='right')
    assert len(fired(gesture, seq)) == 2


def test_moving_palm_does_not_fire():
    seq = [MotionFrame(t=t, wrist=None, head=None, shoulder=SHOULDER, hands={'left': hand(x=0.3 + 0.2 * np.sin(8 * t))})
           for t in np.arange(0, 2, 1 / 30)]
    assert not fired(PalmGesture(), seq)


def arms(t, crossed=True, left_up=True):
    """Forearms in conductor view (y up): crossed in an X in front of the chest, or held apart."""
    if crossed:
        left = ((0.4, 0.4), (0.62, 0.62))
        right = ((0.6, 0.4), (0.38, 0.62))
    else:
        left, right = ((0.3, 0.4), (0.3, 0.6)), ((0.7, 0.4), (0.7, 0.6))
    if not left_up:
        left = ((0.4, 0.4), (0.62, 0.18))      # hanging down across the body
    return MotionFrame(t=t, wrist=None, head=None, shoulder=SHOULDER, forearms={'left': left, 'right': right})


def test_crossed_forearms_fire_once_per_crossing():
    from gestures import CrossedArms
    gesture = CrossedArms()
    times = [t for t in np.arange(0, 2, 1 / 30) if gesture.update(arms(t))]
    assert len(times) == 1 and 0.45 < times[0] < 0.6
    assert not any(CrossedArms().update(arms(t, crossed=False)) for t in np.arange(0, 2, 1 / 30))
    assert not any(CrossedArms().update(arms(t, left_up=False)) for t in np.arange(0, 2, 1 / 30))
    gesture = CrossedArms()
    seq = [arms(t) for t in np.arange(0, 1, 1 / 30)] + [arms(1 + t, crossed=False) for t in np.arange(0, 0.3, 1 / 30)] \
        + [arms(1.3 + t) for t in np.arange(0, 1, 1 / 30)]
    assert sum(gesture.update(f) for f in seq) == 2


def flat_hand(x=0.3, y=0.5, together=True):
    """A flat hand pointing sideways (to the image's left): straight fingers side by side, or fanned out."""
    points = [[x, y, 0.0]] * 21
    angles = (-3, -1, 1, 3) if together else (-24, -8, 8, 24)
    for k, (dy, a) in enumerate(zip((-0.03, -0.01, 0.01, 0.03), angles)):
        base = (x - 0.06, y + dy)
        ux, uy = -np.cos(np.radians(a)), np.sin(np.radians(a))
        for joint, length in zip(range(5 + 4 * k, 9 + 4 * k), (0.0, 0.03, 0.05, 0.07)):
            points[joint] = [base[0] + ux * length, base[1] + uy * length, 0.0]
    for joint, length in zip((1, 2, 3, 4), (0.01, 0.02, 0.035, 0.05)):
        points[joint] = [x - 0.02 - 0.5 * length, y - 0.03 - length, 0.0]
    return points


def fist(x=0.3, y=0.5):
    """A closed hand: every fingertip folded back toward the palm."""
    return hand(x=x, y=y, open_=False)


def test_fist_is_a_closed_hand_only():
    from gestures import is_fist
    assert is_fist(fist())
    assert not is_fist(hand())                                  # the open palm
    assert not is_fist(flat_hand())                             # straight fingers side by side
    almost = fist()
    almost[8] = hand()[8]                                       # one finger misread as straight: still a fist
    assert is_fist(almost)
    assert not is_open_palm(fist())                             # the volume never pauses the music


def fader_run(fader, volume, t0, seconds, x, side='right', shape=fist):
    """Feed a hand of `shape` at image x (None: out of the frame); return the volume and the end time."""
    for t in np.arange(t0, t0 + seconds, 1 / 30):
        hands = {side: shape(x=x)} if x is not None else {}
        new = fader.update(MotionFrame(t=t, wrist=None, head=None, shoulder=SHOULDER, hands=hands), volume)
        volume = new if new is not None else volume
    return volume, t0 + seconds


def test_fist_slides_the_volume_and_lets_go_when_opened():
    from config import FADER_MAX, FADER_SPAN
    from gestures import VolumeFader
    fader = VolumeFader()
    volume, t = fader_run(fader, 0.8, 0, 0.5, 0.5)              # held still: grabbed at 0.8
    assert fader.engaged and fader.side == 'right' and volume == 0.8
    # The camera faces the person: their right is the image's left, so a smaller x is louder
    volume, t = fader_run(fader, volume, t, 0.5, 0.5 - FADER_SPAN / 4)
    assert abs(volume - (0.8 + FADER_MAX / 4)) < 1e-6
    volume, t = fader_run(fader, volume, t, 0.5, 0.5 + FADER_SPAN / 4)   # to their left: softer
    assert abs(volume - (0.8 - FADER_MAX / 4)) < 1e-6
    volume, t = fader_run(fader, volume, t, 0.5, 0.95)          # far left: silent, not below
    assert volume == 0.0
    level = volume
    volume, t = fader_run(fader, volume, t, 0.8, 0.5, shape=hand)   # opened: lets go, the volume stays
    assert not fader.engaged and volume == level
    volume, t = fader_run(fader, 0.5, t, 0.5, None)             # out of the frame: nothing grabs
    assert not fader.engaged and volume == 0.5


def test_moving_fist_does_not_grab_the_volume_and_the_conducting_hand_never_does():
    from gestures import VolumeFader
    fader = VolumeFader()
    for t in np.arange(0, 2, 1 / 30):
        fader.update(MotionFrame(t=t, wrist=None, head=None, shoulder=SHOULDER,
                                 hands={'left': fist(x=0.5 + 0.2 * np.sin(8 * t))}), 1.0)
    assert not fader.engaged
    fader = VolumeFader()
    fader_run(fader, 1.0, 0, 1.0, 0.5, side='left')
    assert fader.engaged
    fader = VolumeFader()
    for t in np.arange(0, 1, 1 / 30):
        fader.update(MotionFrame(t=t, wrist=None, head=None, shoulder=SHOULDER, hands={'left': fist()}), 1.0,
                     exclude='left')
    assert not fader.engaged


def v_hand(x=0.3, y=0.4, together=False):
    """A V sign: index and middle fingers straight (apart, or side by side), ring and little fingers folded."""
    points = hand(x, y, spread=not together)
    for k in (2, 3):
        points[8 + 4 * k] = [points[5 + 4 * k][0], points[5 + 4 * k][1] + 0.01, 0.0]
    return points


def test_v_sign():
    assert is_v_sign(v_hand())
    assert not is_fist(v_hand())                                # two fingers up is not a fist
    assert not is_v_sign(hand()) and not is_v_sign(hand(open_=False))
    assert not is_v_sign(v_hand(together=True))                 # fingers side by side


def test_v_swipes_step_once_each_way_and_a_still_v_is_held():
    def seq(t0, seconds, x0, x1, side='left'):
        return [MotionFrame(t=t0 + t, wrist=None, head=None, shoulder=SHOULDER,
                            hands={side: v_hand(x=x0 + (x1 - x0) * t / seconds)}) for t in np.arange(0, seconds, 1 / 30)]
    swipe = PieceSwipe()
    steps = [swipe.update(f)[0] for f in seq(0, 0.2, 0.5, 0.3)]           # to the person's right (image left)
    assert [s for s in steps if s] == [1]
    steps = [swipe.update(f)[0] for f in seq(0.2, 1.5, 0.3, 0.5)]         # back slowly
    assert not any(steps)
    steps = [swipe.update(f)[0] for f in seq(1.7, 0.2, 0.5, 0.7)]         # to their left
    assert [s for s in steps if s] == [-1]
    still = [swipe.update(f)[1] for f in seq(3.0, 1.5, 0.5, 0.5)]
    assert still.index(True) >= 29 and sum(still) == 1                    # held still for a second: once
    assert not any(PieceSwipe().update(f, exclude='left')[0] for f in seq(5.0, 0.2, 0.5, 0.3))   # conducting hand
    moving = [MotionFrame(t=t, wrist=None, head=None, shoulder=SHOULDER, hands={'left': hand(x=0.5 - t)})
              for t in np.arange(0, 0.3, 1 / 30)]
    assert not any(PieceSwipe().update(f)[0] for f in moving)             # an open hand moving is not a swipe


def test_swipe_follows_the_pose_wrist_when_the_fingers_blur():
    swipe, steps = PieceSwipe(), []
    for i, t in enumerate(np.arange(0, 0.3, 1 / 30)):
        x = 0.5 - t
        hands = {'left': v_hand(x=x)} if i < 3 else {}                      # V seen at the start only
        steps.append(swipe.update(MotionFrame(t=t, wrist=None, head=None, hands=hands, wrists={'right': (x, 0.4)}))[0])
    assert [s for s in steps if s] == [1]



def test_one_v_shaped_frame_is_not_a_swipe():
    swipe = PieceSwipe()
    seq = [MotionFrame(t=t, wrist=None, head=None, shoulder=SHOULDER,
                       hands={'left': v_hand(x=0.5 - t) if i == 0 else hand(x=0.5 - t)})
           for i, t in enumerate(np.arange(0, 0.4, 1 / 30))]
    assert not any(swipe.update(f)[0] for f in seq)
