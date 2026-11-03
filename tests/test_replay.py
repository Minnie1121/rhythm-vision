import numpy as np
import pytest

from record import SAMPLE_RATE, click_track
from events import MotionFrame
from replay import load_session, motion_frames, save_session, wrist_missing_share
from tracker import MotionFrameBuilder
from test_tracker import image_take
from synthetic import generate


def test_recorded_session_replays_identically(tmp_path):
    """Phase 1 gate: landmarks saved during recording replay to the same MotionFrames as live."""
    samples = image_take(generate('3/4', 100, bars=4, jitter=0.003, seed=4), left_handed=False)
    samples[10][1]['left_hand'] = [[0.1 * i, 0.2, -0.01] for i in range(21)]
    builder = MotionFrameBuilder()
    live = [builder.update(t, lm) for t, lm in samples]

    meta = {'meter': '3/4', 'bpm': 100, 'beats': [1.0, 1.6]}
    save_session(tmp_path / 'take', meta, samples)
    loaded_meta, loaded = load_session(tmp_path / 'take')

    assert loaded_meta == meta
    assert loaded == [(t, lm) for t, lm in samples]
    assert motion_frames(loaded) == live


def test_click_track():
    audio, offsets, downbeat = click_track('6/8', 120, bars=2, count_in_bars=1)
    assert len(offsets) == 18 and np.allclose(np.diff(offsets), 0.5)
    assert list(downbeat[:7]) == [True] + [False] * 5 + [True]
    ms = SAMPLE_RATE // 1000
    for offset in offsets:
        start = int(round(offset * SAMPLE_RATE))
        assert np.all(audio[max(start - 10 * ms, 0):start] == 0)   # silent just before each click
        assert np.abs(audio[start:start + 2 * ms]).max() > 0.3        # and loud right at it


def test_wrist_missing_share_counts_lost_and_out_of_frame_wrists_while_conducting():
    """Only frames between the first and last click count; a wrist outside the image is a guess, so not seen."""
    meta = {'beats': [1.0, 2.0]}
    frames = [MotionFrame(t=0.5, wrist=None, head=None),             # before conducting: ignored
              MotionFrame(t=1.0, wrist=(0.5, 0.5), head=None),
              MotionFrame(t=1.4, wrist=None, head=None),
              MotionFrame(t=1.6, wrist=(0.5, -0.1), head=None),      # below the image
              MotionFrame(t=2.0, wrist=(0.2, 0.9), head=None)]
    assert wrist_missing_share(meta, frames) == 0.5
