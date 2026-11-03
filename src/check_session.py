"""Check a recorded session: replay it, and report the share of conducting frames that miss the wrist
(lost, or outside the camera image).

Example: python src/check_session.py data/gestures/<take>
"""

import sys
import tempfile

from replay import load_session, motion_frames, save_session, wrist_missing_share


def main():
    meta, samples = load_session(sys.argv[1])
    frames = motion_frames(samples)

    with tempfile.TemporaryDirectory() as tmp:
        save_session(tmp, meta, samples)
        meta2, samples2 = load_session(tmp)
    identical = samples == samples2 and motion_frames(samples2) == frames

    pct = 100 * wrist_missing_share(meta, frames)

    print(f'frames: {len(frames)}')
    print(f'measured fps: {meta["measured_fps"]:.1f} (camera {meta["camera_fps"]:.1f})')
    print(f'replay identical: {identical}')
    print(f'wrist missing or outside the image: {pct:.1f}%  ->  {"PASS" if pct < 5 and identical else "FAIL"}')


if __name__ == '__main__':
    main()
