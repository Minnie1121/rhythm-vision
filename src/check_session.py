"""Check a recorded session: replay it, and report the share of conducting frames that miss the wrist.

Example: python src/check_session.py data/gestures/<take>
"""

import sys
import tempfile

from replay import load_session, motion_frames, save_session


def main():
    meta, samples = load_session(sys.argv[1])
    frames = motion_frames(samples)

    with tempfile.TemporaryDirectory() as tmp:
        save_session(tmp, meta, samples)
        meta2, samples2 = load_session(tmp)
    identical = samples == samples2 and motion_frames(samples2) == frames

    start, end = meta['beats'][0], meta['beats'][-1]
    conducting = [f for f in frames if start <= f.t <= end]
    missed = sum(f.wrist is None for f in conducting)
    pct = 100 * missed / len(conducting)

    print(f'frames: {len(frames)} total, {len(conducting)} while conducting')
    print(f'measured fps: {meta["measured_fps"]:.1f} (camera {meta["camera_fps"]:.1f})')
    print(f'replay identical: {identical}')
    print(f'wrist missing: {missed}/{len(conducting)} = {pct:.1f}%  ->  {"PASS" if pct < 5 and identical else "FAIL"}')


if __name__ == '__main__':
    main()
