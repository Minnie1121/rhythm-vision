"""Save and load recorded conducting sessions, and replay them as MotionFrames."""

import json
from pathlib import Path

from tracker import MotionFrameBuilder


def save_session(path, meta, samples):
    """Write `meta.json` and `landmarks.jsonl` (one {'t', 'landmarks'} per frame) into the session folder."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / 'meta.json').write_text(json.dumps(meta, indent=2))
    with open(path / 'landmarks.jsonl', 'w') as f:
        for t, landmarks in samples:
            f.write(json.dumps({'t': t, 'landmarks': landmarks}) + '\n')


def load_session(path):
    """Return (meta, [(t, landmarks), ...]) for a session folder."""
    path = Path(path)
    meta = json.loads((path / 'meta.json').read_text())
    with open(path / 'landmarks.jsonl') as f:
        samples = [(row['t'], row['landmarks']) for row in map(json.loads, f)]
    return meta, samples


def motion_frames(samples):
    """Rebuild MotionFrames with the same builder the live tracker uses."""
    builder = MotionFrameBuilder()
    return [builder.update(t, landmarks) for t, landmarks in samples]


def wrist_missing_share(meta, frames):
    """Share of the frames between the first and last click without a seen wrist: lost by the tracker, or outside the
    camera image (MediaPipe only guesses those)."""
    start, end = meta['beats'][0], meta['beats'][-1]
    conducting = [f for f in frames if start <= f.t <= end]
    unseen = [f.wrist is None or not (0 <= f.wrist[0] <= 1 and 0 <= f.wrist[1] <= 1) for f in conducting]
    return sum(unseen) / max(len(conducting), 1)
