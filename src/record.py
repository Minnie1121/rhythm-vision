"""Record a conducting session along to a click track: video, landmarks, and exact click times.

Example: python src/record.py --person ruby --meter 3/4 --bpm 90
"""

import argparse
from datetime import datetime
from time import monotonic

import cv2
import numpy as np
import sounddevice as sd

from config import BEATS_PER_BAR, GESTURES_DIR, METERS
from replay import save_session
from tracker import MODEL_PATH, HolisticTracker, landmarks_dict


SAMPLE_RATE = 48000


def click_track(meter, bpm, bars, count_in_bars=1, sr=SAMPLE_RATE):
    """Return (mono audio, click offsets in seconds, downbeat flags); the downbeat click is higher."""
    per_bar = BEATS_PER_BAR[meter]
    n = (count_in_bars + bars) * per_bar
    offsets = np.arange(n) * 60 / bpm
    downbeat = np.arange(n) % per_bar == 0
    audio = np.zeros(int((offsets[-1] + 1.0) * sr), dtype=np.float32)
    t = np.arange(int(0.03 * sr)) / sr
    for offset, accent in zip(offsets, downbeat):
        click = 0.6 * np.sin(2 * np.pi * (1500 if accent else 1000) * t) * np.exp(-t / 0.008)
        start = int(round(offset * sr))
        audio[start:start + len(click)] += click.astype(np.float32)
    return audio, offsets, downbeat


class ClickPlayer:
    """Play audio and report when its first sample reached the speakers, on the monotonic clock."""

    def __init__(self, audio, sr=SAMPLE_RATE):
        self.audio, self.pos, self.start_time = audio, 0, None
        self.stream = sd.OutputStream(samplerate=sr, channels=1, dtype='float32', callback=self._callback)

    def _callback(self, out, frames, time, status):
        if self.start_time is None:
            self.start_time = monotonic() + (time.outputBufferDacTime - time.currentTime)
        chunk = self.audio[self.pos:self.pos + frames]
        out[:len(chunk), 0] = chunk
        out[len(chunk):] = 0
        self.pos += frames

    @property
    def done(self):
        return self.pos >= len(self.audio)


def record(person, meter, bpm, bars, count_in_bars, camera_index, take):
    audio, offsets, downbeat = click_track(meter, bpm, bars, count_in_bars)
    name = take or f'{person}_{meter.replace("/", "-")}_{bpm}bpm_{datetime.now():%Y%m%d-%H%M%S}'
    folder = GESTURES_DIR / name

    tracker = HolisticTracker()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError('Cannot open webcam. Check camera permissions.')
    fps = camera.get(cv2.CAP_PROP_FPS) or 30
    folder.mkdir(parents=True, exist_ok=True)
    video = None
    samples, last_ms = [], -1
    player = ClickPlayer(audio)
    try:
        player.stream.start()
        while not player.done:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError('Cannot read a webcam frame.')
            t = monotonic()
            ms = max(int(t * 1000), last_ms + 1)
            last_ms = ms
            samples.append((t, landmarks_dict(tracker.process(frame, ms))))
            if video is None:
                height, width = frame.shape[:2]
                video = cv2.VideoWriter(str(folder / 'video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            video.write(frame)
            preview = cv2.flip(frame, 1)
            cv2.putText(preview, f'{meter} at {bpm} BPM - conduct after the count-in', (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow('Rhythm Vision recorder - press q to abort', preview)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                raise KeyboardInterrupt
    finally:
        player.stream.stop()
        player.stream.close()
        camera.release()
        tracker.close()
        if video is not None:
            video.release()
        cv2.destroyAllWindows()

    clicks = player.start_time + offsets
    n_count_in = count_in_bars * BEATS_PER_BAR[meter]
    meta = {
        'person': person, 'meter': meter, 'bpm': bpm, 'bars': bars, 'count_in_bars': count_in_bars,
        'created': datetime.now().isoformat(timespec='seconds'),
        'model': MODEL_PATH.name, 'camera_fps': fps,
        'measured_fps': (len(samples) - 1) / (samples[-1][0] - samples[0][0]),
        # Click times are when each click reached the speakers (monotonic clock, same as frame times).
        # Bluetooth output adds delay the audio driver does not report: record with wired or built-in speakers.
        'output_latency': player.stream.latency,
        'beats': clicks[n_count_in:].tolist(),
        'downbeats': clicks[n_count_in:][downbeat[n_count_in:]].tolist(),
        'count_in_beats': clicks[:n_count_in].tolist(),
    }
    save_session(folder, meta, samples)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--person', required=True)
    parser.add_argument('--meter', choices=METERS, required=True)
    parser.add_argument('--bpm', type=int, required=True, help='in 6/8, eighth notes per minute')
    parser.add_argument('--bars', type=int, default=8)
    parser.add_argument('--count-in', type=int, default=1, help='bars of clicks before conducting starts')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--take', help='folder name under data/gestures (default: person_meter_bpm_time)')
    args = parser.parse_args()
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f'Download the Holistic Landmarker model to {MODEL_PATH}')
    folder = record(args.person, args.meter, args.bpm, args.bars, args.count_in, args.camera, args.take)
    print(f'Saved {folder}')


if __name__ == '__main__':
    main()
