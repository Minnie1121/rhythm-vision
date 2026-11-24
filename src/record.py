"""Record a conducting session along to a click track: video, landmarks, and exact click times.

A 3, 2, 1 countdown over the live camera comes first (nothing is recorded during it), then the count-in clicks.
Throughout, the conducting wrist is drawn with its recent path and a status bar that says when and why it is lost,
so framing and lighting can be fixed before and during the take (the saved video has no overlay).

After each take the window shows how many frames lost the wrist; press r to discard the take and record it again,
Enter to keep it, or q to discard it and quit.

Example: python src/record.py --person ruby --meter 3/4 --bpm 90
"""

import argparse
import shutil
import threading
from datetime import datetime
from time import monotonic, sleep

import cv2
import numpy as np
import sounddevice as sd

from config import BEATS_PER_BAR, GESTURES_DIR, METERS
from replay import load_session, motion_frames, save_session, wrist_missing_share
from tracker import MODEL_PATH, HolisticTracker, landmarks_dict
from visuals import WristOverlay


SAMPLE_RATE = 48000
COUNTDOWN = 3       # seconds of 3, 2, 1 on screen before the clicks start
WINDOW = 'Rhythm Vision recorder - press q to abort'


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


class LatestFrame:
    """Read the camera in a background thread and keep only the newest frame, stamped when it was read.

    Tracking runs slower than the camera (about 20 against 30 fps), so reading in the tracking loop would return
    frames that had waited in the driver's buffer, and their timestamps would be late by a varying amount.
    """

    def __init__(self, camera):
        self.camera, self.lock = camera, threading.Lock()
        self.frame = self.t = self.error = None
        self.count = 0          # frames read from the camera so far
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            ok, frame = self.camera.read()
            t = monotonic()
            if not ok:
                self.error = 'Cannot read a webcam frame.'
                return
            with self.lock:
                self.frame, self.t = frame, t
                self.count += 1

    def next(self, after):
        """Wait for a frame newer than frame number `after`; return (frame number, time, frame)."""
        while True:
            with self.lock:
                if self.count > after:
                    return self.count, self.t, self.frame
            if self.error:
                raise RuntimeError(self.error)
            sleep(0.001)

    def stop(self):
        self.running = False
        self.thread.join(timeout=1)


def countdown(reader, tracker, title, seconds=COUNTDOWN):
    """Show the live camera with a 3, 2, 1 countdown and the wrist overlay before the clicks start; nothing is recorded
    yet. Return (seen frame number, last tracker timestamp in ms), or None if q was pressed."""
    seen, last_ms, end = 0, -1, monotonic() + seconds
    overlay = WristOverlay()
    while (left := end - monotonic()) > 0:
        seen, t, frame = reader.next(seen)
        last_ms = max(int(t * 1000), last_ms + 1)
        overlay.update(t, landmarks_dict(tracker.process(frame, last_ms)))
        screen = cv2.flip(frame, 1)
        overlay.draw(screen)
        height, width = screen.shape[:2]
        number = str(int(np.ceil(left)))
        size, thickness = height / 80, max(2, height // 60)
        (w, h), _ = cv2.getTextSize(number, cv2.FONT_HERSHEY_SIMPLEX, size, thickness)
        cv2.putText(screen, number, ((width - w) // 2, (height + h) // 2), cv2.FONT_HERSHEY_SIMPLEX, size,
                    (0, 255, 255), thickness)
        cv2.putText(screen, f'{title} - get ready, the count-in follows', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 2)
        cv2.imshow(WINDOW, screen)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            return None
    return seen, last_ms


def record(person, meter, bpm, bars, count_in_bars, camera_index, take):
    audio, offsets, downbeat = click_track(meter, bpm, bars, count_in_bars)
    name = take or f'{person}_{meter.replace("/", "-")}_{bpm}bpm_{datetime.now():%Y%m%d-%H%M%S}'
    folder = GESTURES_DIR / name
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'{folder} already holds a take; pick another --take name')

    tracker = HolisticTracker()
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError('Cannot open webcam. Check camera permissions.')
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # not every backend honours this; LatestFrame covers the rest
    fps = camera.get(cv2.CAP_PROP_FPS) or 30
    folder.mkdir(parents=True, exist_ok=True)
    video = None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    samples, last_ms, seen, preview = [], -1, 0, None
    player = ClickPlayer(audio)
    reader = LatestFrame(camera)
    overlay = WristOverlay()    # fresh, so its live share matches the check after the take
    n_count_in = count_in_bars * BEATS_PER_BAR[meter]
    try:
        started = countdown(reader, tracker, f'{meter} at {bpm} BPM')
        if started:
            seen, last_ms = started
            player.stream.start()
        while started and not player.done:
            seen, t, frame = reader.next(seen)
            ms = max(int(t * 1000), last_ms + 1)
            last_ms = ms
            landmarks = landmarks_dict(tracker.process(frame, ms))
            samples.append((t, landmarks))
            # Count only the conducting part, as the check after the take does (first to last click after the count-in)
            counting = player.start_time is not None and \
                player.start_time + offsets[n_count_in] <= t <= player.start_time + offsets[-1]
            overlay.update(t, landmarks, counting)
            if video is None:
                height, width = frame.shape[:2]
                video = cv2.VideoWriter(str(folder / 'video.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            video.write(frame)
            preview = cv2.flip(frame, 1)
            screen = preview.copy()
            overlay.draw(screen)
            cv2.putText(screen, f'{meter} at {bpm} BPM - conduct after the count-in', (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(WINDOW, screen)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except BaseException:
        cv2.destroyAllWindows()
        raise
    finally:
        player.stream.stop()
        player.stream.close()
        reader.stop()
        camera.release()
        tracker.close()
        if video is not None:
            video.release()

    if not player.done:  # aborted with q
        shutil.rmtree(folder)
        return None, preview
    clicks = player.start_time + offsets
    meta = {
        'person': person, 'meter': meter, 'bpm': bpm, 'bars': bars, 'count_in_bars': count_in_bars,
        'created': datetime.now().isoformat(timespec='seconds'),
        'model': MODEL_PATH.name, 'camera_fps': fps,
        'measured_fps': (len(samples) - 1) / (samples[-1][0] - samples[0][0]),
        'camera_frames': reader.count,  # frames the camera delivered; the ones not tracked were skipped as stale
        # Click times are when each click reached the speakers (monotonic clock, same as frame times).
        # Bluetooth output adds delay the audio driver does not report: record with wired or built-in speakers.
        'output_latency': player.stream.latency,
        'beats': clicks[n_count_in:].tolist(),
        'downbeats': clicks[n_count_in:][downbeat[n_count_in:]].tolist(),
        'count_in_beats': clicks[:n_count_in].tolist(),
    }
    save_session(folder, meta, samples)
    return folder, preview


def ask_keep(preview, message):
    """Show the last frame with `message` and the choices; return 'redo', 'keep' or 'quit'."""
    screen = (preview * 0.4).astype(preview.dtype) if preview is not None else np.zeros((480, 640, 3), np.uint8)
    lines = message.split('\n') + ['r = record again    Enter = keep    q = quit']
    for i, line in enumerate(lines):
        cv2.putText(screen, line, (20, 60 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.imshow(WINDOW, screen)
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord('r'):
            return 'redo'
        if key in (13, 10):
            return 'keep'
        if key == ord('q'):
            return 'quit'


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
    try:
        while True:
            folder, preview = record(args.person, args.meter, args.bpm, args.bars, args.count_in, args.camera, args.take)
            if folder is None:
                message = 'Take aborted and discarded.'
            else:
                meta, samples = load_session(folder)
                missing = wrist_missing_share(meta, motion_frames(samples))
                verdict = 'OK' if missing < 0.05 else 'too many, consider recording again'
                message = f'Wrist lost or out of frame in {100 * missing:.1f}% of frames ({verdict}).'
            choice = ask_keep(preview, message)
            if choice == 'keep' and folder is not None:
                print(f'Saved {folder}')
                return
            if folder is not None:
                shutil.rmtree(folder)
                print(f'Discarded {folder.name}')
            if choice != 'redo':
                return
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
