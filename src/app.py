"""Rhythm Vision: conduct, and a piano piece in your meter plays at your tempo.

States: Idle -> Ready -> Conducting -> Playing <-> Paused -> Idle.
- Idle: raise the conducting hand above the shoulder and hold it still (START_HOLD s) to get Ready.
- Ready: start conducting; the first beat moves on to Conducting.
- Conducting: the meter and tempo are shown once found. Enter plays a track in the detected meter; 2, 3, 4 or 6 plays
  one in 2/4, 3/4, 4/4 or 6/8 instead (the meter confirmation step). The music starts on a downbeat.
- Playing: the music follows the conductor's beat. Stopping for PAUSE_AFTER_BEATS beats pauses it.
- Paused: conducting again carries on; after PAUSE_TO_IDLE s, back to Idle.
Esc goes back to Idle from any state; q quits.

Examples:
    python src/app.py                                     # webcam
    python src/app.py --replay data/gestures/<take>       # a recorded take instead of the webcam, in real time
    python src/app.py --replay data/gestures/<take> --auto-confirm --volume 0 --no-window   # headless check
"""

import argparse
from collections import deque
from dataclasses import replace
from time import monotonic, sleep

import numpy as np

from catalog import load_catalog, pick_tracks
from config import (BEATS_PER_BAR, PAUSE_AFTER_BEATS, PAUSE_TO_IDLE, PLAYER_LEAD_BEATS, START_HOLD, START_STILL)
from rhythm import RhythmTracker

METER_KEYS = {'2': '2/4', '3': '3/4', '4': '4/4', '6': '6/8'}


class StartGesture:
    """The conducting wrist above its shoulder and still (within START_STILL of its mean) for START_HOLD s."""

    def __init__(self, hold=START_HOLD, still=START_STILL):
        self.hold, self.still = hold, still
        self.recent = deque()

    def update(self, frame):
        raised = frame.wrist is not None and frame.shoulder is not None and frame.wrist[1] > frame.shoulder[1]
        if not raised:
            self.recent.clear()
            return False
        self.recent.append((frame.t, frame.wrist))
        while self.recent[0][0] < frame.t - self.hold:
            self.recent.popleft()
        if frame.t - self.recent[0][0] < 0.9 * self.hold:
            return False
        points = np.array([w for _, w in self.recent])
        return bool(np.linalg.norm(points - points.mean(0), axis=1).max() <= self.still)


def default_player(score, clock, volume=1.0):
    from player import Player, Renderer
    return Player(Renderer(score, clock), volume=volume)


class Session:
    """The app's states, driven by MotionFrames and keys; the camera, window and sound card stay outside.

    `make_player(score, clock)` returns an object with start() (returns when its first block sounds), stop(),
    `latency` and `renderer.finished`; tests pass a fake one.
    """

    def __init__(self, catalog=None, make_player=default_player):
        if catalog is None:
            import pretty_midi  # noqa: F401  (fail at start, not when the music should begin)
            from catalog import asap_segments
            from player import import_fluidsynth
            import_fluidsynth()
            catalog = load_catalog()
            asap_segments()     # read now, so starting a track does not stall the camera loop
        self.catalog = catalog
        self.make_player = make_player
        self.player = self.track = None
        self._idle()

    def _idle(self):
        if self.player is not None:
            self.player.stop()
        self.state, self.player, self.track = 'idle', None, None
        self.start_gesture = StartGesture()
        self.tracker = None
        self.last_beat = self.paused_at = None

    def update(self, frame):
        """Feed one frame; return the TempoState (or None)."""
        if self.state == 'idle':
            if self.start_gesture.update(frame):
                self.state, self.tracker = 'ready', RhythmTracker()
            return None
        events, tempo = self.tracker.update(frame)
        if events:
            self.last_beat = events[-1].t
        if self.state == 'ready' and self.tracker.first_beat is not None:
            self.state = 'conducting'
        if self.state in ('playing', 'paused'):
            self._follow(frame.t, bool(events))
        return tempo

    def key(self, key, t=None):
        """Handle a key: 'enter', 'esc' or a meter digit."""
        if key == 'esc':
            self._idle()
        elif self.state == 'conducting' and key == 'enter' and self.tracker.meter_name:
            self._play(self.tracker.meter_name, t)
        elif self.state == 'conducting' and key in METER_KEYS and self.tracker.pll.period:
            self._play(METER_KEYS[key], t)

    @property
    def can_confirm(self):
        return self.state == 'conducting' and self.tracker.meter_name is not None and self.tracker.pll.period

    def _downbeat(self, meter):
        """A grid index on a downbeat of `meter`: the tracker's own if it found this meter, else the best-separated
        downbeat position for it, else the latest beat with the biggest drop in the last bar."""
        tracker = self.tracker
        if tracker.meter_name == meter:
            return tracker.downbeat
        scores = {d: s for (m, d), s in tracker.meter.separations().items() if m == meter}
        if scores:
            return max(scores, key=scores.get)
        drops = tracker.meter.drops
        recent = [i for i in sorted(drops)[-BEATS_PER_BAR[meter]:]]
        return max(recent, key=lambda i: drops[i]) if recent else tracker.pll.index

    def _play(self, meter, t=None):
        from player import ConductorClock, load_track
        pll = self.tracker.pll
        self.track = pick_tracks(self.catalog, meter, pll.bpm, n=1).iloc[0]
        score = load_track(self.track)
        clock = ConductorClock()
        clock.set_grid(pll.index, pll.grid_t, pll.period, pll.generation)
        self.clock, self.meter = clock, meter
        self.player = self.make_player(score, clock)
        first_sound = self.player.start()
        # Score beat 0 falls on the first downbeat leaving time for any pickup notes, PLAYER_LEAD_BEATS after the
        # first sound (the music must not start before the sound card has)
        now = clock.grid_position(max(first_sound, t or first_sound))
        per_bar, downbeat = BEATS_PER_BAR[meter], self._downbeat(meter)
        earliest = now + PLAYER_LEAD_BEATS - score.first
        start = downbeat + per_bar * int(np.ceil((earliest - downbeat) / per_bar))
        clock.start(0.0, start)
        self.state, self.last_beat = 'playing', t or first_sound

    def _follow(self, t, beat):
        pll = self.tracker.pll
        self.clock.set_grid(pll.index, pll.grid_t, pll.period, pll.generation)
        if self.player.renderer.finished:
            self._idle()
            return
        quiet = t - (self.last_beat or t) > PAUSE_AFTER_BEATS * pll.period
        if self.state == 'playing' and quiet:
            self.state, self.paused_at = 'paused', t
            self.clock.hold()
        elif self.state == 'paused' and beat:
            self.state = 'playing'
            self.clock.hold(False)
        elif self.state == 'paused' and t - self.paused_at > PAUSE_TO_IDLE:
            self._idle()

    def message(self, tempo):
        if self.state == 'idle':
            return ['Raise your conducting hand above your shoulder and hold it still to start']
        if self.state == 'ready':
            return ['Ready: start conducting']
        if self.state == 'conducting':
            if tempo is None:
                return ['Conducting: keep going...']
            meter = self.tracker.meter_name or 'meter not found yet'
            lines = [f'Conducting: {meter}, {tempo.bpm:.0f} BPM{" (steady)" if tempo.locked else ""}']
            choice = '2/3/4/6 = play in 2/4, 3/4, 4/4 or 6/8'
            lines.append(f'Enter = play in {meter}, {choice}' if self.can_confirm else choice)
            return lines
        title = f'{self.track.composer}: {self.track.title} ({self.meter})'
        if self.state == 'paused':
            return [f'Paused: {title}', 'Conduct to carry on, Esc to stop']
        bpm = f'{tempo.bpm:.0f}' if tempo else '?'
        return [f'Playing: {title}', f'you {bpm} BPM, recorded at {self.track.bpm:.0f}; Esc to stop']

    def close(self):
        self._idle()


def replay_frames(folder):
    """A recorded take's frames moved to start now on the monotonic clock, yielded in real time."""
    from replay import load_session, motion_frames
    _, samples = load_session(folder)
    frames = motion_frames(samples)
    shift = monotonic() + 0.2 - frames[0].t
    for frame in frames:
        frame = replace(frame, t=frame.t + shift)
        wait = frame.t - monotonic()
        if wait > 0:
            sleep(wait)
        yield frame, None


def camera_frames(camera_index=0):
    """Webcam frames through the tracker, with the camera image for the preview."""
    import cv2
    from record import LatestFrame
    from tracker import HolisticTracker, MotionFrameBuilder, landmarks_dict
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError('Cannot open webcam. Check camera permissions.')
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    tracker, builder, reader = HolisticTracker(), MotionFrameBuilder(), LatestFrame(camera)
    seen, last_ms = 0, -1
    try:
        while True:
            seen, t, image = reader.next(seen)
            last_ms = max(int(t * 1000), last_ms + 1)
            yield builder.update(t, landmarks_dict(tracker.process(image, last_ms))), image
    finally:
        reader.stop()
        camera.release()
        tracker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--replay', help='a recorded take folder instead of the webcam')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--volume', type=float, default=1.0)
    parser.add_argument('--auto-confirm', action='store_true', help='press Enter as soon as a meter is found')
    parser.add_argument('--start-now', action='store_true', help='skip the start gesture')
    parser.add_argument('--no-window', action='store_true', help='print state changes instead of showing a window')
    args = parser.parse_args()
    import cv2

    session = Session(make_player=lambda score, clock: default_player(score, clock, args.volume))
    frames = replay_frames(args.replay) if args.replay else camera_frames(args.camera)
    window = 'Rhythm Vision - q to quit'
    if not args.no_window:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    last_state, t0 = None, None
    try:
        for frame, image in frames:
            t0 = frame.t if t0 is None else t0
            if args.start_now and session.state == 'idle':
                session.state, session.tracker = 'ready', RhythmTracker()
            tempo = session.update(frame)
            if args.auto_confirm and session.can_confirm:
                session.key('enter', frame.t)
            lines = session.message(tempo)
            if session.state != last_state:
                print(f'{frame.t - t0:6.1f} s  {session.state:<10} {lines[0]}')
                last_state = session.state
            if args.no_window:
                continue
            screen = cv2.flip(image, 1) if image is not None else np.zeros((480, 640, 3), np.uint8)
            for i, line in enumerate(lines):
                cv2.putText(screen, line, (20, 40 + 35 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow(window, screen)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            name = {13: 'enter', 27: 'esc'}.get(key, chr(key) if key < 128 else '')
            if name:
                session.key(name, frame.t)
    except KeyboardInterrupt:
        pass
    finally:
        if session.player is not None:
            from player import timing_report
            print(timing_report(session.player.renderer, session.player))
        session.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
