"""Rhythm Vision: conduct, and a piano piece in your meter plays at your tempo.

States: Idle -> Ready -> Conducting -> Playing <-> Paused -> Idle.
- Idle: raise the conducting hand above the shoulder and hold it still (START_HOLD s) to get Ready.
- Ready: start conducting; the first beat moves on to Conducting.
- Conducting: the meter and tempo are shown once found. An open palm (raised, held still) or Enter locks them in and
  plays a track in the detected meter; 2, 3, 4 or 6 plays one in 2/4, 3/4, 4/4 or 6/8 instead. The music starts on a
  downbeat.
- Playing: the music follows the conductor's beat and keeps the last tempo when the beats stop. With the conducting
  wrist out of the image for WRIST_GONE s the tempo is frozen; when the wrist is back, only a new steady tempo
  (locked) changes it. An open palm pauses. The free hand held flat (fingers together, pointing sideways) and still
  grabs the volume. Moved up and held still, the volume keeps rising; moved down and held still, it keeps falling;
  back where it grabbed, it stops. Out of the frame, it lets go. The tempo is held while the volume is held.
- Paused: an open palm carries on.
Esc, or the forearms crossed in an X and held, goes back to Idle from any state; q quits.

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
from config import BEATS_PER_BAR, FADER_MAX, PLAYER_LEAD_BEATS, START_HOLD, START_STILL, WRIST_GONE
from gestures import CrossedArms, PalmGesture, VolumeFader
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
        self.cross = CrossedArms()      # kept across states, so one crossing is one command
        self._idle()

    def _idle(self):
        if self.player is not None:
            self.player.stop()
        self.state, self.player, self.track = 'idle', None, None
        self.start_gesture = StartGesture()
        self.palm = PalmGesture()
        self.fader = VolumeFader()
        self.tracker = None
        self.following = True       # the music follows the tracker's grid (False: tempo frozen, wrist was gone)
        self.wrist_seen = None      # last time the conducting wrist was inside the image
        self.side = None            # the conducting hand while the music follows it; the other hand cannot take over
        self.last_side = None       # the conducting hand in the latest frame
        self.epoch = 0              # counts trackers, so the clock sees a new grid when the tracker is replaced

    def update(self, frame):
        """Feed one frame; return the TempoState (or None)."""
        if self.cross.update(frame):
            self._idle()
            return None
        if self.state == 'idle':
            if self.cross.crossed:          # raised arms in an X are not the start gesture
                self.start_gesture = StartGesture()
            elif self.start_gesture.update(frame):
                self.state, self.tracker = 'ready', RhythmTracker()
            return None
        self.last_side = frame.side
        palm = self.palm.update(frame) and not self.cross.crossed and not self.fader.engaged
        _, tempo = self.tracker.update(frame)
        if self.state == 'ready' and self.tracker.first_beat is not None:
            self.state = 'conducting'
        if self.state == 'conducting' and palm and self.can_confirm:
            self._play(self.tracker.meter_name, frame.t)
        elif self.state in ('playing', 'paused'):
            if palm:
                self.state = 'paused' if self.state == 'playing' else 'playing'
                self.clock.hold(self.state == 'paused')
            # Only the free hand grabs the volume; with the tempo frozen nobody conducts, so either hand may
            conducting = frame.side if self.following else None
            volume = None if self.cross.crossed else self.fader.update(frame, self.player.volume, exclude=conducting)
            if volume is not None:
                self.player.volume = volume
            self._follow(frame)
        return tempo

    @property
    def fader_side(self):
        """The hand busy with the volume (showing the flat shape, holding it, or just dropped), which must not be
        taken for the conducting hand; None otherwise."""
        return self.fader.busy_side if self.state in ('playing', 'paused') else None

    @property
    def hand_kept_off(self):
        """The hand the conducting-hand picker must not choose: the volume hand, or while the music follows the
        conductor, the free hand (so moving the other arm cannot change the tempo). With the tempo frozen (the
        conducting wrist was gone) either hand may conduct again."""
        if self.fader_side is not None:
            return self.fader_side
        if self.state in ('playing', 'paused') and self.following and self.side is not None:
            return 'left' if self.side == 'right' else 'right'
        return None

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
        clock.set_grid(*self._grid())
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
        self.state, self.following, self.wrist_seen = 'playing', True, t or first_sound
        self.side = self.last_side

    def _grid(self):
        pll = self.tracker.pll
        return pll.index, pll.grid_t, pll.period, (self.epoch, pll.generation)

    def _follow(self, frame):
        """Pass the tracker's grid to the music, unless the tempo is frozen.

        Without beats the grid keeps its last tempo, so the music does too. Once the wrist has been out of the image
        for WRIST_GONE s the music stops following: the tracker starts afresh, and the music takes its grid again
        only when the returning wrist has conducted a steady (locked) tempo."""
        if self.player.renderer.finished:
            self._idle()
            return
        wrist = frame.wrist
        if wrist is not None and 0 <= wrist[0] <= 1 and 0 <= wrist[1] <= 1:
            self.wrist_seen = frame.t
        if self.following and frame.t - self.wrist_seen > WRIST_GONE:
            self.following, self.tracker = False, RhythmTracker()
            self.epoch += 1
        elif not self.following and self.tracker.lock.locked:
            self.following, self.side = True, frame.side
        if self.following and self.fader.busy_side is None:   # the tempo is held while the volume hand is busy
            self.clock.set_grid(*self._grid())

    def message(self, tempo):
        if self.state == 'idle':
            return ['Raise your conducting hand above your shoulder and hold it still to start',
                    'Cross your forearms (or Esc) any time to start over']
        if self.state == 'ready':
            return ['Ready: start conducting']
        if self.state == 'conducting':
            if tempo is None:
                return ['Conducting: keep going...']
            meter = self.tracker.meter_name or 'meter not found yet'
            lines = [f'Conducting: {meter}, {tempo.bpm:.0f} BPM{" (steady)" if tempo.locked else ""}']
            choice = '2/3/4/6 = play in 2/4, 3/4, 4/4 or 6/8'
            lines.append(f'Open palm or Enter = play in {meter}, {choice}' if self.can_confirm else choice)
            return lines
        title = f'{self.track.composer}: {self.track.title} ({self.meter})'
        if self.state == 'paused':
            return [f'Paused: {title}', 'Open palm to carry on, cross arms or Esc to stop']
        bpm = 60 / self.clock.grid[2]
        frozen = '' if self.following else ' (held: conduct a steady beat to change it)'
        return [f'Playing: {title}', f'{bpm:.0f} BPM{frozen}, recorded at {self.track.bpm:.0f}',
                'Open palm to pause, cross arms or Esc to stop',
                'Flat hand sideways, held still: move up or down and hold for louder or softer']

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


def camera_frames(camera_index=0, builder=None):
    """Webcam frames through the tracker, with the camera image for the preview. Pass `builder` to steer the
    conducting-hand picker between frames."""
    import cv2
    from record import LatestFrame
    from tracker import HolisticTracker, MotionFrameBuilder, landmarks_dict
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        raise RuntimeError('Cannot open webcam. Check camera permissions.')
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    builder = builder or MotionFrameBuilder()
    tracker, reader = HolisticTracker(), LatestFrame(camera)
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


def draw_volume(screen, volume, active, direction=0):
    """A volume bar on the right edge: grey at rest; while the flat hand holds it, it glows and warms from blue to
    orange as the music gets louder, with an arrow while the volume keeps rising (direction 1) or falling (-1)."""
    import cv2
    h, w = screen.shape[:2]
    x0, x1, top, bottom = w - 60, w - 30, int(0.15 * h), int(0.85 * h)
    share = min(volume / FADER_MAX, 1.0)
    level = bottom - int((bottom - top) * share)
    if active:
        color = (int(255 * (1 - share)), int(120 + 80 * share), int(255 * share))     # BGR: blue -> orange
        glow = screen.copy()
        cv2.rectangle(glow, (x0 - 12, level - 12), (x1 + 12, bottom + 12), color, -1)
        cv2.addWeighted(glow, 0.35, screen, 0.65, 0, screen)
    else:
        color = (150, 150, 150)
    cv2.rectangle(screen, (x0, top), (x1, bottom), (70, 70, 70), 2)
    cv2.rectangle(screen, (x0, level), (x1, bottom), color, -1)
    cv2.putText(screen, f'{100 * volume:.0f}%', (x0 - 25, bottom + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    if active and direction:
        mid = (x0 + x1) // 2      # above the bar: pointing up while rising, down while falling
        tip, base = (top - 45, top - 20) if direction > 0 else (top - 20, top - 45)
        arrow = np.array([[mid, tip], [mid - 15, base], [mid + 15, base]], np.int32)
        cv2.fillPoly(screen, [arrow], color)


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
    from tracker import MotionFrameBuilder
    builder = MotionFrameBuilder()
    frames = replay_frames(args.replay) if args.replay else camera_frames(args.camera, builder)
    window = 'Rhythm Vision - q to quit'
    if not args.no_window:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    from visuals import WristTrail
    trail = WristTrail()
    last_state, t0 = None, None
    try:
        for frame, image in frames:
            t0 = frame.t if t0 is None else t0
            trail.update(frame)
            if args.start_now and session.state == 'idle':
                session.state, session.tracker = 'ready', RhythmTracker()
            tempo = session.update(frame)
            builder.keep_off = session.hand_kept_off   # (replays come with their frames already built)
            if args.auto_confirm and session.can_confirm:
                session.key('enter', frame.t)
            lines = session.message(tempo)
            if session.state != last_state:
                print(f'{frame.t - t0:6.1f} s  {session.state:<10} {lines[0]}')
                last_state = session.state
            if args.no_window:
                continue
            screen = cv2.flip(image, 1) if image is not None else np.zeros((480, 640, 3), np.uint8)
            trail.draw(screen)
            for i, line in enumerate(lines):
                cv2.putText(screen, line, (20, 40 + 35 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            if session.player is not None:
                draw_volume(screen, session.player.volume, session.fader.engaged, session.fader.direction)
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
