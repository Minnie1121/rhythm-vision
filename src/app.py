"""Rhythm Vision: conduct, and a piece in your meter plays at your tempo.

States: Idle -> Ready -> Conducting -> Playing <-> Paused -> Idle.
- Idle: raise the conducting hand above the shoulder and hold it still (START_HOLD s) to get Ready.
- Ready: start conducting; the first beat moves on to Conducting.
- Conducting: the meter and tempo are shown once found. An open palm (raised, held still) or Enter locks them in and
  plays a track in the detected meter; 2, 3, 4 or 6 plays one in 2/4, 3/4, 4/4 or 6/8 instead. The music starts on a
  downbeat.
- Playing: the music follows the conductor's beat and keeps the last tempo when the beats stop. With the conducting
  wrist out of the image for WRIST_GONE s the tempo is frozen; when the wrist is back, only a new steady tempo
  (locked) changes it. To change the tempo on purpose, raise the conducting hand above the head and hold it still
  (NEW_TEMPO_HOLD s), then conduct the new tempo: the music keeps its tempo until the new one is steady, then follows it
  (the meter stays the chosen one; only the tempo is found again). An open palm pauses. A fist of the free hand,
  held still, grabs the volume; while it stays closed, moving it to your right makes the music louder and to your
  left softer. Opening it (or leaving the frame) lets go. The tempo is held while the volume is held.
  To pick another piece (also while paused), swipe a V sign of the free hand to your right for the next one in line
  (pieces in the same meter, closest to the tempo first) or to your left for the previous one; the current piece
  plays on meanwhile, and the volume is held (the tempo only while a V is up). Hold the V still (PICK_HOLD s) to
  play the shown piece from a downbeat, or show an open palm to keep the current one; after PICK_TIMEOUT s without a
  swipe the current one is kept. The conducting hand never swipes.
- Paused: an open palm carries on.
Esc, or the forearms crossed in an X and held, goes back to Idle from any state; q quits.
Genre, any time: c classical (MAESTRO piano), p pop (POP909 piano arrangements), d drums (a Groove MIDI groove as a
backing track). The next piece comes from that genre; while playing or paused, the closest piece of the new genre in
the same meter takes over from a downbeat, at the same tempo and volume (as a picked piece does). A genre without a
piece in the meter leaves the music as it is and says so.

Examples:
    python src/app.py                                     # webcam
    python src/app.py --replay data/gestures/<take>       # a recorded take instead of the webcam, in real time
    python src/app.py --replay data/gestures/<take> --auto-confirm --volume 0 --no-window   # headless check
    python src/app.py --save ruby                         # save the screen video and landmarks to data/sessions/
    python src/app.py --replay data/sessions/<name>       # play a saved session back, keys included
    python src/app.py --genre drums                       # start with a drum groove instead of a piano piece
"""

import argparse
import os
from collections import deque
from dataclasses import replace
from time import monotonic, sleep

import numpy as np

from catalog import GENRES, load_catalogs, pick_tracks
from config import BEATS_PER_BAR, NEW_TEMPO_HOLD, PICK_TIMEOUT, PLAYER_LEAD_BEATS, START_HOLD, START_STILL, WRIST_GONE
from gestures import CrossedArms, PalmGesture, PieceSwipe, VolumeFader
from rhythm import RhythmTracker

METER_KEYS = {'2': '2/4', '3': '3/4', '4': '4/4', '6': '6/8'}
GENRE_KEYS = {'c': 'classical', 'p': 'pop', 'd': 'drums'}
NOTICE_SECONDS = 3.0    # how long a notice (e.g. no piece of a genre in this meter) stays on the screen
SAVE_FPS = 30   # frame rate of a saved screen video (--save)


class StartGesture:
    """The conducting wrist above its shoulder (or with above='head', above the nose) and still (within START_STILL of
    its mean) for START_HOLD s."""

    def __init__(self, hold=START_HOLD, still=START_STILL, above='shoulder'):
        self.hold, self.still, self.above = hold, still, above
        self.recent = deque()

    @property
    def raised(self):
        """The wrist was raised high enough on the latest frame."""
        return bool(self.recent)

    def update(self, frame):
        level = frame.head if self.above == 'head' else frame.shoulder
        raised = frame.wrist is not None and level is not None and frame.wrist[1] > level[1]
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


def _warm_up():
    """Run in the loader's process when it starts: the imports and the beat data every piece needs (about 30 s)."""
    import pretty_midi  # noqa: F401
    from catalog import genre_segments
    for genre in GENRES:
        try:
            genre_segments(genre)
        except Exception:   # a genre that could not be downloaded is not in the catalog either
            pass


class PieceLoader:
    """Loads pieces (player.load_track) in a separate process: parsing a MIDI file takes 1-3 s of Python (Dec 3, Ruby's
    Mac), which in the app's own process would freeze the camera loop or, in a thread, compete with the audio callback
    for Python's lock. `get(track)` returns a Future; a piece asked for again is not loaded again. The process starts
    and reads the beat data when the loader is made, so it is ready before anyone picks a piece. With `inline`
    (tests), pieces load at once in this process."""

    def __init__(self, inline=False):
        self.inline, self.pool, self.futures = inline, None, {}
        if not inline:
            from concurrent.futures import ProcessPoolExecutor
            from multiprocessing import get_context
            self.pool = ProcessPoolExecutor(1, mp_context=get_context('spawn'))
            self.pool.submit(_warm_up)

    def get(self, track):
        from concurrent.futures import Future
        key = (track.midi_filename, float(track.start))
        if key not in self.futures:
            if self.inline:
                from player import load_track
                future = Future()
                future.set_result(load_track(track))
            else:
                from player import load_track
                future = self.pool.submit(load_track, track)
            self.futures[key] = future
        return self.futures[key]

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None


def default_player(score, clock, volume=1.0):
    from player import Player, Renderer
    return Player(Renderer(score, clock), volume=volume)


class Session:
    """The app's states, driven by MotionFrames and keys; the camera, window and sound card stay outside.

    `make_player(score, clock)` returns an object with start() (returns when its first block sounds), stop(),
    `latency` and `renderer.finished`; tests pass a fake one.
    """

    def __init__(self, catalog=None, make_player=default_player, loader=None, genre='classical'):
        if catalog is None:
            import pretty_midi  # noqa: F401  (fail at start, not when the music should begin)
            from catalog import genre_segments
            from music_data import download_gm_soundfont
            from player import import_fluidsynth
            import_fluidsynth()
            catalog = load_catalogs()
            for name in catalog.genre.unique():
                genre_segments(name)    # read now, so starting a track does not stall the camera loop
            if set(catalog.genre) - {'classical'}:
                download_gm_soundfont()
        self.catalog = catalog
        self.genre = genre      # kept across states: the genre of the next piece
        self.notice, self.notice_until, self.now = None, 0.0, None
        self.make_player = make_player
        self.loader = loader or PieceLoader()
        self.player = self.track = None
        self.beats = []
        self.cross = CrossedArms()      # kept across states, so one crossing is one command
        self._idle()

    def _idle(self):
        for player in (self.player, getattr(self, 'old_player', None)):
            if player is not None:
                player.stop()
        self.state, self.player, self.track = 'idle', None, None
        self.old_player = self.old_until = None     # the previous piece, playing on until the picked one begins
        self.swipe = PieceSwipe()
        self.choices, self.choice = None, 0     # pieces in line (the meter's, closest to the tempo first), playing
        self.browsing = None    # the piece shown while picking another (index in choices), None when not picking
        self.browsed_at = None  # time of the latest swipe
        self.pending = None     # the piece picked and being loaded (index in choices), None otherwise
        self.start_gesture = StartGesture()
        self.palm = PalmGesture()
        self.fader = VolumeFader()
        self.tracker = None
        self.following = True       # the music follows the tracker's grid (False: tempo frozen, wrist was gone)
        self.new_tempo = StartGesture(NEW_TEMPO_HOLD, above='head')     # hand above the head while playing: new tempo
        self.changing_tempo = False     # the tempo is frozen because of that gesture, until the new one is steady
        self.wrist_seen = None      # last time the conducting wrist was inside the image
        self.side = None            # the conducting hand while the music follows it; the other hand cannot take over
        self.last_side = None       # the conducting hand in the latest frame
        self.epoch = 0              # counts trackers, so the clock sees a new grid when the tracker is replaced

    def update(self, frame):
        """Feed one frame; return the TempoState (or None). `beats` holds the beats the tracker accepted on it."""
        self.beats = []
        self.now = frame.t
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
        if self.state in ('playing', 'paused'):
            # Only the free hand swipes, also with the tempo frozen: the conducting hand (the one the music last
            # followed) can look like a V for a frame while it moves fast sideways
            step, held = self.swipe.update(frame, exclude=self.side or frame.side)
            if self.cross.crossed or self.fader.engaged:
                step, held = 0, False
            if step:
                current = self.choice if self.browsing is None else self.browsing
                self.browsing = int(np.clip(current + step, 0, len(self.choices) - 1))
                self.loader.get(self.choices.iloc[self.browsing])   # start loading it while the conductor decides
                self.browsed_at = frame.t
            elif self.browsing is not None and frame.t - self.browsed_at > PICK_TIMEOUT:
                self.browsing = None                    # left open: keep the current piece
            if held and self.browsing is not None:
                self.pending = self.browsing if self.browsing != self.choice else None
                self.browsing = None
            if self.pending is not None:
                future = self.loader.get(self.choices.iloc[self.pending])
                if future.done():
                    index, self.pending = self.pending, None
                    try:
                        self._switch(index, future.result(), frame.t)
                    except Exception as error:      # a broken file: keep the current piece
                        print(f'Could not load {self.choices.iloc[index].title}: {error}')
            if palm and self.browsing is not None:      # an open palm keeps the current piece (instead of pausing)
                self.browsing, palm = None, False
        if self.state == 'playing':
            raised = (self.new_tempo.update(frame) and not self.cross.crossed and self.fader.busy_side is None
                      and not palm and self.swipe.busy_side is None)
            palm = palm and not self.new_tempo.raised   # an open hand raised above the head asks for a new tempo
            if raised:
                self._change_tempo()
        self.beats, tempo = self.tracker.update(frame)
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
            # The volume is held while picking a piece (and a V misread as a fist cannot grab it)
            volume = (None if self.cross.crossed or self.picking else
                      self.fader.update(frame, self.player.volume, exclude=conducting))
            if volume is not None:
                self.player.volume = volume
            self._follow(frame)
        return tempo

    @property
    def fader_side(self):
        """The hand busy with the volume (showing a fist, holding it, or just dropped), which must not be
        taken for the conducting hand; None otherwise."""
        return self.fader.busy_side if self.state in ('playing', 'paused') else None

    @property
    def picking(self):
        """Picking another piece: one is shown, or a hand showed a V in the last second."""
        return self.state in ('playing', 'paused') and (self.browsing is not None or self.swipe.busy_side is not None)

    @property
    def hand_kept_off(self):
        """The hand the conducting-hand picker must not choose: the volume hand, or while the music follows the
        conductor, the free hand (so moving the other arm cannot change the tempo). With the tempo frozen (the
        conducting wrist was gone) either hand may conduct again."""
        if self.fader_side is not None:
            return self.fader_side
        if self.state in ('playing', 'paused') and self.swipe.busy_side is not None:
            return self.swipe.busy_side
        if self.state in ('playing', 'paused') and self.following and self.side is not None:
            return 'left' if self.side == 'right' else 'right'
        return None

    def key(self, key, t=None):
        """Handle a key: 'enter', 'esc', a meter digit or a genre letter."""
        if key in GENRE_KEYS:
            self.set_genre(GENRE_KEYS[key], t)
        elif key == 'esc':
            self._idle()
        elif self.state == 'conducting' and key == 'enter' and self.tracker.meter_name:
            self._play(self.tracker.meter_name, t)
        elif self.state == 'conducting' and key in METER_KEYS and self.tracker.pll.period:
            self._play(METER_KEYS[key], t)

    @property
    def genres(self):
        """The genres the catalog has."""
        return tuple(g for g in GENRES if g in set(self.catalog.genre)) if 'genre' in self.catalog else ('classical',)

    def _say(self, text, t=None):
        t = self.now if t is None else t
        self.notice, self.notice_until = text, (t or 0.0) + NOTICE_SECONDS

    @property
    def notice_text(self):
        """The latest notice while it is on the screen, else None."""
        return self.notice if self.notice and self.now is not None and self.now < self.notice_until else None

    def _choices(self, meter, bpm, genre):
        return pick_tracks(self.catalog, meter, bpm, n=len(self.catalog), genre=genre)

    def set_genre(self, genre, t=None):
        """Make `genre` the genre of the next piece. While playing or paused, the closest piece of it in the meter
        (at the music's tempo) is loaded and takes over from a downbeat, as a picked piece does."""
        if genre not in self.genres:
            self._say(f'No {genre} music here', t)
            return
        if self.state not in ('playing', 'paused'):
            self.genre = genre
            self._say(f'Genre: {genre}', t)
            return
        if genre == self.genre:
            return
        choices = self._choices(self.meter, 60 / self.clock.grid[2], genre)
        if choices.empty:
            self._say(f'No {genre} piece in {self.meter}', t)
            return
        self.genre, self.choices, self.choice = genre, choices, 0
        self.browsing, self.pending = None, 0     # the current piece plays on until the new one is loaded
        self.loader.get(choices.iloc[0])
        self._say(f'Genre: {genre}', t)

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
        from player import ConductorClock
        choices = self._choices(meter, self.tracker.pll.bpm, self.genre)
        if choices.empty:       # e.g. the genre has nothing in this meter: keep conducting
            self._say(f'No {self.genre} piece in {meter}', t)
            return
        self.choices = choices
        self.choice, self.browsing, self.meter = 0, None, meter
        clock = ConductorClock()
        clock.set_grid(*self._grid())
        # The first piece loads here, as before (1-3 s): the loader's process may still be starting up
        from player import load_track
        track = self.choices.iloc[0]
        first_sound = self._start_track(track, load_track(track), clock, t, self._downbeat(meter))
        self.state, self.following, self.wrist_seen = 'playing', True, t or first_sound
        self.side = self.last_side

    def _start_track(self, track, score, clock, t, downbeat):
        """Start `track` on `clock`, its beat 0 on the first grid downbeat (downbeat + whole bars) that leaves time for
        any pickup notes, PLAYER_LEAD_BEATS after the first sound (the music must not start before the sound card
        has). Return the first sound's time."""
        self.track, self.clock = track, clock
        self.player = self.make_player(score, clock)
        first_sound = self.player.start()
        now = clock.grid_position(max(first_sound, t or first_sound))
        per_bar = BEATS_PER_BAR[self.meter]
        earliest = now + PLAYER_LEAD_BEATS - score.first
        start = downbeat + per_bar * int(np.ceil((earliest - downbeat) / per_bar))
        clock.start(0.0, start)
        self.score_first = score.first
        return first_sound

    def _switch(self, index, score, t):
        """Play the picked piece from a downbeat of the current music, at its tempo and volume. While playing, the
        current piece plays on until the new one's first note; while paused, it stops now and the new piece waits,
        held, for the pause to end."""
        from player import ConductorClock
        old, old_clock = self.player, self.clock
        clock = ConductorClock()
        clock.set_grid(*old_clock.grid)
        clock.hold(old_clock.held)
        downbeat = int(round(old_clock.offset))     # the grid beat of the current piece's beat 0, a downbeat
        if self.old_player is not None:
            self.old_player.stop()
        self.choice = index
        self._start_track(self.choices.iloc[index], score, clock, t, downbeat)
        self.player.volume = old.volume
        if old_clock.held:
            old.stop()
            self.old_player = None
        else:
            self.old_player, self.old_until = old, clock.offset + self.score_first

    def _change_tempo(self):
        """The conductor asked for a new tempo: keep the music at its tempo and find the tempo again from scratch
        (a fresh tracker; the meter is not asked again), then follow it once it is steady (_follow)."""
        self.following, self.changing_tempo, self.tracker = False, True, RhythmTracker()
        self.new_tempo = StartGesture(NEW_TEMPO_HOLD, above='head')
        self.epoch += 1

    def _grid(self):
        pll = self.tracker.pll
        return pll.index, pll.grid_t, pll.period, (self.epoch, pll.generation)

    def _follow(self, frame):
        """Pass the tracker's grid to the music, unless the tempo is frozen.

        Without beats the grid keeps its last tempo, so the music does too. Once the wrist has been out of the image
        for WRIST_GONE s the music stops following: the tracker starts afresh, and the music takes its grid again
        only when the returning wrist has conducted a steady (locked) tempo."""
        if self.old_player is not None and self.clock.grid_position(frame.t) >= self.old_until:
            self.old_player.stop()
            self.old_player = None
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
            self.following, self.side, self.changing_tempo = True, frame.side, False
        if self.following and self.fader.busy_side is None and self.swipe.busy_side is None:  # held while busy
            self.clock.set_grid(*self._grid())

    def message(self, tempo):
        genre = f'Genre: {self.genre} (c classical, p pop, d drums)'
        notice = [self.notice_text] if self.notice_text else []
        if self.state == 'idle':
            return ['Raise your conducting hand above your shoulder and hold it still to start',
                    'Cross your forearms (or Esc) any time to start over', genre] + notice
        if self.state == 'ready':
            return ['Ready: start conducting', genre] + notice
        if self.state == 'conducting':
            if tempo is None:
                return ['Conducting: keep going...', genre] + notice
            meter = self.tracker.meter_name or 'meter not found yet'
            lines = [f'Conducting: {meter}, {tempo.bpm:.0f} BPM{" (steady)" if tempo.locked else ""}']
            choice = '2/3/4/6 = play in 2/4, 3/4, 4/4 or 6/8'
            lines.append(f'Open palm or Enter = play in {meter}, {choice}' if self.can_confirm else choice)
            return lines + [genre] + notice
        title = f'{self.track.composer}: {self.track.title} ({self.meter})'
        if self.state == 'paused':
            return [f'Paused: {title}', 'Open palm to carry on, cross arms or Esc to stop', genre] + notice
        bpm = 60 / self.clock.grid[2]
        frozen = '' if self.following else ' (held: conduct a steady beat to change it)'
        return [f'Playing: {title}', f'{bpm:.0f} BPM{frozen}, recorded at {self.track.bpm:.0f}',
                'Open palm to pause, cross arms or Esc to stop',
                'Hand above your head, held still, then conduct: a new tempo',
                'V sign swiped right or left: another piece; V held still plays it',
                'Fist, held still: slide it right for louder, left for softer; open it to let go', genre] + notice

    def close(self):
        self._idle()
        self.loader.close()


def replay_frames(folder):
    """A recorded take's frames moved to start now on the monotonic clock, yielded in real time as (frame, None,
    keys pressed since the previous frame). Keys are there for sessions saved by the app (--save)."""
    from replay import load_session, motion_frames
    meta, samples = load_session(folder)
    frames = motion_frames(samples)
    shift = monotonic() + 0.2 - frames[0].t
    keys = deque(meta.get('keys', []))
    for frame in frames:
        pressed = []
        while keys and keys[0][0] <= frame.t:
            pressed.append(keys.popleft()[1])
        frame = replace(frame, t=frame.t + shift)
        wait = frame.t - monotonic()
        if wait > 0:
            sleep(wait)
        yield frame, None, pressed


def camera_frames(camera_index=0, builder=None, samples=None):
    """Webcam frames through the tracker, as (frame, camera image, []). Pass `builder` to steer the conducting-hand
    picker between frames, and a list as `samples` to collect (t, landmarks) for saving the session."""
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
            landmarks = landmarks_dict(tracker.process(image, last_ms))
            if samples is not None:
                samples.append((t, landmarks))
            yield builder.update(t, landmarks), image, []
    finally:
        reader.stop()
        camera.release()
        tracker.close()


def save_sound(path, blocks, t0, duration, sample_rate):
    """Write the music as it was heard to a 16-bit stereo WAV on the saved video's timeline: `blocks` are (time
    heard, samples) from Player.tape, `t0` is the video's first frame; silence where nothing played."""
    import wave
    track = np.zeros((int(duration * sample_rate) + 1, 2), np.float32)
    for t, block in blocks:
        start = int(round((t - t0) * sample_rate))
        if start < 0:
            block, start = block[-start:], 0
        end = min(len(track), start + len(block))
        if end > start:
            track[start:end] += block[:end - start]
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes((np.clip(track, -1, 1) * 32767).astype('<i2').tobytes())


def find_ffmpeg():
    """ffmpeg from the PATH, Homebrew, or the imageio-ffmpeg package; None if there is none."""
    import shutil
    found = shutil.which('ffmpeg') or next((p for p in ('/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg')
                                            if os.path.exists(p)), None)
    if found:
        return found
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def combine_video_and_sound(folder):
    """Join screen.mp4 and audio.wav into session.mp4 (H.264 and AAC, about a tenth of the size) and delete the two;
    without ffmpeg, keep them and say how to get it."""
    import subprocess
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        print('Saved screen.mp4 (no sound) and audio.wav separately. To get one video with sound, install ffmpeg '
              '(pip install imageio-ffmpeg) and run the app with --save again, or join them in any video editor.')
        return
    out = folder / 'session.mp4'
    print('Joining the screen and the sound into session.mp4 ...')
    subprocess.run([ffmpeg, '-y', '-loglevel', 'error', '-i', str(folder / 'screen.mp4'), '-i',
                    str(folder / 'audio.wav'), '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-pix_fmt',
                    'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-shortest', str(out)], check=True)
    (folder / 'screen.mp4').unlink()
    (folder / 'audio.wav').unlink()
    print(f'Saved {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--replay', help='a recorded take folder instead of the webcam')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--volume', type=float, default=1.0)
    parser.add_argument('--genre', choices=GENRES, default='classical', help='genre of the first piece (keys c, p, d '
                        'change it while the app runs)')
    parser.add_argument('--auto-confirm', action='store_true', help='press Enter as soon as a meter is found')
    parser.add_argument('--start-now', action='store_true', help='skip the start gesture')
    parser.add_argument('--no-window', action='store_true', help='print state changes instead of showing a window')
    parser.add_argument('--save', metavar='NAME', help='save the session to data/sessions/NAME_<time>: the screen with '
                        'the music as session.mp4 (with ffmpeg; else screen.mp4 and audio.wav), and the landmarks and '
                        'keys, which --replay plays back')
    args = parser.parse_args()
    import cv2
    from hud import HEIGHT, WIDTH, Hud

    tape = [] if args.save and not args.no_window else None     # the music as heard, for the saved video

    def make_player(score, clock):
        player = default_player(score, clock, args.volume)
        player.tape = tape
        return player

    session = Session(make_player=make_player, genre=args.genre)
    from tracker import MotionFrameBuilder
    builder = MotionFrameBuilder()
    samples, keys = ([], []) if args.save else (None, None)
    frames = replay_frames(args.replay) if args.replay else camera_frames(args.camera, builder, samples)
    window = 'Rhythm Vision - q to quit'
    if not args.no_window:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, WIDTH, HEIGHT)
    folder = writer = None
    if args.save:
        from datetime import datetime
        from config import ROOT
        folder = ROOT / 'data/sessions' / f'{args.save}_{datetime.now():%Y%m%d_%H%M%S}'
        folder.mkdir(parents=True, exist_ok=True)
        if not args.no_window:
            writer = cv2.VideoWriter(str(folder / 'screen.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), SAVE_FPS,
                                     (WIDTH, HEIGHT))
        print(f'Saving to {folder}')
    from visuals import WristTrail
    trail, hud = WristTrail(), Hud()
    last_state, t0, written = None, None, 0
    try:
        for frame, image, replayed_keys in frames:
            t0 = frame.t if t0 is None else t0
            for name in replayed_keys:
                session.key(name, frame.t)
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
            hud.update(session, frame, tempo)
            screen = hud.draw(session, tempo, image, trail)
            cv2.imshow(window, screen)
            if writer is not None:      # a fixed-rate video: repeat the screen until it catches up with the clock
                while written < int((frame.t - t0) * SAVE_FPS) + 1:
                    writer.write(screen)
                    written += 1
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            name = {13: 'enter', 27: 'esc'}.get(key, chr(key) if key < 128 else '')
            if name:
                session.key(name, frame.t)
                if keys is not None:
                    keys.append((frame.t, name))
    except KeyboardInterrupt:
        pass
    finally:
        if writer is not None:
            writer.release()
            from config import PLAYER_SAMPLE_RATE
            save_sound(folder / 'audio.wav', tape, t0, written / SAVE_FPS, PLAYER_SAMPLE_RATE)
            combine_video_and_sound(folder)
        if folder is not None and samples:
            from replay import save_session
            save_session(folder, {'source': 'app', 'keys': keys}, samples)
            print(f'Saved {len(samples)} frames to {folder}')
        if session.player is not None:
            from player import timing_report
            print(timing_report(session.player.renderer, session.player))
        session.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
