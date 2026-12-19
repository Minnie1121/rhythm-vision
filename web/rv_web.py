"""The web version's Python side: the desktop app's Session, conducting-hand picker and HUD, run by the browser.

The browser (web/main.js) tracks the webcam with MediaPipe's JavaScript Holistic Landmarker and passes each frame's
landmarks here in the same form the desktop tracker produces (tracker.landmarks_dict), so everything after the
camera is the desktop code unchanged. Three things differ, all for the browser:
- Music: WebPlayer stands in for player.Player. It walks the piece along the ConductorClock exactly like
  player.Renderer, in audio-block steps, but hands the notes to JavaScript with the time each should sound instead
  of rendering them with FluidSynth; JavaScript plays them on a sampled piano at those times.
- Pieces: scores come pre-exported (web/export_scores.py) and are fetched from the site: WebLoader fetches in the
  background for swiping through pieces, and the first piece is fetched at once (as on the desktop, where it loads
  directly).
- Screen: the HUD draws everything but the camera image; the camera area is left transparent and the browser draws
  the live video underneath.
"""

import json
from dataclasses import dataclass

import cv2
import numpy as np

import player
from app import Session
from catalog import load_catalog
from config import PLAYER_BLOCK, PLAYER_SAMPLE_RATE, ROOT
from hud import HEIGHT, WIDTH, Hud, video_rect
from player import CONTROL, NOTE_OFF, NOTE_ON, Score
from tracker import MotionFrameBuilder
from visuals import WristTrail

SCORES = ROOT / 'web/scores'
BLOCK = PLAYER_BLOCK / PLAYER_SAMPLE_RATE   # s: the clock is read once per block, as by the desktop audio callback
LOOKAHEAD = 0.12        # s of music handed to the browser ahead of time (it plays each note at its own time)
SILENCE, STOP = 3, 4    # extra event kinds for the browser: all notes and pedals off (held), and a player stopped


def score_path(track):
    return SCORES / f'{track.name}.npz'     # a catalog row's index names its file (pick_tracks keeps the index)


def read_score(track):
    data = np.load(score_path(track))
    return Score(meter=track.meter, beat=data['beat'], kind=data['kind'].astype(int), a=data['a'].astype(int),
                 b=data['b'].astype(int), end=float(data['end']), title=f'{track.composer}: {track.title}')


class ScoreFuture:
    """What PieceLoader.get returns, for a score the browser is fetching into the file system."""

    def __init__(self, track):
        self.track = track

    def done(self):
        return score_path(self.track).exists()

    def result(self):
        return read_score(self.track)


class WebLoader:
    """app.PieceLoader for the browser: `get(track)` starts fetching the piece's score file and returns a future."""

    def __init__(self, fetch):
        self.fetch, self.futures = fetch, {}

    def get(self, track):
        if track.name not in self.futures:
            if not score_path(track).exists():
                self.fetch(int(track.name))
            self.futures[track.name] = ScoreFuture(track)
        return self.futures[track.name]

    def close(self):
        pass


class WebPlayer:
    """player.Player and player.Renderer in one, without a sound card: `render(until)` reads the clock block by block
    up to `until` and returns the piece's events due by then, each with the time it should sound."""

    def __init__(self, score, clock, now, voice, volume=1.0):
        self.score, self.clock, self.now, self.voice, self.volume = score, clock, now, voice, volume
        self.renderer = self            # the Session asks player.renderer.finished
        self.next = int(np.searchsorted(score.beat, score.first))
        self.t = self.p = None
        self.silenced = self.stopped = False
        self.latency = LOOKAHEAD

    @property
    def finished(self):
        return self.next >= len(self.score.beat)

    def start(self):
        """The time the first block sounds: the music is handed over LOOKAHEAD ahead, so nothing due sooner."""
        self.t = self.now() + LOOKAHEAD
        return self.t

    def stop(self):
        self.stopped = True

    def render(self, until):
        events = []
        s = self.score
        while not self.stopped and self.t is not None and self.t + BLOCK <= until:
            t0, t1 = self.t, self.t + BLOCK
            p0 = self.clock.position(t0) if self.p is None else self.p
            if p0 is None:          # the clock has not started
                self.t = t1
                continue
            p1 = self.clock.position(t1)
            while self.next < len(s.beat) and s.beat[self.next] < p1:
                i = self.next
                share = max(0.0, (s.beat[i] - p0) / (p1 - p0)) if p1 > p0 else 0.0
                events.append((t0 + share * BLOCK, int(s.kind[i]), int(s.a[i]), int(s.b[i])))
                self.next += 1
            if p1 == p0 and not self.silenced:      # held: let the notes and the pedal go so the pause is quiet
                events.append((t0, SILENCE, 0, 0))
            self.silenced = p1 == p0
            self.t, self.p = t1, p1
        return events


class WebHud(Hud):
    """The desktop HUD with the camera area left black (made transparent in `rgba`) for the browser's video, and
    without the genre and search keys' hint: the website has classical music only, and its page sends no letter
    keys."""

    genre_hint = None

    def _draw_video(self, screen, rect, image):
        pass


@dataclass
class CameraShape:
    shape: tuple        # (height, width), all Hud.draw needs of the camera image


class WebApp:
    """One per page. The browser calls `frame` for every tracked camera frame, `audio` on a timer, and `key`."""

    def __init__(self, fetch_score, fetch_score_now, now):
        self.now, self.fetch_score_now = now, fetch_score_now
        self.players, self.voices = [], 0
        player.load_track = self.load_track     # the first piece of a session loads directly (app.Session._play)
        self.session = Session(catalog=load_catalog(), make_player=self.make_player, loader=WebLoader(fetch_score))
        self.builder, self.trail, self.hud = MotionFrameBuilder(), WristTrail(), WebHud()
        self.camera = CameraShape((720, 1280))
        self.rgba = np.empty((HEIGHT, WIDTH, 4), np.uint8)
        self.last_state = None

    def load_track(self, track):
        if not score_path(track).exists():
            self.fetch_score_now(int(track.name))
        return read_score(track)

    def make_player(self, score, clock):
        self.voices += 1
        web_player = WebPlayer(score, clock, self.now, self.voices)
        self.players.append(web_player)
        return web_player

    def set_camera(self, width, height):
        self.camera = CameraShape((height, width))
        x0, y0, x1, y1 = video_rect(self.camera.shape)
        return [x0, y0, x1, y1]

    def frame(self, t, landmarks_json):
        """One camera frame: landmarks (tracker.landmarks_dict as JSON) seen at time t (s, the browser's clock).
        Returns the screen as HEIGHT x WIDTH x 4 RGBA, transparent where the camera image goes."""
        session = self.session
        frame = self.builder.update(t, json.loads(landmarks_json))
        self.trail.update(frame)
        tempo = session.update(frame)
        self.builder.keep_off = session.hand_kept_off
        if session.state != self.last_state:
            print(f'{t:8.1f} s  {session.state:<10} {session.message(tempo)[0]}')
            self.last_state = session.state
        self.hud.update(session, frame, tempo)
        screen = self.hud.draw(session, tempo, self.camera, self.trail)
        # OpenCV, not numpy channel by channel: 1 ms against 14 in the browser's Python
        cv2.cvtColor(screen, cv2.COLOR_BGR2RGBA, dst=self.rgba)
        x0, y0, x1, y1 = video_rect(self.camera.shape)
        alpha = cv2.cvtColor(screen[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        cv2.threshold(alpha, 0, 255, cv2.THRESH_BINARY, dst=alpha)      # the black camera area: transparent
        self.rgba[y0:y1, x0:x1, 3] = alpha
        return self.rgba

    def audio(self, until):
        """The music due before `until`, as a flat list [voice, time, kind, a, b, ...] (kinds: player.NOTE_OFF,
        CONTROL, NOTE_ON, SILENCE, STOP), and the volume. Stopped players send STOP once and are dropped."""
        out = []
        for web_player in list(self.players):
            for t, kind, a, b in web_player.render(until):
                out += [web_player.voice, t, kind, a, b]
            if web_player.stopped:
                out += [web_player.voice, self.now(), STOP, 0, 0]
                self.players.remove(web_player)
        current = self.session.player
        return out, (current.volume if current is not None else 1.0)

    def key(self, name, t):
        self.session.key(name, t)


assert (NOTE_OFF, CONTROL, NOTE_ON) == (0, 1, 2)    # main.js uses these numbers
