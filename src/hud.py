"""The app's screen in the arcade look (UI.md): the camera in its own box at the top left with the wrist trail on it,
the title, conducting pattern, volume and gesture hints on the right, and live tempo, meter and timing panels along
the bottom. Drawing only: it reads the Session and changes nothing it does.

Text uses the bundled pixel fonts in assets/fonts (Press Start 2P for labels, VT323 for numbers; both SIL Open Font
License), drawn with Pillow without smoothing and cached, since the same strings repeat every frame.
"""

from collections import deque
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import BEATS_PER_BAR, FADER_MAX, METERS, ROOT

WIDTH, HEIGHT = 1280, 720
FONTS = ROOT / 'assets/fonts'
LABEL, NUMBER = 'PressStart2P-Regular.ttf', 'VT323-Regular.ttf'


def _bgr(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return b, g, r


BACKGROUND, PANEL, CAMERA_AREA, GRID = _bgr('#0b0820'), _bgr('#120c2c'), _bgr('#1b1442'), _bgr('#221a4e')
DIM, LAVENDER, PINK, MINT = _bgr('#3a2f72'), _bgr('#b9a6ff'), _bgr('#ff8fc7'), _bgr('#7cf5c4')
AXIS = _bgr('#7a6ab8')
SCANLINE = 0.82         # brightness of every third row
BUTTER, WHITE, SHADOW, BUTTER_SHADOW = _bgr('#ffe66d'), _bgr('#f4f0ff'), _bgr('#4a2a8a'), _bgr('#8a5a00')

# Layout (pixels of the 1280 x 720 screen)
VIDEO_BOX = (16, 16, 904, 484)          # the camera image is fitted inside, keeping its shape
SIDE = 936                              # left edge of the right-hand column
HINT_HEIGHT, HINT_STEP = 24, 36         # gesture hint chips, stacked up from the bottom of the camera box
# The pattern card reaches down to above three hint chips, so the lowest chip lines up with the camera box's border
CARD = (SIDE, 96, 1164, VIDEO_BOX[3] + 1 - HINT_HEIGHT - 2 * HINT_STEP - 28)
PATTERN_CENTER, PATTERN_SIZE = (1050, 244), 70
CAPSULE = (1200, 96, 1236, 332)         # volume (36 x 236, as in the mockup)
TEMPO_PANEL, METER_PANEL, TIMING_PANEL = (24, 524, 640, 700), (668, 524, 932, 700), (960, 524, 1256, 700)
GRAPH = (204, 560, 620, 684)            # tempo graph inside the tempo panel

HISTORY = 15.0          # s of tempo history shown
SAMPLE = 0.1            # s between tempo samples
ERRORS = 20             # beats in the timing panel
ON_BEAT = 0.04          # s: beats closer than this to the grid count as on the beat
ERROR_RANGE = 0.05      # s drawn above and below the line (bigger errors are drawn at the edge)
SHARE_SMOOTHING = 0.15  # share of the gap to the new meter confidence closed per frame

# Beat points of each meter's pattern as drawn (x to the right, y down, size about 1), after
# reference/conducting_patterns.png; the hand rebounds between beats and rises to the top after the last one
PATTERN_POINTS = {
    '2/4': [(0.0, 0.9), (0.55, 0.55)],
    '3/4': [(0.0, 0.9), (0.85, 0.55), (0.4, 0.05)],
    '4/4': [(0.0, 0.9), (-0.9, 0.45), (0.9, 0.5), (0.45, 0.05)],
    '6/8': [(0.0, 0.9), (-0.35, 0.72), (-0.7, 0.62), (0.35, 0.72), (0.7, 0.62), (0.4, 0.1)],
}

STATUS = {'idle': 'RAISE HAND + HOLD STILL', 'ready': 'START CONDUCTING', 'paused': 'PAUSED'}
HINTS = {
    'idle': ['RAISE HAND = START', 'CROSS ARMS = RESET'],
    'ready': ['CONDUCT TO BEGIN', 'CROSS ARMS = RESET'],
    'conducting': ['OPEN PALM/ENTER = PLAY', 'KEY 2 3 4 6 = PICK METER', 'CROSS ARMS = RESET'],
    'playing': ['OPEN PALM = PAUSE', 'FIST + SLIDE = VOLUME', 'CROSS ARMS = STOP'],
    'paused': ['OPEN PALM = RESUME', 'CROSS ARMS = STOP'],
}


def pattern_point(meter, beat, phase):
    """Where the hand is in `meter`'s pattern `phase` (0-1) of the way from beat `beat` (0-based) to the next, in the
    units of PATTERN_POINTS: an eased glide between the beat points plus a rebound arc, tall after the last beat."""
    points = PATTERN_POINTS[meter]
    n = len(points)
    (x0, y0), (x1, y1) = points[beat % n], points[(beat + 1) % n]
    eased = 2 * phase * phase if phase < 0.5 else 1 - (2 - 2 * phase) ** 2 / 2
    arc = 1.75 if beat % n == n - 1 else 0.42
    return x0 + (x1 - x0) * eased, y0 + (y1 - y0) * eased - np.sin(np.pi * phase) * arc


@lru_cache(maxsize=None)
def pattern_dots(meter, spacing=7.0):
    """Evenly spaced points (`spacing` pixels apart) along one bar of `meter`'s pattern, for a dotted line."""
    cx, cy = PATTERN_CENTER
    dense = np.array([pattern_point(meter, beat, phase) for beat in range(BEATS_PER_BAR[meter])
                      for phase in np.linspace(0, 1, 101)[:-1]]) * PATTERN_SIZE + (cx, cy)
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    marks = np.arange(0.0, along[-1], spacing)
    return [(int(np.interp(m, along, dense[:, 0])), int(np.interp(m, along, dense[:, 1]))) for m in marks]


@lru_cache(maxsize=None)
def _font(name, size):
    path = FONTS / name
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default(size)


@lru_cache(maxsize=2048)
def _mask(text, font, size):
    """Pixels covered by `text`, from the top of its line box."""
    face = _font(font, size)
    ascent, descent = face.getmetrics()
    image = Image.new('L', (max(1, int(np.ceil(face.getlength(text)))), ascent + descent))
    draw = ImageDraw.Draw(image)
    draw.fontmode = '1'         # no smoothing: crisp pixels
    draw.text((0, 0), text, fill=255, font=face)
    return np.array(image) > 127


def text_width(text, size, font=LABEL):
    return _mask(text, font, size).shape[1]


def put_text(screen, text, x, y, size, color, font=LABEL, align='left', shadow=None):
    """Draw `text` with the top of its line box at y; `align` is where x is: left, center or right."""
    mask = _mask(text, font, size)
    h, w = mask.shape
    x -= {'left': 0, 'center': w // 2, 'right': w}[align]
    if shadow is not None:
        offset = max(2, size // 24)
        _paint(screen, mask, x + offset, y + offset, shadow)
    _paint(screen, mask, x, y, color)
    return w


def _paint(screen, mask, x, y, color):
    h, w = mask.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, screen.shape[1]), min(y + h, screen.shape[0])
    if x1 > x0 and y1 > y0:
        screen[y0:y1, x0:x1][mask[y0 - y:y1 - y, x0 - x:x1 - x]] = color


def fit_text(text, width, size, font=LABEL):
    """`text` cut short with '..' to fit `width` pixels."""
    if text_width(text, size, font) <= width:
        return text
    while text and text_width(text + '..', size, font) > width:
        text = text[:-1]
    return text + '..'


def pixel_box(screen, box, fill, edge, thickness=4):
    """A filled box with a border of four separate bars, which leaves notched corners like a pixel-art frame."""
    x0, y0, x1, y1 = box
    screen[y0:y1, x0:x1] = fill
    t = thickness
    screen[y0 - t:y0, x0:x1] = edge
    screen[y1:y1 + t, x0:x1] = edge
    screen[y0:y1, x0 - t:x0] = edge
    screen[y0:y1, x1:x1 + t] = edge


def square(screen, center, size, color, thickness=-1):
    x, y, half = int(center[0]), int(center[1]), size // 2
    cv2.rectangle(screen, (x - half, y - half), (x - half + size - 1, y - half + size - 1), color, thickness)


def video_rect(image_shape):
    """Where the camera image goes: as large as fits in VIDEO_BOX with its own shape, centered."""
    x0, y0, x1, y1 = VIDEO_BOX
    h, w = image_shape[:2]
    scale = min((x1 - x0) / w, (y1 - y0) / h)
    vw, vh = int(w * scale), int(h * scale)
    left, top = x0 + (x1 - x0 - vw) // 2, y0 + (y1 - y0 - vh) // 2
    return left, top, left + vw, top + vh


def meter_label(meter):
    return meter or '?'


class Hud:
    """Keeps the few seconds of history the panels show, and draws the screen. Call `update` once per frame after
    Session.update, then `draw`."""

    def __init__(self):
        self.tempo = deque()                # (t, BPM shown or None), every SAMPLE s
        self.beats = deque()                # (t, BPM, downbeat) of accepted beats
        self.errors = deque(maxlen=ERRORS)  # timing errors of the latest beats, s
        self.shares = dict.fromkeys(METERS, 0.0)
        self.next_sample = None
        self.t = None
        self._background, self._background_rect = None, None

    @staticmethod
    def bpm(session, tempo):
        """The tempo the screen shows: the music's while it plays, else the conductor's, else None."""
        if session.state in ('playing', 'paused'):
            return 60 / session.clock.grid[2]
        return tempo.bpm if tempo is not None else None

    @staticmethod
    def meter(session):
        if session.state in ('playing', 'paused'):
            return session.meter
        return session.tracker.meter_name if session.tracker is not None else None

    def update(self, session, frame, tempo):
        t = self.t = frame.t
        bpm = self.bpm(session, tempo)
        for beat in session.beats:
            self.beats.append((beat.t, bpm, beat.is_downbeat))
            if beat.error is not None:
                self.errors.append(beat.error)
        if self.next_sample is None or t >= self.next_sample:
            self.tempo.append((t, bpm))
            self.next_sample = t + SAMPLE
        while self.tempo and self.tempo[0][0] < t - HISTORY:
            self.tempo.popleft()
        while self.beats and self.beats[0][0] < t - HISTORY:
            self.beats.popleft()
        scores = session.tracker.meter.scores() if session.tracker is not None else {}
        total = sum(max(0.0, s[0]) for s in scores.values())
        for meter in METERS:
            target = max(0.0, scores[meter][0]) / total if meter in scores and total > 0 else 0.0
            self.shares[meter] += SHARE_SMOOTHING * (target - self.shares[meter])

    # ---- drawing ----

    def draw(self, session, tempo, image, trail):
        """The whole screen (HEIGHT x WIDTH BGR) for this frame. `image` is the camera image (None in a replay),
        `trail` the app's visuals.WristTrail."""
        rect = video_rect(image.shape if image is not None else (720, 1280))
        if self._background is None or rect != self._background_rect:
            self._background, self._background_rect = self._make_background(rect), rect
        screen = self._background.copy()
        self._draw_video(screen, rect, image)
        self._draw_trail(screen, rect, trail, session, tempo)
        self._draw_now_playing(screen, rect, session)
        self._draw_side(screen, session, tempo)
        self._draw_tempo(screen, session, tempo)
        self._draw_meter(screen, session)
        self._draw_timing(screen)
        return screen

    def _make_background(self, rect):
        screen = np.empty((HEIGHT, WIDTH, 3), np.uint8)
        screen[:] = BACKGROUND
        screen[:500] = CAMERA_AREA
        screen[:500:8] = GRID
        screen[:500, ::8] = GRID
        x0, y0, x1, y1 = rect
        pixel_box(screen, (x0, y0, x1, y1), (0, 0, 0), LAVENDER)
        x = SIDE - 4 + put_text(screen, 'RHYTHM', SIDE - 4, 24, 16, PINK, shadow=SHADOW)
        put_text(screen, 'VISION', x + 14, 24, 16, MINT, shadow=SHADOW)
        pixel_box(screen, CARD, PANEL, LAVENDER)
        for box in (TEMPO_PANEL, METER_PANEL, TIMING_PANEL):
            pixel_box(screen, box, PANEL, LAVENDER)
        put_text(screen, 'TEMPO - LAST 15 SEC', GRAPH[0], 538, 8, LAVENDER)
        put_text(screen, 'METER?', METER_PANEL[0] + 16, 538, 8, LAVENDER)
        put_text(screen, 'ON THE BEAT?', TIMING_PANEL[0] + 16, 538, 8, LAVENDER)
        put_text(screen, 'EARLY ^   LATE v', TIMING_PANEL[0] + 16, 682, 8, LAVENDER)
        for i, meter in enumerate(METERS):
            put_text(screen, meter, 715 + 62 * i, 672, 8, LAVENDER, align='center')
        for x in range(TIMING_PANEL[0] + 16, TIMING_PANEL[2] - 12, 8):
            screen[618:620, x:x + 4] = LAVENDER
        # Scanlines on the fixed parts (the camera image gets its own; the live drawings stay crisp)
        screen[::3] = (screen[::3] * SCANLINE).astype(np.uint8)
        return screen

    def _draw_video(self, screen, rect, image):
        x0, y0, x1, y1 = rect
        if image is None:
            put_text(screen, 'NO CAMERA (REPLAY)', (x0 + x1) // 2, (y0 + y1) // 2 - 8, 16, DIM, align='center')
            return
        view = cv2.resize(cv2.flip(image, 1), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)  # AREA: 4 ms more
        tint = np.empty_like(view)
        tint[:] = CAMERA_AREA
        view = cv2.addWeighted(view, 0.82, tint, 0.18, 0)
        view[::3] = (view[::3] * SCANLINE).astype(np.uint8)
        screen[y0:y1, x0:x1] = view

    def _draw_trail(self, screen, rect, trail, session, tempo):
        """The wrist's last second as pixel squares, faint and small to bright and big, a butter-yellow square at the
        wrist, and a pink ring that flashes on each beat of the tempo grid (bigger on the downbeat)."""
        x0, y0, x1, y1 = rect
        points = [None if p is None else (x0 + 8 * round(p[0] * (x1 - x0) / 8), y0 + 8 * round(p[1] * (y1 - y0) / 8))
                  for _, p in trail.path]
        n = len(points)
        for i, p in enumerate(points[:-1]):
            if p is not None and x0 <= p[0] < x1 and y0 <= p[1] < y1:
                share = (i + 1) / n
                color = tuple(int(d + (k - d) * share) for d, k in zip(DIM, PINK))
                square(screen, p, 6 + int(4 * share), color)
        if not points or points[-1] is None:
            return
        wrist = points[-1]
        if tempo is not None and session.state != 'idle':
            period = 60 / tempo.bpm
            downbeat = tempo.beat_in_bar == 1
            flash = np.exp(-5 * tempo.phase * period) * (1.0 if downbeat else 0.55)
            if flash > 0.05:
                size = int(20 + (60 if downbeat else 40) * flash)
                color = tuple(int(c * min(1.0, 0.3 + flash)) for c in PINK)
                square(screen, wrist, size, color, 4)
        square(screen, wrist, 22, SHADOW)
        square(screen, wrist, 18, BUTTER)

    def _draw_side(self, screen, session, tempo):
        state = session.state
        if state == 'conducting':
            meter = session.tracker.meter_name
            status = f'HEARD {meter}' if meter else 'FINDING THE PULSE...'
        elif state == 'playing':
            status = 'FOLLOWING YOUR BEAT' if session.following else 'TEMPO HELD: CONDUCT STEADY'
        else:
            status = STATUS[state]
        put_text(screen, '> ' + status, SIDE - 4, 56, 8, MINT)
        self._draw_pattern(screen, session, tempo)
        if session.player is not None:
            self._draw_volume(screen, session.player.volume, session.fader.engaged)
        hints = HINTS[state]
        # The last chip's outer edge (its 3-pixel border) level with the camera box's (4-pixel border)
        y = VIDEO_BOX[3] + 1 - HINT_HEIGHT - (len(hints) - 1) * HINT_STEP
        for hint in hints:
            w = text_width(hint, 8)
            pixel_box(screen, (SIDE, y, SIDE + w + 20, y + HINT_HEIGHT), PANEL, PINK, 3)
            put_text(screen, hint, SIDE + 10, y + 8, 8, WHITE)
            y += HINT_STEP

    def _draw_now_playing(self, screen, rect, session):
        """The track along the bottom of the camera box, where a long title has room."""
        if session.track is None:
            return
        x0, _, x1, y1 = rect
        pixel_box(screen, (x0 + 16, y1 - 46, x1 - 16, y1 - 14), PANEL, LAVENDER, 3)
        put_text(screen, 'NOW PLAYING', x0 + 28, y1 - 34, 8, LAVENDER)
        width = x1 - 16 - (x0 + 140) - 12
        title = fit_text(f'{session.track.composer}: {session.track.title}', width, 24, NUMBER)
        put_text(screen, title, x0 + 140, y1 - 44, 24, BUTTER, NUMBER)

    def _draw_pattern(self, screen, session, tempo):
        """The pattern of the meter in use, dotted, with its beat numbers and a square where the beat grid says the
        hand should be now; '?' while no meter is found."""
        meter = self.meter(session)
        put_text(screen, f'CONDUCT {meter_label(meter)}', CARD[0] + 12, CARD[1] + 12, 8, LAVENDER)
        if meter is None:
            put_text(screen, '?', PATTERN_CENTER[0], PATTERN_CENTER[1] - 40, 64, DIM, NUMBER, align='center')
            return
        for p in pattern_dots(meter):
            square(screen, p, 3, LAVENDER)
        beat, phase = self._bar_position(session, tempo, meter)
        cx, cy = PATTERN_CENTER
        for i, (x, y) in enumerate(PATTERN_POINTS[meter]):
            color = BUTTER if beat is not None and i == beat else LAVENDER
            put_text(screen, str(i + 1), int(cx + x * PATTERN_SIZE) + 8, int(cy + y * PATTERN_SIZE) - 10, 22, color,
                     NUMBER)
        if beat is not None:
            x, y = pattern_point(meter, beat, phase)
            square(screen, (cx + x * PATTERN_SIZE, cy + y * PATTERN_SIZE), 12, BUTTER)

    def _bar_position(self, session, tempo, meter):
        """(0-based beat in the bar, phase in the beat) for the pattern dot: from the music while it plays (its beat 0
        is a downbeat), else from the tracker's beat grid once it knows the downbeat; (None, None) otherwise."""
        per_bar = BEATS_PER_BAR[meter]
        if session.state in ('playing', 'paused') and session.clock.offset is not None:
            position = session.clock.grid_position(self.t) - session.clock.offset
            return int(np.floor(position)) % per_bar, float(position % 1)
        if tempo is not None and tempo.beat_in_bar and tempo.meter == meter:
            return tempo.beat_in_bar - 1, tempo.phase
        return None, None

    def _draw_volume(self, screen, volume, engaged):
        """As in the Arcade mockup: a white capsule outline with a ball at the volume's height, a speaker icon and the
        volume as 0-100 of the range below it. The outline turns pink while the fist holds the volume."""
        x0, y0, x1, y1 = CAPSULE
        r = (x1 - x0) // 2
        cx = x0 + r
        outline = PINK if engaged else WHITE
        cv2.ellipse(screen, (cx, y0 + r), (r, r), 0, 180, 360, outline, 4)
        cv2.ellipse(screen, (cx, y1 - r), (r, r), 0, 0, 180, outline, 4)
        cv2.line(screen, (x0, y0 + r), (x0, y1 - r), outline, 4)
        cv2.line(screen, (x1, y0 + r), (x1, y1 - r), outline, 4)
        share = min(volume / FADER_MAX, 1.0)
        low, high = y1 - 12, y0 + 12                    # the ball's center at silent and at the loudest
        cv2.circle(screen, (cx, int(low - (low - high) * share)), 12, WHITE, -1)
        y = y1 + 20                                     # speaker: a box, a cone and two sound bars
        cv2.fillPoly(screen, [np.array([[cx - 12, y - 4], [cx - 6, y - 4], [cx + 2, y - 11], [cx + 2, y + 11],
                                        [cx - 6, y + 4], [cx - 12, y + 4]], np.int32)], WHITE)
        cv2.rectangle(screen, (cx + 8, y - 4), (cx + 9, y + 3), WHITE, -1)
        cv2.rectangle(screen, (cx + 13, y - 7), (cx + 14, y + 6), WHITE, -1)
        put_text(screen, f'{100 * share:.0f}', cx, y + 16, 22, WHITE, NUMBER, align='center')

    def _draw_tempo(self, screen, session, tempo):
        """The big BPM number and the stepped tempo line of the last HISTORY s, with a square on every beat."""
        bpm = self.bpm(session, tempo)
        # Centered between the panel's left edge and the graph's axis labels, so the space on both sides is equal
        labels = GRAPH[0] - 6 - text_width('100', 18, NUMBER)
        mid = (TEMPO_PANEL[0] + labels) // 2
        put_text(screen, '---' if bpm is None else f'{bpm:.0f}', mid, 538, 96, BUTTER, NUMBER, align='center',
                 shadow=BUTTER_SHADOW)
        put_text(screen, 'BPM', mid, 624, 32, BUTTER, NUMBER, align='center')
        if tempo is not None and tempo.locked:
            put_text(screen, 'STEADY', mid, 662, 22, MINT, NUMBER, align='center')
        values = [b for _, b in self.tempo if b is not None]
        if not values:
            return
        gx0, gy0, gx1, gy1 = GRAPH
        lo = 20 * np.floor((min(values) - 10) / 20)
        hi = max(lo + 60, 20 * np.ceil((max(values) + 10) / 20))

        def x_of(t):
            return int(gx1 - (self.t - t) / HISTORY * (gx1 - gx0))

        def y_of(b):
            return int(4 * round((gy1 - (b - lo) / (hi - lo) * (gy1 - gy0)) / 4))

        for level in np.arange(lo + 20, hi, 20):
            y = y_of(level)
            for x in range(gx0, gx1, 10):
                screen[y:y + 2, x:x + 4] = DIM
            put_text(screen, f'{level:.0f}', gx0 - 6, y - 10, 18, AXIS, NUMBER, align='right')
        previous = None
        for t, b in self.tempo:
            point = None if b is None else (x_of(t), y_of(b))
            if point is not None and previous is not None:
                cv2.line(screen, previous, (point[0], previous[1]), BUTTER, 3)
                cv2.line(screen, (point[0], previous[1]), point, BUTTER, 3)
            previous = point
        for t, b, downbeat in self.beats:
            if b is not None and t >= self.t - HISTORY:
                square(screen, (x_of(t), y_of(b)), 10 if downbeat else 7, MINT if downbeat else PINK)

    def _draw_meter(self, screen, session):
        """Ten blocks per meter, lit by its share of the meter confidence; the chosen meter in mint."""
        chosen = self.meter(session)
        for i, meter in enumerate(METERS):
            x = 692 + 62 * i
            lit = min(10, round(20 * self.shares[meter]))
            for block in range(10):
                y = 652 - 10 * block
                if block < lit:
                    cv2.rectangle(screen, (x, y), (x + 45, y + 7), MINT if meter == chosen else LAVENDER, -1)
                else:
                    cv2.rectangle(screen, (x, y), (x + 45, y + 7), DIM, 1)
        if session.state in ('playing', 'paused'):
            status = f'PLAYING {chosen}'
        else:
            status = f'LOCKED {chosen}' if chosen else 'LISTENING...'
        put_text(screen, status, METER_PANEL[2] - 12, 532, 22, MINT, NUMBER, align='right')

    def _draw_timing(self, screen):
        """The latest beats against the beat grid: above the line early, below late; mint within ON_BEAT, else pink."""
        if not self.errors:
            return
        x0, x1 = TIMING_PANEL[0] + 24, TIMING_PANEL[2] - 16
        step = (x1 - x0) / ERRORS
        for i, error in enumerate(self.errors):
            y = 619 + 50 * float(np.clip(error / ERROR_RANGE, -1, 1))
            square(screen, (x0 + step * i, y), 8, MINT if abs(error) <= ON_BEAT else PINK)
        mean = 1000 * float(np.mean(np.abs(self.errors)))
        put_text(screen, f'±{mean:.0f}ms', TIMING_PANEL[2] - 12, 532, 22, MINT, NUMBER, align='right')
