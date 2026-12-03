"""Data passed between tracking, rhythm, gestures, the app, and the player."""

from dataclasses import dataclass, field


@dataclass
class MotionFrame:
    """One tracked frame in the conductor's view: x grows to the conductor's right, y grows upward."""
    t: float                                  # seconds, monotonic clock
    wrist: tuple[float, float] | None         # conducting hand
    head: tuple[float, float] | None
    hands: dict = field(default_factory=dict)  # MediaPipe hand label -> 21 (x, y, z) image-space landmarks
    shoulder: tuple[float, float] | None = None  # shoulder on the conducting hand's side
    side: str | None = None                   # the conducting hand, 'left' or 'right' (the person's own)
    forearms: dict = field(default_factory=dict)  # 'left'/'right' -> (elbow, wrist), each (x, y) with y up; both seen
    wrists: dict = field(default_factory=dict)    # 'left'/'right' -> pose wrist (x, y) in image space, if inside the
                                                  # image: follows a fast hand the hand model loses to motion blur


@dataclass
class BeatEvent:
    t: float
    strength: float      # stroke size: farthest the hand was from the beat point since the previous beat
    is_downbeat: bool
    drop: float = 0.0    # how far the hand fell into this beat; the downbeat has the biggest drop of its bar
    sway: float | None = None  # which way the whole stroke into this beat went sideways (+ to the conductor's right):
                               # mean x over its second half minus mean x over its first half; None for a first beat
    error: float | None = None  # s after (+) or before (-) the predicted grid beat it was matched to; None when it
                                # started or restarted the grid


@dataclass
class TempoState:
    bpm: float           # in 6/8, counts eighth notes (6 per bar)
    phase: float         # 0..1 position within the current beat
    beat_in_bar: int
    meter: str | None    # '2/4', '3/4', '4/4', '6/8'
    next_beat_t: float   # predicted
    locked: bool


@dataclass
class Command:
    name: str            # 'louder', 'softer', 'tempo_up', 'stop', ...
    value: float | None
    t: float
