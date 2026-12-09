"""Shared application settings."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
GESTURES_DIR = ROOT / 'data/gestures'

METERS = ('2/4', '3/4', '4/4', '6/8')
BEATS_PER_BAR = {'2/4': 2, '3/4': 3, '4/4': 4, '6/8': 6}  # 6/8 is conducted in 6 (slow pattern only)

# Tracking
MIN_VISIBILITY = 0.5        # pose landmarks below this are treated as missing
HAND_PICK_WINDOW = 1.0      # seconds of motion compared when choosing the conducting hand
HAND_PICK_MARGIN = 1.5      # the other hand must move this many times more to take over
HAND_PICK_MIN_MOVE = 0.1    # image units of path within HAND_PICK_WINDOW the other hand needs to take over
HAND_DUPLICATE = 0.1        # image units: the other wrist this close to the conducting one is the same hand
HAND_SEEN = 1.0             # s: the conducting wrist counts only if MediaPipe's hand model saw that hand this recently.
                            # The pose model always places a wrist, even out of view; the hand model only reports a hand
                            # it sees, but loses it in about half the frames near a fast beat (motion blur), so one
                            # sighting in the last second is required, not one per frame (Nov 17: blocks 3 of 10,997
                            # conducting frames on the recordings)
HAND_ON_WRIST = 0.08        # image units: a hand-model hand this close to the pose wrist is that wrist's hand
MAX_WRIST_MISSING = 0.2    # takes missing the wrist (lost, or outside the image) in more of their conducting frames
                            # are left out of the benchmark

# One Euro filter for the conducting wrist (normalized image units). Chosen on synthetic takes: a high beta keeps
# the bottom of each bounce on time (+2 ms mean vs unfiltered; beta 1 added 22 ms) and cuts jitter at rest by ~45%.
WRIST_MIN_CUTOFF = 3.0      # Hz
WRIST_BETA = 20.0
WRIST_D_CUTOFF = 1.0        # Hz

# Beat detection (rhythm.py)
BEAT_WINDOW = 0.1           # s of motion compared before and after a candidate beat
BEAT_PEAK_WINDOW = 0.12     # s: a beat must be the strongest turn within this distance
MIN_BEAT_INTERVAL = 0.25    # s between beats (240 BPM ceiling)
MIN_BEAT_STROKE = 0.015     # image units: the hand must drop at least this far into a beat
MIN_BEAT_SCORE = 0.02       # turn strength: mean speed (image units per s) scaled by how sharp the turn is
TRACK_GAP = 0.5             # s without a wrist after which the track and filter restart
TEMPO_RANGE = (40, 200)     # BPM; outside it a doubled or halved beat is assumed
TEMPO_BEATS = 4             # intervals in the median tempo estimate

# Tempo tracking (tempo.py): a phase-locked loop over detected beats
PLL_PHASE_GAIN = 0.5        # share of each beat's timing error applied to the beat grid
PLL_PERIOD_GAIN = 0.5       # share of the gap to the recent median beat interval closed at each beat
PLL_OUTLIER = 0.5           # beats farther than this share of a period from the grid are treated as extra. At 0.5
                            # every beat is matched to its nearest grid beat: conductors land beat 1 about 0.4 of a
                            # beat late, and at 0.4 the grid threw away 1 in 6 downbeats in 4/4 (1 in 5 in 6/8),
                            # which made the meter check pick 2/4 for 4/4 (Nov 17). Cost: a sudden tempo jump of more
                            # than about 20% no longer restarts the grid, so it takes a few more beats to follow
PLL_RESET_AFTER = 3         # consecutive extra beats after which the grid restarts (the tempo changed)
RESTART_BEATS = 5           # a restarted grid takes its period from the median interval of this many recent beats
LOCK_BEATS = 4              # locked when the tempo at this many consecutive beats ...
LOCK_TOLERANCE = 0.03       # ... stays within this share of their median

# Playback (player.py)
PLAYER_SAMPLE_RATE = 48000
PLAYER_BLOCK = 512          # samples per audio callback (about 11 ms)
PLAYER_GAIN = 0.8           # FluidSynth master gain (its default 0.2 is quiet)
PLAYER_LATENCY = 'low'      # sound card buffering asked of PortAudio; 'high' measured 192 ms on the team laptop
PLAYER_HOST_API = 'Windows WASAPI'  # used when present: 22 ms output latency vs 107 ms (MME, the default)
PLAYER_CORRECT_BEATS = 1.0  # the music closes a gap to the conductor's beat grid over this many beats
PLAYER_MAX_ERROR = 1.0      # beats: a bigger gap moves the music's anchor instead (it keeps playing from where it is)

PLAYER_LEAD_BEATS = 1.0     # the music's first note comes at least this many beats after it is confirmed

# App states (app.py)
START_HOLD = 0.5            # s the raised hand must be held still to start
NEW_TEMPO_HOLD = 1.0        # s the hand must be held still above the head to ask for a new tempo while playing. Dec 8:
                            # at 0.5 s it fired 1-3 times in each of Ruby's three Nov 26 sessions (recorded before the
                            # gesture existed: a hand at the face or hair)
START_STILL = 0.03          # image units: "still" means within this distance of its mean position
WRIST_GONE = 1.0            # s with the conducting wrist out of the image after which the music keeps its tempo
                            # and only a newly steady (locked) tempo from the returning wrist may change it

# Open-palm command (gestures.py): locks in the meter and tempo while conducting, pauses and resumes the music
PALM_EXTENDED = 1.15        # a straight finger's tip is at least this many times as far from the wrist as its middle joint
PALM_FAN = 24.0             # degrees between the index and little fingers: the fingers spread apart, not side by side
PALM_GAP = 5.0              # degrees at least between each pair of neighbouring fingers
PALM_UPRIGHT = 45.0         # degrees at most between the middle finger and straight up (the volume hand points sideways)
PALM_THUMB = 25.0           # degrees at least between the thumb and the index finger
PALM_HOLD = 0.4             # s the open palm must be held still
PALM_STILL = 0.04           # image units: "still" means within this distance of its mean position
PALM_BELOW_SHOULDER = 0.2   # image units: the palm's wrist may be at most this far below the shoulder
PALM_COOLDOWN = 1.0         # s after a command before the next one can fire
PALM_REARM = 0.3            # s the palm must be gone before it can fire again

# Volume slider (gestures.py, Nov 26: replaced the flat-hand lever, Ruby's choice): a fist of the free hand, held
# still to grab the volume where it is. While it stays closed, moving it to the person's right makes the music louder
# and to their left softer; opening it (or leaving the frame) lets go. The tempo is held while the volume is held
FIST_FOLDED = 1.0           # a curled finger's tip is no farther from the wrist than this many times its middle joint
FIST_FINGERS = 3            # curled fingers (of index to little) that make a fist: one may be misread when folded
FADER_HOLD = 0.3            # s the fist must be held still to grab the volume
FADER_SPAN = 0.8            # image widths of sideways travel for the whole volume range (0 to FADER_MAX). Nov 26, Ruby's
                            # first live session: at 0.4 small slides swung it end to end (to the top twice, nearly
                            # silent once, within seconds)
FADER_RELEASE = 0.5         # s without the fist after which the volume is let go. At 0.25, 3 of 6 grabs in that session
                            # let go and grabbed again within about 1 s: MediaPipe lost the closed hand for a moment
FADER_SETTLE = 1.0          # s after letting go during which the dropping hand still cannot conduct or move the tempo
FADER_MAX = 2.0             # loudest volume (1.0 is the normal level; loud chords clip above about 1.5)

# Picking another piece while playing or paused (gestures.py, Dec 3, Ruby's design): a V sign (index and middle
# fingers up and apart) of the free hand swiped to the person's right shows the next piece in line, to their left the
# previous one, silently while the current piece plays on; the V held still plays the shown piece, an open palm keeps
# the current one. The volume is held while picking, the tempo only while a V is up. Swipes, not a held drag, so the
# arm can rest meanwhile. Dec 8: in Ruby's Nov 26 sessions the conducting hand looked like a V on single frames, and
# with the tempo frozen it was allowed to swipe: the picker opened by itself 3 times and stayed open (up to 103 s),
# holding the tempo. Now the conducting hand never swipes, the V must be seen on several frames, and an unused picker
# closes by itself
V_SPREAD = 10.0             # degrees at least between the index and middle fingers (side by side is not a V)
SWIPE_DISTANCE = 0.12       # image widths the wrist must move sideways ...
SWIPE_TIME = 0.4            # ... within this many s
SWIPE_V_RECENT = 0.5        # s: the hand must have shown the V this recently (mid-swipe the fingers blur) ...
SWIPE_V_FRAMES = 3          # ... on at least this many frames (one misread frame is not a V)
PICK_TIMEOUT = 20.0         # s without a swipe after which the picker closes, keeping the current piece
SWIPE_COOLDOWN = 0.6        # s after a swipe during which the hand can come back without swiping back
PICK_HOLD = 1.0             # s the V must be held still to play the shown piece (longer than the pause before a swipe)

# Crossed forearms (gestures.py): back to Idle, as Esc
CROSS_HOLD = 0.5            # s the forearms must stay crossed

# Meter (meter.py)
METER_HISTORY_BARS = 4      # bars of each candidate meter compared
METER_MIN_BARS = 2          # complete bars needed before a meter is reported
METER_MIN_SEPARATION = 1.0  # downbeat drops must exceed the other beats' drops by this factor
METER_DIRECTION_STROKES = 12  # recent strokes whose sideways direction is compared (12 fits whole bars of every meter)
METER_DIRECTION_WEIGHT = 0.5  # a meter's drop separation is multiplied by this plus its direction score (0-1). Nov 23,
                              # 46 recordings: meter right when first reported 31 vs 29 from drops alone, at the end of
                              # the take 38 vs 36; 0.25 and 1.0 gave within 1 of that (offline prototype)
