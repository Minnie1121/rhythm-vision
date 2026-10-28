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
