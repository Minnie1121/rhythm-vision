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
