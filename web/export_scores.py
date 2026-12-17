"""Export every playable catalog piece as a small score file the web version loads (web/scores/<catalog row>.npz),
and the catalog itself (web/catalog.csv; data/ is not in the repo, and the file names follow its row numbers).

The browser has no MAESTRO or ASAP data and parsing MIDI there would be slow, so each piece's Score (player.py) is
saved once here. Run it again only when the catalog or score_from_midi changes (about 7 minutes):

    python web/export_scores.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from catalog import load_catalog  # noqa: E402
from config import METERS, TEMPO_RANGE  # noqa: E402
from player import load_track  # noqa: E402

OUT = ROOT / 'web/scores'


def playable(catalog):
    """The rows pick_tracks can ever return: a meter we conduct, a typical tempo inside the conducting range."""
    low, high = TEMPO_RANGE
    return catalog[catalog.meter.isin(METERS) & catalog.bpm.between(low, high)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = load_catalog()
    catalog.to_csv(ROOT / 'web/catalog.csv', index=False)
    rows = playable(catalog)
    for n, (index, track) in enumerate(rows.iterrows(), 1):
        path = OUT / f'{index}.npz'
        if path.exists():
            continue
        score = load_track(track)
        np.savez_compressed(path, beat=score.beat, kind=score.kind.astype(np.uint8), a=score.a.astype(np.uint8),
                            b=score.b.astype(np.uint8), end=score.end)
        print(f'{n}/{len(rows)} {track.composer}: {track.title}', flush=True)


if __name__ == '__main__':
    main()
