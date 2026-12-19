"""Export every playable catalog piece of every genre as a small score file the web version loads
(web/scores/<n>.npz), the catalog itself (web/catalog.csv; data/ is not in the repo), the pinyin of the Chinese names
(web/pinyin.json, for search) and the drum notes the grooves use (web/drum_notes.json, for web/export_drums.py).

The browser has no MIDI data and parsing MIDI there would be slow, so each piece's Score (player.py) is saved once
here. Classical rows keep their catalog row number as the file name; a pop or drum row whose score is identical to an
earlier row's (POP909 songs are in the catalog in 4/4 and in 2/4) shares that row's file. The catalog's `score` column
names each row's file. Drum grooves are saved once, not looped: the browser loops them (player.loop_groove).

Run it again only when the catalog or score_from_midi changes (a few minutes for pop and drums, about 7 for
classical; files already there are kept):

    python web/export_scores.py
"""

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from catalog import load_catalogs  # noqa: E402
from config import METERS, TEMPO_RANGE  # noqa: E402
from player import DRUM_CHANNEL, load_track  # noqa: E402
from search import display_name, has_cjk, pinyin  # noqa: E402

OUT = ROOT / 'web/scores'


def playable(catalog):
    """The rows pick_tracks can ever return: a meter we conduct, a typical tempo inside the conducting range."""
    low, high = TEMPO_RANGE
    return catalog[catalog.meter.isin(METERS) & catalog.bpm.between(low, high)]


def score_bytes(score):
    arrays = dict(beat=score.beat, kind=score.kind.astype(np.uint8), a=score.a.astype(np.uint8),
                  b=score.b.astype(np.uint8), end=score.end)
    if score.channel is not None and np.any(score.channel != 0):
        arrays['channel'] = score.channel.astype(np.uint8)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def score_digest(score):
    """Equal for two scores the browser would play the same way (the meter comes from the catalog row)."""
    parts = [score.beat.astype(np.float64), score.kind, score.a, score.b, np.array([score.end], np.float64),
             score.channel if score.channel is not None else np.zeros(0)]
    return hashlib.sha1(b'|'.join(np.ascontiguousarray(p).tobytes() for p in parts)).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    catalog = load_catalogs()
    rows = playable(catalog)
    catalog['score'] = -1
    seen, drum_notes = {}, set()        # content hash -> file number; GM drum notes heard
    for n, (index, track) in enumerate(rows.iterrows(), 1):
        path = OUT / f'{index}.npz'
        if track.genre == 'classical':
            catalog.loc[index, 'score'] = index
            if not path.exists():
                path.write_bytes(score_bytes(load_track(track)))
            continue
        score = load_track(track, loop=False)
        if track.genre == 'drums':
            drum_notes |= set(score.a[(score.kind == 2) & (score.channel == DRUM_CHANNEL)].tolist())
        data = score_bytes(score)
        digest = score_digest(score)
        if digest in seen:
            catalog.loc[index, 'score'] = seen[digest]
            continue
        seen[digest] = index
        catalog.loc[index, 'score'] = index
        if not path.exists() or path.read_bytes() != data:
            path.write_bytes(data)
        if n % 200 == 0:
            print(f'{n}/{len(rows)}', flush=True)
    catalog.to_csv(ROOT / 'web/catalog.csv', index=False)

    # Search shows and matches Chinese names by their pinyin; the browser has no pypinyin, so it reads this table
    names = {display_name(v) for col in ('composer', 'title') for v in rows[col]}
    table = {name: pinyin(name) for name in sorted(names) if has_cjk(name)}
    (ROOT / 'web/pinyin.json').write_text(json.dumps(table, ensure_ascii=False, indent=0, sort_keys=True))
    (ROOT / 'web/drum_notes.json').write_text(json.dumps(sorted(int(x) for x in drum_notes)))
    used = set(catalog.score[catalog.score >= 0])
    print(f'{len(rows)} playable rows, {len(used)} score files, {len(table)} Chinese names, '
          f'{len(drum_notes)} drum notes')


if __name__ == '__main__':
    main()
