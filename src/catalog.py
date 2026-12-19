"""Track catalog and picker: the meter and typical tempo of each piece, by genre.

Genres: classical (MAESTRO pieces annotated by ASAP), pop (POP909 songs) and drums (Groove MIDI grooves). Each has
its own catalog file; load_catalogs joins them with a `genre` column.

Tempos use the conductor's convention (config.BEATS_PER_BAR): in 6/8 the BPM counts eighth notes, 6 per bar, while
ASAP (and our POP909 and Groove beats, see music_data.py) mark 2 beats per bar in 6/8, so a 6/8 beat rate is
multiplied by 3.

Examples:
    python src/catalog.py                  # build data/music/catalog.csv and summarise it
    python src/catalog.py --genre drums    # the same for another genre (classical, pop or drums)
    python src/catalog.py 3/4 90           # the best tracks for 3/4 conducted at 90 BPM
    python src/catalog.py 3/4 90 --genre pop
"""

import functools
import sys

import numpy as np
import pandas as pd

from config import BEATS_PER_BAR, METERS, TEMPO_RANGE
from music_data import MUSIC_DIR, load_groove_beats, load_maestro_beats, load_pop909_beats


CATALOG_PATH = MUSIC_DIR / 'catalog.csv'
GENRES = ('classical', 'pop', 'drums')
GENRE_PATHS = {'classical': CATALOG_PATH, 'pop': MUSIC_DIR / 'catalog_pop.csv',
               'drums': MUSIC_DIR / 'catalog_drums.csv'}
GENRE_SEGMENTS = {'classical': load_maestro_beats, 'pop': load_pop909_beats, 'drums': load_groove_beats}
ASAP_BEATS_PER_BAR = {'2/4': 2, '3/4': 3, '4/4': 4, '6/8': 2}
STEADY = 0.1        # a beat interval within this share of the piece's median counts as steady


def catalog_row(segment):
    """One catalog row for an ASAP segment, or None if its meter is not one we conduct or changes partway."""
    meters = set(segment['time_signatures'].values())
    if len(meters) != 1 or (meter := meters.pop()) not in METERS:
        return None
    beats = np.asarray(segment['beats'])
    if len(beats) < 3:
        return None
    intervals = np.diff(beats)
    median = float(np.median(intervals))
    split = BEATS_PER_BAR[meter] // ASAP_BEATS_PER_BAR[meter]   # 3 in 6/8, else 1
    return {
        'composer': segment['composer'],
        'title': segment['title'],
        'midi_filename': segment['midi_filename'],
        'start': float(beats[0]),
        'end': float(beats[-1]),
        'meter': meter,
        'bpm': 60 / median * split,
        # Share of beats near the typical tempo: low for pieces with much rubato, fermatas or tempo changes
        'steady': float(np.mean(np.abs(intervals / median - 1) <= STEADY)),
        'bars': len(segment['downbeats']),
        'duration': float(beats[-1] - beats[0]),
    }


def build_catalog(segments=None, genre='classical'):
    """The catalog as a DataFrame, from a genre's segments (downloaded if not given)."""
    rows = [catalog_row(s) for s in (GENRE_SEGMENTS[genre]() if segments is None else segments)]
    return pd.DataFrame([r for r in rows if r is not None])


def load_catalog(path=CATALOG_PATH, genre='classical'):
    """Read the saved catalog of a genre, building and saving it first if needed."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        build_catalog(genre=genre).to_csv(path, index=False)
    return pd.read_csv(path)


def load_catalogs(genres=GENRES):
    """The catalogs of `genres` in one DataFrame with a `genre` column. Classical comes first and keeps its row
    numbers (the web version names its score files by them). A genre that cannot be downloaded is left out, with a
    warning, so the app still runs without it."""
    parts = []
    for genre in genres:
        try:
            parts.append(load_catalog(GENRE_PATHS[genre], genre).assign(genre=genre))
        except Exception as error:      # e.g. offline on the first run
            print(f'Leaving out the {genre} genre: {error}')
    return pd.concat(parts, ignore_index=True)


@functools.cache
def asap_segments():
    """ASAP segments, read once per run (reading the annotations takes about half a second)."""
    return tuple(load_maestro_beats())


@functools.cache
def genre_segments(genre):
    """The segments of a genre, read once per run."""
    return asap_segments() if genre == 'classical' else tuple(GENRE_SEGMENTS[genre]())


def track_segment(track, segments=None):
    """The segment (beats and downbeats) of a catalog row: same MIDI file, same first beat, and for a genre with
    two meters per piece (POP909 in 4/4 and 2/4) the same meter."""
    genre = getattr(track, 'genre', 'classical')
    if not isinstance(genre, str):      # a classical row read without the genre column
        genre = 'classical'
    for segment in genre_segments(genre) if segments is None else segments:
        if (segment['midi_filename'] == track.midi_filename and abs(segment['beats'][0] - track.start) < 1e-6
                and track.meter in segment['time_signatures'].values()):
            return segment
    raise KeyError(f'no {genre} segment for {track.midi_filename} in {track.meter} starting at {track.start}')


def pick_tracks(catalog, meter, bpm, n=5, bpm_range=TEMPO_RANGE, genre='classical'):
    """The n tracks of `genre` in `meter` whose typical tempo is closest to the conducted `bpm` (by ratio, so 10%
    faster and 10% slower count the same), steadier tracks first among equally close ones. Tracks whose typical tempo
    is outside the conducting range are left out (in 6/8 that is most fast pieces, which are conducted in 2), and
    each piece appears once, by its closest performance (MAESTRO has several performances of many pieces). A catalog
    without a genre column is taken as all of one genre."""
    low, high = bpm_range
    tracks = catalog[(catalog.meter == meter) & catalog.bpm.between(low, high)]
    if 'genre' in tracks.columns and genre is not None:
        tracks = tracks[tracks.genre == genre]
    tracks = tracks.copy()
    tracks['tempo_ratio'] = tracks.bpm / bpm
    tracks['distance'] = np.abs(np.log(tracks.tempo_ratio))
    tracks = tracks.sort_values(['distance', 'steady'], ascending=[True, False])
    return tracks.drop_duplicates(['composer', 'title']).head(n)


def main():
    args = sys.argv[1:]
    genre = 'classical'
    if '--genre' in args:
        i = args.index('--genre')
        genre, args = args[i + 1], args[:i] + args[i + 2:]
    catalog = load_catalog(GENRE_PATHS[genre], genre)
    if len(args) == 2:
        meter, bpm = args[0], float(args[1])
        picks = pick_tracks(catalog, meter, bpm)
        for _, t in picks.iterrows():
            print(f'{t.bpm:6.1f} BPM ({100 * (t.tempo_ratio - 1):+5.1f}%), steady {100 * t.steady:3.0f}%, '
                  f'{t.duration / 60:4.1f} min  {t.composer}: {t.title}')
        return
    low, high = TEMPO_RANGE
    print(f'{len(catalog)} tracks in {GENRE_PATHS[genre]}')
    for meter in METERS:
        m = catalog[catalog.meter == meter]
        usable = m[m.bpm.between(low, high)]
        print(f'{meter}: {len(m):3d} tracks, {len(usable):3d} within {low}-{high} BPM; '
              f'BPM median {m.bpm.median():5.1f} (10-90%: {m.bpm.quantile(0.1):5.1f}-{m.bpm.quantile(0.9):5.1f}); '
              f'steady median {100 * m.steady.median():.0f}%')


if __name__ == '__main__':
    main()
