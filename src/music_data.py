"""Dataset downloading and MIDI loop preparation ."""


# MAESTRO
import csv
import json
import shutil
import zipfile
from pathlib import Path

import pandas as pd


MUSIC_DIR = Path(__file__).resolve().parents[1] / 'data/music'
MAESTRO_DIR = MUSIC_DIR / 'maestro'

MAESTRO_REPO = 'projectlosangeles/maestro-v3.0.0'
MAESTRO_REVISION = 'aa2dcf05cf8a8d56197b7bd369408267de9eb14f'

ASAP_DIR = MUSIC_DIR / 'asap'
ASAP_REVISION = 'afc815c75c42e83a79c03feb6da8a35e77d4c6b8'
ASAP_URL = f'https://raw.githubusercontent.com/fosfrancesco/asap-dataset/{ASAP_REVISION}/'
# ASAP's cut performances begin 0.5 s before their listed `start`; measured against MAESTRO MIDI onsets
# (median beat-to-note error 2 ms with this correction, 260 ms without)
ASAP_CUT_LEAD_IN = 0.5


def download_maestro_midi(dest=MAESTRO_DIR):
    """Download MAESTRO MIDI and metadata from Hugging Face; return (csv_path, midi_root)."""
    from huggingface_hub import hf_hub_download
    dest = Path(dest)
    csv_path, zip_path = (
        Path(hf_hub_download(MAESTRO_REPO, name, repo_type='dataset',
                             revision=MAESTRO_REVISION, local_dir=dest))
        for name in ('maestro-v3.0.0.csv', 'maestro-v3.0.0-midi.zip')
    )
    midi_root = dest / 'maestro-v3.0.0'
    if not midi_root.is_dir():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(dest)
    return csv_path, midi_root


def download_maestro_audio(audio_filenames, dest=MAESTRO_DIR / 'audio'):
    """Fetch selected WAVs (CSV `audio_filename` values) from the 108 GB audio zip; return their paths.

    Only the requested entries are read from the remote zip, so the full archive is never downloaded.
    """
    from huggingface_hub import HfFileSystem
    dest = Path(dest)
    paths = [dest / name for name in audio_filenames]
    missing = [(name, path) for name, path in zip(audio_filenames, paths) if not path.is_file()]
    if missing:
        remote_zip = f'datasets/{MAESTRO_REPO}@{MAESTRO_REVISION}/maestro-v3.0.0.zip'
        with HfFileSystem().open(remote_zip, block_size=2**20) as f, zipfile.ZipFile(f) as z:
            for name, path in missing:
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix('.part')
                with z.open(f'maestro-v3.0.0/{name}') as src, open(partial, 'wb') as out:
                    shutil.copyfileobj(src, out)
                partial.replace(path)
    return paths


# ASAP: hand-annotated beats, downbeats, and meters for 519 MAESTRO performances
def download_asap(dest=ASAP_DIR):
    """Download ASAP metadata and annotations from GitHub; return (metadata_path, annotations_path)."""
    import httpx
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = [dest / 'metadata.csv', dest / 'asap_annotations.json']
    for path in paths:
        if not path.is_file():
            partial = path.with_suffix('.part')
            with httpx.stream('GET', ASAP_URL + path.name, follow_redirects=True) as r, open(partial, 'wb') as out:
                r.raise_for_status()
                for chunk in r.iter_bytes():
                    out.write(chunk)
            partial.replace(path)
    return tuple(paths)


def load_maestro_beats(dest=ASAP_DIR):
    """Return one dict per ASAP-annotated MAESTRO segment, with times in the MAESTRO recording's clock.

    ASAP sometimes cuts a MAESTRO recording (e.g. a fugue after its prelude); the cut's offset is added
    back so beats line up with the MAESTRO audio and MIDI. One recording can therefore have several segments.
    """
    metadata_path, annotations_path = download_asap(dest)
    annotations = json.loads(annotations_path.read_text())
    segments = []
    with open(metadata_path, newline='') as f:
        for row in csv.DictReader(f):
            if not row['maestro_audio_performance']:
                continue
            a = annotations[row['midi_performance']]
            offset = float(row['start']) - ASAP_CUT_LEAD_IN if row['start'] else 0.0
            segments.append({
                'audio_filename': row['maestro_audio_performance'].removeprefix('{maestro}/'),
                'midi_filename': row['maestro_midi_performance'].removeprefix('{maestro}/'),
                'composer': row['composer'],
                'title': row['title'],
                'start': offset,
                'end': float(row['end']) if row['end'] else None,
                'beats': [t + offset for t in a['performance_beats']],
                'downbeats': [t + offset for t in a['performance_downbeats']],
                # {time: '3/4'}; a piece can change meter partway through
                'time_signatures': {float(t) + offset: ts for t, (ts, _) in a['perf_time_signatures'].items()},
            })
    return segments


def load_maestro_asap(maestro_dest=MAESTRO_DIR, asap_dest=ASAP_DIR):
    """Return ASAP segments left-joined with MAESTRO metadata (split, year, duration, canonical names)."""
    csv_path, _ = download_maestro_midi(maestro_dest)
    return pd.DataFrame(load_maestro_beats(asap_dest)).merge(
        pd.read_csv(csv_path), on=['audio_filename', 'midi_filename'], how='left', validate='many_to_one')


# Playback: FluidSynth and a piano SoundFont, kept under data/ (not in git)
TOOLS_DIR = MUSIC_DIR.parent / 'tools'
SOUNDFONT_DIR = MUSIC_DIR.parent / 'soundfonts'
FLUIDSYNTH_VERSION = '2.6.1'
FLUIDSYNTH_URL = (f'https://github.com/FluidSynth/fluidsynth/releases/download/v{FLUIDSYNTH_VERSION}/'
                  f'fluidsynth-v{FLUIDSYNTH_VERSION}-win10-x64-cpp11.zip')
# FreePats "Upright Piano KW", CC0 1.0 public domain dedication: https://freepats.zenvoid.org/Piano/
SOUNDFONT_NAME = 'UprightPianoKW-SF2-20220221'
SOUNDFONT_URL = f'https://freepats.zenvoid.org/Piano/UprightPianoKW/{SOUNDFONT_NAME}.7z'
SOUNDFONT_PATH = SOUNDFONT_DIR / SOUNDFONT_NAME / 'UprightPianoKW-20220221.sf2'


def _download(url, path):
    import httpx
    partial = path.with_suffix('.part')
    with httpx.stream('GET', url, follow_redirects=True) as r, open(partial, 'wb') as out:
        r.raise_for_status()
        for chunk in r.iter_bytes():
            out.write(chunk)
    partial.replace(path)


def download_fluidsynth(dest=TOOLS_DIR):
    """Download the FluidSynth Windows build; return its bin folder (holding libfluidsynth-3.dll).

    Elsewhere install FluidSynth with the system's package manager (macOS: brew install fluid-synth;
    Linux: apt install libfluidsynth3) and this returns None.
    """
    import platform
    if platform.system() != 'Windows':
        return None
    bin_dir = Path(dest) / 'fluidsynth' / f'fluidsynth-v{FLUIDSYNTH_VERSION}-win10-x64-cpp11' / 'bin'
    if not bin_dir.is_dir():
        archive = Path(dest) / 'fluidsynth.zip'
        archive.parent.mkdir(parents=True, exist_ok=True)
        _download(FLUIDSYNTH_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(Path(dest) / 'fluidsynth')
        archive.unlink()
    return bin_dir


def download_soundfont(dest=SOUNDFONT_DIR):
    """Download and unpack the piano SoundFont; return the .sf2 path."""
    import os
    import subprocess
    path = Path(dest) / SOUNDFONT_NAME / SOUNDFONT_PATH.name
    if not path.is_file():
        archive = Path(dest) / f'{SOUNDFONT_NAME}.7z'
        archive.parent.mkdir(parents=True, exist_ok=True)
        _download(SOUNDFONT_URL, archive)
        # bsdtar reads 7z: built into Windows 10+ as System32\\tar.exe, and the default tar on macOS
        tar = Path(os.environ['SystemRoot']) / 'System32' / 'tar.exe' if os.name == 'nt' else 'tar'
        subprocess.run([str(tar), '-xf', archive.name], cwd=archive.parent, check=True)
        archive.unlink()
    return path


# General MIDI SoundFont for the pop and drum genres: GeneralUser GS v2.0.3 by S. Christian Collins (free to use,
# including in software; documentation/LICENSE.txt in its repository), 31 MB, with a full GM drum kit
GM_SOUNDFONT_REVISION = '684543d5e5efaef08d02be50dcda8d552478fa60'
GM_SOUNDFONT_URL = (f'https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/{GM_SOUNDFONT_REVISION}/'
                    'GeneralUser-GS.sf2')
GM_SOUNDFONT_PATH = SOUNDFONT_DIR / 'GeneralUser-GS-2.0.3' / 'GeneralUser-GS.sf2'


def download_gm_soundfont(path=GM_SOUNDFONT_PATH):
    """Download the General MIDI SoundFont; return the .sf2 path."""
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        _download(GM_SOUNDFONT_URL, path)
    return path


# POP909 (LICENSE file: MIT; README: CC BY 4.0, so credit it): 909 pop songs as piano arrangements (MELODY, BRIDGE and PIANO tracks), with beat and downbeat
# times for each MIDI file (beat_midi.txt) and each song's meter (index.xlsx)
POP909_DIR = MUSIC_DIR / 'pop909'
POP909_REVISION = 'd83e6edba6872a704f5d3b8b32f5cb540088dae6'
POP909_URL = f'https://codeload.github.com/music-x-lab/POP909-Dataset/zip/{POP909_REVISION}'


def download_pop909(dest=POP909_DIR):
    """Download POP909 from GitHub; return its song folder (001/ to 909/ and index.xlsx)."""
    dest = Path(dest)
    root = dest / 'POP909'
    if not (root / 'index.xlsx').is_file():
        archive = dest / 'pop909.zip'
        dest.mkdir(parents=True, exist_ok=True)
        _download(POP909_URL, archive)
        prefix = f'POP909-Dataset-{POP909_REVISION}/'
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():   # only the song folder and the licence, not the copies zipped inside
                if name.startswith(prefix + 'POP909/') or name == prefix + 'LICENSE':
                    target = dest / name.removeprefix(prefix)
                    if name.endswith('/'):
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(z.read(name))
        archive.unlink()
    return root


# index.xlsx gives beats per bar (2 or 3) and quavers per beat (2, or 3 in compound time). beat_midi.txt has one row
# per beat: its time, and 1.0 on the bar's first beat counting `beats per bar` beats (column 2) or twice as many
# (column 3). Duple songs are taken as 4/4 (bars from column 3, as their beat_audio.txt counts 4 beats) and, by
# column 2, also as 2/4; triple songs as 3/4; compound duple songs as 6/8 (2 beats per bar, as ASAP marks 6/8).
# Compound triple (9/8, one song) is left out.
POP909_METERS = {(2, 2): (('4/4', 2), ('2/4', 1)), (3, 2): (('3/4', 1),), (2, 3): (('6/8', 1),)}


def load_pop909_beats(dest=POP909_DIR):
    """One dict per POP909 song and meter, shaped like load_maestro_beats' segments (`genre` 'pop')."""
    import numpy as np
    root = download_pop909(dest)
    index = pd.read_excel(root / 'index.xlsx')
    segments = []
    for row in index.itertuples():
        song = f'{row.song_id:03d}'
        rows = np.loadtxt(root / song / 'beat_midi.txt', ndmin=2)
        for meter, column in POP909_METERS.get((row.num_beats_per_measure, row.num_quavers_per_beat), ()):
            beats = rows[:, 0]
            segments.append({
                'genre': 'pop',
                'midi_filename': f'{song}/{song}.mid',
                'composer': str(row.artist),
                'title': str(row.name),
                'start': float(beats[0]),
                'end': float(beats[-1]),
                'beats': beats.tolist(),
                'downbeats': beats[rows[:, column] == 1].tolist(),
                'time_signatures': {float(beats[0]): meter},
            })
    return segments


# Groove MIDI Dataset (Magenta, CC BY 4.0): 13.6 hours of drumming by 10 drummers on a Roland TD-11 electronic kit,
# played to a click, so each file keeps its listed tempo from 0 s on (checked Dec 17 on its 6/8 grooves: the notes sit
# on the eighth-note grid of that tempo as a quarter note, not as a dotted quarter)
GROOVE_DIR = MUSIC_DIR / 'groove'
GROOVE_URL = 'https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip'
# Groove has no 2/4: its 4/4 grooves are also offered in 2/4, two bars of 2/4 to each bar of 4/4
GROOVE_METERS = {'4-4': ('4/4', '2/4'), '3-4': ('3/4',), '6-8': ('6/8',)}
GROOVE_MIN_BARS = 4         # shorter grooves are left out (fills are left out too)
GROOVE_LOOP_SECONDS = 300   # a groove is played round, whole bars at a time, until it lasts this long at its own tempo
# The TD-11 notes that are not General MIDI drums, mapped as the dataset's paper does: hi-hat edge hits (closed 22,
# open 26) to the hi-hat, and the floor tom's rim (58, a vibraslap in GM) to the floor tom
GROOVE_DRUM_MAP = {22: 42, 26: 46, 58: 43}


def download_groove(dest=GROOVE_DIR):
    """Download the Groove MIDI Dataset (MIDI only, 3 MB); return its folder (holding info.csv)."""
    dest = Path(dest)
    root = dest / 'groove'
    if not (root / 'info.csv').is_file():
        archive = dest / 'groove.zip'
        dest.mkdir(parents=True, exist_ok=True)
        _download(GROOVE_URL, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)
        archive.unlink()
    return root


def groove_grid(bpm, meter, duration):
    """Beat and downbeat times of a groove played to a click at `bpm` (a quarter note) from 0 s, in ASAP's beat
    convention: quarter notes in 4/4 and 3/4, dotted quarters (2 per bar) in 6/8."""
    import numpy as np
    quarter = 60 / bpm
    beat, per_bar = {'4/4': (quarter, 4), '2/4': (quarter, 2), '3/4': (quarter, 3), '6/8': (1.5 * quarter, 2)}[meter]
    beats = np.arange(int(duration / beat + 1e-9) + 1) * beat
    return beats, beats[::per_bar]


def load_groove_beats(dest=GROOVE_DIR):
    """One dict per Groove MIDI groove (not fills) in a meter we conduct, shaped like load_maestro_beats' segments
    (`genre` 'drums'); grooves under GROOVE_MIN_BARS bars are left out."""
    root = download_groove(dest)
    info = pd.read_csv(root / 'info.csv')
    segments = []
    for row in info[(info.beat_type == 'beat') & info.time_signature.isin(list(GROOVE_METERS))].itertuples():
        style = row.style.replace('/', ' ').replace('-', ' ')
        _, session, number = row.id.split('/')
        quarters_per_bar = {'4-4': 4, '3-4': 3, '6-8': 3}[row.time_signature]
        if row.duration * row.bpm / 60 < GROOVE_MIN_BARS * quarters_per_bar:
            continue
        for meter in GROOVE_METERS[row.time_signature]:
            beats, downbeats = groove_grid(row.bpm, meter, row.duration)
            segments.append({
                'genre': 'drums',
                'midi_filename': row.midi_filename,
                'composer': row.drummer.replace('drummer', 'Drummer '),
                'title': f'{style}, {session.replace("_", " ")} #{number}',    # session and number keep titles apart
                'start': 0.0,
                'end': float(beats[-1]),
                'beats': beats.tolist(),
                'downbeats': downbeats.tolist(),
                'time_signatures': {0.0: meter},
            })
    return segments


def genre_midi_path(genre, midi_filename):
    """Where a catalog row's MIDI file is, by its genre."""
    if genre == 'pop':
        return download_pop909() / midi_filename
    if genre == 'drums':
        return download_groove() / midi_filename
    return MAESTRO_DIR / 'maestro-v3.0.0' / midi_filename


if __name__ == '__main__':
    csv_path, midi_root = download_maestro_midi()
    print(f'MAESTRO metadata: {csv_path}\nMAESTRO MIDI: {midi_root}')
    print(f'FluidSynth: {download_fluidsynth() or "install with the system package manager"}')
    print(f'SoundFont: {download_soundfont()}')
    print(f'POP909: {download_pop909()}')
    print(f'Groove MIDI: {download_groove()}')
    print(f'General MIDI SoundFont: {download_gm_soundfont()}')
