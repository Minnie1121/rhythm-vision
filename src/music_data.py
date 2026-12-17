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


if __name__ == '__main__':
    csv_path, midi_root = download_maestro_midi()
    print(f'MAESTRO metadata: {csv_path}\nMAESTRO MIDI: {midi_root}')
    print(f'FluidSynth: {download_fluidsynth() or "install with the system package manager"}')
    print(f'SoundFont: {download_soundfont()}')
