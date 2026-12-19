"""Render the General MIDI drum sounds the web version plays (web/drums/<note>.mp3) from the desktop's drum kit,
GeneralUser GS v2.0.3 (free to use in software; see music_data.py). The 31 MB SoundFont is too large for a web page,
so each drum note the grooves use (web/drum_notes.json, written by web/export_scores.py) is rendered once at full
velocity and let ring, its silent tail cut, all scaled by one gain so the loudest peaks at 0.9, and encoded with LAME
(brew install lame). The browser scales each hit by its velocity.

    python web/export_drums.py
"""

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from music_data import GM_SOUNDFONT_PATH, download_gm_soundfont  # noqa: E402
from player import DRUM_CHANNEL, import_fluidsynth  # noqa: E402

OUT = ROOT / 'web/drums'
RATE = 44100
LONGEST = 4.0       # s rendered per hit (a crash cymbal rings about this long)
FLOOR = 10 ** (-60 / 20)    # the tail is cut where the sound stays below -60 dB of full scale
FADE = 0.02         # s faded out at the cut
NORMAL = 0.9        # the loudest hit's peak, of full scale, in the files


def render(synth, note):
    synth.noteon(DRUM_CHANNEL, note, 127)      # held: the hit plays out as recorded (the browser ignores note-offs)
    audio = np.asarray(synth.get_samples(int(LONGEST * RATE)), np.float32).reshape(-1, 2) / 32768
    synth.noteoff(DRUM_CHANNEL, note)
    synth.get_samples(RATE)     # let anything left die away before the next note
    loud = np.flatnonzero(np.abs(audio).max(axis=1) > FLOOR)
    audio = audio[:loud[-1] + 1] if len(loud) else audio[:1]
    fade = min(len(audio), int(FADE * RATE))
    audio[-fade:] *= np.linspace(1, 0, fade)[:, None]
    return audio


def main():
    download_gm_soundfont()
    fluidsynth = import_fluidsynth()
    synth = fluidsynth.Synth(gain=0.5, samplerate=float(RATE))
    synth.program_select(DRUM_CHANNEL, synth.sfload(str(GM_SOUNDFONT_PATH)), 128, 0)
    notes = json.loads((ROOT / 'web/drum_notes.json').read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    sounds = {note: render(synth, note) for note in notes}
    gain = NORMAL / max(float(np.abs(a).max()) for a in sounds.values())   # one gain for all: the kit's balance kept
    for note, audio in sounds.items():
        audio = audio * gain
        wav = OUT / f'{note}.wav'
        with wave.open(str(wav), 'wb') as out:
            out.setnchannels(2)
            out.setsampwidth(2)
            out.setframerate(RATE)
            out.writeframes((np.clip(audio, -1, 1) * 32767).astype('<i2').tobytes())
        subprocess.run(['lame', '--quiet', '-b', '128', str(wav), str(OUT / f'{note}.mp3')], check=True)
        wav.unlink()
        print(f'{note}: {len(audio) / RATE:.2f} s', flush=True)
    (OUT / 'notes.json').write_text(json.dumps(notes))
    print(f'gain {gain:.2f} (web/main.js DRUM_GAIN undoes it)')
    synth.delete()


if __name__ == '__main__':
    main()
