"""Beat-position MIDI playback through FluidSynth.

A piece's notes are stored as beat positions (0 is its first downbeat) using ASAP's beat times, and a clock maps wall
time to a beat position, so the same piece plays at a fixed tempo or follows the conductor. Audio is rendered inside
the sound card's callback and every MIDI event is placed at its own sample within the block, so note timing follows
the audio clock rather than Python's thread scheduling.

Examples:
    python src/player.py 4/4 90                    # the best catalog track for 4/4, played at a steady 90 BPM
    python src/player.py 4/4 90 --seconds 20 --volume 0   # silent run that only reports timing
"""

import argparse
import os
import sys
from dataclasses import dataclass, replace
from time import monotonic, sleep

import numpy as np

from config import (BEATS_PER_BAR, PLAYER_BLOCK, PLAYER_CORRECT_BEATS, PLAYER_GAIN, PLAYER_HOST_API,
                    PLAYER_LATENCY, PLAYER_MAX_ERROR, PLAYER_SAMPLE_RATE)
from music_data import (GROOVE_DRUM_MAP, GROOVE_LOOP_SECONDS, MAESTRO_DIR, SOUNDFONT_PATH, download_fluidsynth, download_gm_soundfont,
                        download_soundfont, genre_midi_path)


ASAP_BEATS_PER_BAR = {'2/4': 2, '3/4': 3, '4/4': 4, '6/8': 2}
NOTE_OFF, CONTROL, NOTE_ON = 0, 1, 2     # event kinds, in the order they are sent when they share a beat position
PEDALS = (64, 66, 67)                    # sustain, sostenuto and soft pedal
DRUM_CHANNEL = 9                         # MIDI channel 10, the General MIDI drum kit
DRUM_BANK = 128                          # FluidSynth's bank for drum kits


def import_fluidsynth():
    """Import pyfluidsynth, first putting our FluidSynth build on PATH (on Windows it finds the library only there)."""
    bin_dir = download_fluidsynth()
    if bin_dir is not None and str(bin_dir) not in os.environ['PATH']:
        os.add_dll_directory(str(bin_dir))
        os.environ['PATH'] = str(bin_dir) + os.pathsep + os.environ['PATH']
    # On a Mac, pyfluidsynth finds Homebrew's FluidSynth (brew install fluid-synth) only through HOMEBREW_PREFIX,
    # which is unset unless the shell runs `brew shellenv`
    if sys.platform == 'darwin' and 'HOMEBREW_PREFIX' not in os.environ:
        for prefix in ('/opt/homebrew', '/usr/local'):
            if os.path.exists(os.path.join(prefix, 'lib', 'libfluidsynth.dylib')):
                os.environ['HOMEBREW_PREFIX'] = prefix
                break
    import fluidsynth
    return fluidsynth


@dataclass
class Score:
    meter: str
    beat: np.ndarray      # beat position of each event, sorted; 0 is the first downbeat, pickup notes are negative
    kind: np.ndarray      # NOTE_OFF, CONTROL or NOTE_ON
    a: np.ndarray         # pitch, or controller number
    b: np.ndarray         # velocity, or controller value
    end: float            # beat position of the last annotated beat
    title: str = ''
    channel: np.ndarray = None      # MIDI channel of each event (None: all on channel 0)
    programs: dict = None           # {channel: (bank, program)} (None: the piano on channel 0)
    soundfont: str = 'piano'        # 'piano': the upright piano SoundFont; 'gm': the General MIDI one

    @property
    def first(self):
        return float(self.beat[0]) if len(self.beat) else 0.0


def conductor_beats(beats, meter):
    """ASAP beat times at the conductor's beat level: in 6/8 each ASAP beat (a dotted quarter) is split in 3."""
    beats = np.asarray(beats, float)
    split = BEATS_PER_BAR[meter] // ASAP_BEATS_PER_BAR[meter]
    if split == 1:
        return beats
    steps = np.arange(split) / split
    inner = (beats[:-1, None] + np.diff(beats)[:, None] * steps).ravel()
    return np.append(inner, beats[-1])


def score_from_midi(midi, beats, downbeats, meter, title='', soundfont='piano', drum_map=None):
    """A Score from a pretty_midi.PrettyMIDI performance and its annotated beat and downbeat times.

    Times between beats are interpolated; before the first and after the last beat the outer beat intervals are
    extended. Notes starting more than one beat before the first or after the last beat belong to another piece in
    the same recording (MAESTRO files can hold a prelude and its fugue) and are left out.

    Each instrument (track) gets its own MIDI channel with its own program, drums the drum channel; `drum_map`
    renumbers drum notes (Groove MIDI's kit has notes General MIDI lacks).
    """
    times = conductor_beats(beats, meter)
    zero = int(np.argmin(np.abs(times - downbeats[0])))

    def position(t):
        t = np.asarray(t, float)
        inside = np.interp(t, times, np.arange(len(times)))
        before = (t - times[0]) / (times[1] - times[0])
        after = len(times) - 1 + (t - times[-1]) / (times[-1] - times[-2])
        return np.where(t < times[0], before, np.where(t > times[-1], after, inside)) - zero

    lo, hi = times[0] - (times[1] - times[0]), times[-1] + (times[-1] - times[-2])
    rows, programs = [], {}
    melodic = (c for c in range(16) if c != DRUM_CHANNEL)
    for instrument in midi.instruments:
        if instrument.is_drum:
            ch, bank_program = DRUM_CHANNEL, (DRUM_BANK, 0)
        else:
            # The piano SoundFont has only the piano (bank 0, program 0)
            ch, bank_program = next(melodic, 15), (0, instrument.program if soundfont == 'gm' else 0)
        programs.setdefault(ch, bank_program)
        remap = (drum_map or {}) if instrument.is_drum else {}
        for n in instrument.notes:
            if lo <= n.start <= hi:
                pitch = remap.get(n.pitch, n.pitch)
                rows += [(n.start, NOTE_ON, pitch, n.velocity, ch), (n.end, NOTE_OFF, pitch, 0, ch)]
        pedal = [c for c in instrument.control_changes if c.number in PEDALS]
        for number in PEDALS:   # a pedal already down when the piece starts
            held = [c for c in pedal if c.number == number and c.time < lo]
            if held:
                rows.append((lo, CONTROL, number, held[-1].value, ch))
        rows += [(c.time, CONTROL, c.number, c.value, ch) for c in pedal if lo <= c.time <= hi]
    t, kind, a, b, channel = (np.array(col) for col in zip(*rows))
    beat = position(t)
    order = np.lexsort((kind, beat))
    return Score(meter=meter, beat=beat[order], kind=kind[order].astype(int), a=a[order].astype(int),
                 b=b[order].astype(int), end=float(len(times) - 1 - zero), title=title,
                 channel=channel[order].astype(int), programs=programs, soundfont=soundfont)


def loop_score(score, copies):
    """The score played `copies` times in a row, whole bars at a time: each copy starts on a downbeat right after the
    last whole bar of the one before (a part bar at the end is cut, except in the last copy). Notes still sounding
    at a seam lose their note-off; for drums that does not matter (a drum hit plays out by itself)."""
    per_bar = BEATS_PER_BAR[score.meter]
    length = per_bar * int((score.end + 1e-6) // per_bar)
    if copies <= 1 or length <= 0:
        return score
    parts = []
    for k in range(copies):
        keep = np.ones(len(score.beat), bool)
        if k > 0:
            keep &= score.beat >= 0         # a pickup only before the first copy
        if k < copies - 1:
            keep &= score.beat < length
        parts.append(np.flatnonzero(keep))
    index = np.concatenate(parts)
    beat = np.concatenate([score.beat[i] + k * length for k, i in enumerate(parts)])
    kind = score.kind[index]
    order = np.lexsort((kind, beat))
    channel = None if score.channel is None else score.channel[index][order]
    return replace(score, beat=beat[order], kind=kind[order], a=score.a[index][order], b=score.b[index][order],
                   end=(copies - 1) * length + score.end, channel=channel)


def track_genre(track):
    """A catalog row's genre ('classical' for rows without one)."""
    genre = getattr(track, 'genre', 'classical')
    return genre if isinstance(genre, str) else 'classical'


def loop_groove(score, track):
    """A drum groove's score repeated until it has lasted GROOVE_LOOP_SECONDS at the catalog tempo."""
    beats = GROOVE_LOOP_SECONDS * track.bpm / 60
    return loop_score(score, int(np.ceil(beats / max(score.end, 1.0))))


def load_track(track, midi_root=None, loop=True):
    """The Score of a catalog row (see catalog.py). Classical pieces play on the upright piano SoundFont, pop and
    drums on the General MIDI one. A drum groove is looped (loop_groove) unless `loop` is False (the web version
    stores it once and loops it in the browser)."""
    import pretty_midi
    from catalog import track_segment
    from music_data import download_maestro_midi
    genre = track_genre(track)
    if genre == 'classical':
        if midi_root is None:
            midi_root = MAESTRO_DIR / 'maestro-v3.0.0'
            if not midi_root.is_dir():
                _, midi_root = download_maestro_midi()
        path = midi_root / track.midi_filename
    else:
        path = genre_midi_path(genre, track.midi_filename)
    segment = track_segment(track)
    midi = pretty_midi.PrettyMIDI(str(path))
    score = score_from_midi(midi, segment['beats'], segment['downbeats'], track.meter,
                            title=f'{track.composer}: {track.title}',
                            soundfont='piano' if genre == 'classical' else 'gm',
                            drum_map=GROOVE_DRUM_MAP if genre == 'drums' else None)
    if genre == 'drums' and loop:   # a backing groove goes round until it has lasted GROOVE_LOOP_SECONDS
        score = loop_groove(score, track)
    return score


class FixedClock:
    """Beat position at a steady tempo: `start_beat` at time `start_t` (None: not started, no position yet)."""

    def __init__(self, bpm, start_t, start_beat=0.0):
        self.bpm, self.start_t, self.start_beat = bpm, start_t, start_beat

    def position(self, t):
        if self.start_t is None:
            return None
        return self.start_beat + (t - self.start_t) * self.bpm / 60


class ConductorClock:
    """Beat position following the conductor's beat grid, never moving backward.

    The tracker's grid gives a continuous beat count for any time (its last grid beat plus the time since, in
    periods); the score position is that count minus an offset fixed when playback starts. The grid jumps when the
    phase-locked loop corrects itself, so the clock does not copy it: it runs at the grid's tempo and closes any gap
    over PLAYER_CORRECT_BEATS beats. A gap of more than PLAYER_MAX_ERROR beats, or a restarted grid, moves the
    offset instead, so the music carries on from where it is.

    `set_grid` is called from the tracking loop and `position` from the audio callback; the grid is swapped in as one
    tuple, so the callback always sees a consistent one.
    """

    def __init__(self, correct_beats=PLAYER_CORRECT_BEATS, max_error=PLAYER_MAX_ERROR):
        self.correct_beats, self.max_error = correct_beats, max_error
        self.grid = None            # (grid index, its time, period, generation)
        self.offset = None
        self.t = self.pos = None
        self.held = False
        self.reanchors = 0          # times the music lost its place on the grid (restart or big jump)

    def set_grid(self, index, grid_t, period, generation):
        self.grid = (index, grid_t, period, generation)

    def grid_position(self, t, grid=None):
        index, grid_t, period, _ = grid or self.grid
        return index + (t - grid_t) / period

    def start(self, score_beat, grid_beat):
        """Make score position `score_beat` fall on grid beat `grid_beat`."""
        self.offset = grid_beat - score_beat
        self.t = self.pos = None
        self.generation = self.grid[3]

    def hold(self, held=True):
        """Stop (or restart) the music where it is; when restarted it carries on at the conductor's next beats."""
        self.held = held

    def position(self, t):
        """Score beat position at time t, or None before `start`."""
        grid = self.grid
        if self.offset is None:
            return None
        if self.pos is None:
            self.t, self.pos = t, self.grid_position(t, grid) - self.offset
            return self.pos
        dt, period = t - self.t, grid[2]
        target = self.grid_position(t, grid) - self.offset
        if self.held or grid[3] != self.generation or abs(target - self.pos) > self.max_error + dt / period:
            # Re-anchor: keep the music where it is (held: stay still, else carry on at the grid's tempo)
            self.reanchors += not self.held
            step = 0.0 if self.held else dt / period
            shift = target - (self.pos + step)
            if grid[3] != self.generation and not self.held:
                # A new grid (restart or a new tempo after the wrist was gone): keep the music's beats on the
                # conductor's beats, shifting by whole beats; the gap left (under half a beat) closes as usual
                shift = round(shift)
            self.offset += shift
            if not self.held:       # a grid that arrived while held is lined up when the music carries on
                self.generation = grid[3]
            self.t, self.pos = t, self.pos + step
            return self.pos
        nominal = self.pos + dt / period
        gap = target - nominal
        pos = nominal + gap * min(1.0, dt / (self.correct_beats * period))
        self.t, self.pos = t, max(self.pos, pos)
        return self.pos


class Renderer:
    """Renders a Score along a clock into stereo float32 audio, one block at a time.

    Each event is sent to FluidSynth at the sample where the clock reaches its beat position (the clock is taken as
    steady within a block), and logged as (target time, time it sounds) so timing can be checked.
    """

    def __init__(self, score, clock, start_beat=None, sample_rate=PLAYER_SAMPLE_RATE, gain=PLAYER_GAIN,
                 soundfont=None):
        fluidsynth = import_fluidsynth()
        self.score, self.clock, self.sample_rate = score, clock, sample_rate
        self.synth = fluidsynth.Synth(gain=gain, samplerate=float(sample_rate))
        if soundfont is None:
            soundfont = download_gm_soundfont() if score.soundfont == 'gm' else download_soundfont()
        sfid = self.synth.sfload(str(soundfont))
        self.channels = sorted(score.programs or {0: (0, 0)})
        for ch in self.channels:
            bank, program = (score.programs or {0: (0, 0)})[ch]
            self.synth.program_select(ch, sfid, bank, program)
        self.channel = score.channel if score.channel is not None else np.zeros(len(score.beat), int)
        start = score.first if start_beat is None else start_beat
        self.next = int(np.searchsorted(score.beat, start))
        self.p = None
        self.log = []
        self.silenced = False

    @property
    def finished(self):
        return self.next >= len(self.score.beat)

    def render(self, t0, frames):
        rate = self.sample_rate
        p0 = self.clock.position(t0) if self.p is None else self.p
        if p0 is None:      # the clock has not started: silence
            return (np.asarray(self.synth.get_samples(frames), np.float32) / 32768).reshape(-1, 2)
        p1 = self.clock.position(t0 + frames / rate)
        s, chunks, done = self.score, [], 0
        while self.next < len(s.beat) and s.beat[self.next] < p1:
            i = self.next
            frac = max(0.0, (s.beat[i] - p0) / (p1 - p0)) if p1 > p0 else 0.0
            k = min(frames, max(done, int(round(frac * frames))))
            if k > done:
                chunks.append(self.synth.get_samples(k - done))
                done = k
            ch = int(self.channel[i])
            if s.kind[i] == NOTE_ON:
                self.synth.noteon(ch, int(s.a[i]), int(s.b[i]))
            elif s.kind[i] == NOTE_OFF:
                self.synth.noteoff(ch, int(s.a[i]))
            else:
                self.synth.cc(ch, int(s.a[i]), int(s.b[i]))
            target = t0 + (s.beat[i] - p0) / (p1 - p0) * frames / rate if p1 > p0 else t0
            self.log.append((target, t0 + k / rate))
            self.next += 1
        if p1 == p0 and not self.silenced:    # held: let the notes go (the pedal too) so the pause is quiet
            for ch in self.channels:
                for number in PEDALS:
                    self.synth.cc(ch, number, 0)
                self.synth.all_notes_off(ch)
        self.silenced = p1 == p0
        if done < frames:
            chunks.append(self.synth.get_samples(frames - done))
        self.p = p1
        return (np.concatenate(chunks).astype(np.float32) / 32768).reshape(-1, 2)

    def timing_errors(self):
        """Sounding time minus target time of every event, in seconds; events before the start are not counted."""
        log = np.array(self.log)
        return log[:, 1] - log[:, 0] if len(log) else np.array([])

    def close(self):
        self.synth.delete()


def preferred_output():
    """The default output device of PLAYER_HOST_API if this machine has it, else None (the system default).
    On the team laptop WASAPI gave 22 ms output latency against 107 ms for the default (MME)."""
    import sounddevice as sd
    for api in sd.query_hostapis():
        if api['name'] == PLAYER_HOST_API and api['default_output_device'] >= 0:
            return api['default_output_device']
    return None


class Player:
    """Plays a Renderer through the sound card.

    Block times are on the monotonic clock, like frame times: the first block is anchored to when its first sample
    reaches the speakers (as the driver reports it), and later blocks advance by the samples played, nudged slowly
    toward the driver's report so the sound card's own clock cannot drift away from the monotonic one.
    """

    def __init__(self, renderer, volume=1.0, blocksize=PLAYER_BLOCK):
        import sounddevice as sd
        self.renderer, self.volume = renderer, volume
        self._gain = volume         # volume at the end of the last block; changes ramp over a block, without clicks
        self.t0, self.frames, self.underruns = None, 0, 0
        self.clock_error = []       # driver's report minus our block time, per block
        self.tape = None            # a list to collect (time heard, samples) of every block in, for saving the sound
        options = dict(samplerate=renderer.sample_rate, channels=2, dtype='float32', blocksize=blocksize,
                       latency=PLAYER_LATENCY, callback=self._callback)
        try:
            self.stream = sd.OutputStream(device=preferred_output(), **options)
        except sd.PortAudioError:   # e.g. WASAPI with a device that runs at another sample rate
            self.stream = sd.OutputStream(**options)

    def _callback(self, out, frames, time, status):
        reported = monotonic() + (time.outputBufferDacTime - time.currentTime)
        if self.t0 is None:
            self.t0 = reported
        t = self.t0 + self.frames / self.renderer.sample_rate
        error = reported - t
        self.clock_error.append(error)
        self.t0 += 0.001 * error
        self.underruns += bool(status.output_underflow)
        volume = self.volume
        ramp = np.linspace(self._gain, volume, frames, dtype=np.float32)[:, None]
        out[:] = np.clip(ramp * self.renderer.render(t, frames), -1.0, 1.0)
        if self.tape is not None:
            self.tape.append((t, out.copy()))
        self._gain = volume
        self.frames += frames

    def start(self, timeout=2.0):
        """Start the sound card and return the time its first block sounds; music due before then would be late."""
        self.stream.start()
        end = monotonic() + timeout
        while self.t0 is None and monotonic() < end:
            sleep(0.001)
        if self.t0 is None:
            raise RuntimeError('The sound card did not start')
        return self.t0

    def stop(self):
        self.stream.stop()
        self.stream.close()

    @property
    def latency(self):
        return self.stream.latency


def timing_report(renderer, player=None):
    errors = 1000 * renderer.timing_errors()
    lines = []
    if len(errors):
        lines.append(f'{len(errors)} events: placement error median {np.median(np.abs(errors)):.3f} ms, '
                     f'max {np.max(np.abs(errors)):.3f} ms')
    if player is not None and len(player.clock_error) > 10:
        e = 1000 * np.array(player.clock_error[10:])
        lines.append(f'audio clock vs driver report: spread (90% range) {np.percentile(e, 95) - np.percentile(e, 5):.2f} ms, '
                     f'median {np.median(e):+.2f} ms; underruns {player.underruns}; output latency {1000 * player.latency:.0f} ms')
    return '\n'.join(lines)


def main():
    from catalog import load_catalog, pick_tracks
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('meter')
    parser.add_argument('bpm', type=float)
    parser.add_argument('--seconds', type=float, default=None, help='stop after this long (default: whole piece)')
    parser.add_argument('--volume', type=float, default=1.0)
    args = parser.parse_args()
    track = pick_tracks(load_catalog(), args.meter, args.bpm, n=1).iloc[0]
    score = load_track(track)
    print(f'{score.title}: {track.bpm:.0f} BPM recorded, played at {args.bpm:.0f}')
    clock = FixedClock(args.bpm, None, score.first)      # silent until the start time is set
    renderer = Renderer(score, clock)
    player = Player(renderer, volume=args.volume)
    clock.start_t = start = player.start() + 0.5
    try:
        end = start + (args.seconds or (score.end - score.first + 2) * 60 / args.bpm)
        while monotonic() < end and not renderer.finished:
            sleep(0.1)
        sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        player.stop()
    print(timing_report(renderer, player))
    renderer.close()


if __name__ == '__main__':
    main()
