import numpy as np
import pretty_midi
import pytest

from music_data import SOUNDFONT_PATH
from player import (NOTE_OFF, NOTE_ON, ConductorClock, FixedClock, Renderer, conductor_beats, import_fluidsynth,
                    score_from_midi)


def synth_available():
    """FluidSynth and the SoundFont are here already (checked without downloading anything)."""
    import platform
    from music_data import TOOLS_DIR
    if not SOUNDFONT_PATH.is_file() or platform.system() == 'Windows' and not (TOOLS_DIR / 'fluidsynth').is_dir():
        return False
    try:
        import_fluidsynth()
        return True
    except Exception:
        return False


needs_synth = pytest.mark.skipif(not synth_available(),
                                 reason='FluidSynth or the SoundFont is missing (python src/music_data.py)')


def midi_with(notes, pedal=()):
    """A PrettyMIDI piano part from (start, end, pitch) notes and (time, value) sustain pedal changes."""
    midi = pretty_midi.PrettyMIDI()
    piano = pretty_midi.Instrument(0)
    piano.notes = [pretty_midi.Note(80, pitch, start, end) for start, end, pitch in notes]
    piano.control_changes = [pretty_midi.ControlChange(64, value, time) for time, value in pedal]
    midi.instruments.append(piano)
    return midi


def test_six_eight_beats_are_split_in_three():
    assert np.allclose(conductor_beats([0.0, 1.5, 3.0], '6/8'), [0, 0.5, 1, 1.5, 2, 2.5, 3])
    assert np.allclose(conductor_beats([0.0, 0.5, 1.0], '3/4'), [0, 0.5, 1])


def test_notes_become_beat_positions_from_the_first_downbeat():
    beats = [1.0, 1.5, 2.0, 2.6, 3.2]                       # uneven beats, as in a performance
    midi = midi_with([(0.75, 1.0, 60),                      # pickup half a beat before the first downbeat
                      (2.3, 2.9, 62),                       # halfway between beats 2 and 3, ends halfway to 4
                      (0.1, 0.2, 40)],                      # long before: another piece in the same file
                     pedal=[(0.5, 127), (3.0, 0)])          # pedal down before the piece starts
    score = score_from_midi(midi, beats, downbeats=[1.5, 3.2], meter='3/4')
    on = score.beat[score.kind == NOTE_ON]
    assert list(score.a[score.kind == NOTE_ON]) == [60, 62]
    assert on == pytest.approx([-1.5, 1.5])                 # beat 0 is the downbeat at 1.5 s
    assert score.beat[(score.kind == NOTE_OFF) & (score.a == 62)] == pytest.approx([2.5])
    assert score.end == pytest.approx(3)
    held = score.beat[(score.kind != NOTE_ON) & (score.kind != NOTE_OFF) & (score.b == 127)]
    assert len(held) == 1                                   # the pedal already down is sent at the start


def test_conductor_clock_follows_the_grid_and_never_goes_back():
    clock = ConductorClock()
    clock.set_grid(index=10, grid_t=0.0, period=0.5, generation=1)
    clock.start(score_beat=0.0, grid_beat=12)
    positions = [clock.position(t) for t in np.arange(1.0, 2.0, 0.01)]
    assert positions[0] == pytest.approx(0.0)
    assert positions[-1] == pytest.approx(1.98, abs=0.01)   # 2 beats per second
    # The grid jumps back by a quarter beat (the loop corrected its phase): the music slows, it never rewinds
    clock.set_grid(index=14, grid_t=2.125, period=0.5, generation=1)
    later = [clock.position(t) for t in np.arange(2.0, 3.0, 0.01)]
    assert np.all(np.diff(later) >= 0)
    target = 14 + (2.99 - 2.125) / 0.5 - 12                 # the new grid's position at the last time, in music beats
    assert later[-1] == pytest.approx(target, abs=0.05)     # gap closed within about one beat


def test_conductor_clock_holds_still_and_reanchors_after_a_grid_restart():
    clock = ConductorClock()
    clock.set_grid(0, 0.0, 0.5, 1)
    clock.start(0.0, 0)
    clock.position(0.0)
    clock.hold()
    held = [clock.position(t) for t in (0.5, 1.0, 1.5)]
    assert held == [held[0]] * 3
    clock.hold(False)
    clock.set_grid(0, 2.0, 0.5, 2)                          # a restarted grid: its indices start over
    before = clock.position(2.0)
    assert clock.position(2.5) == pytest.approx(before + 1.0)
    assert clock.reanchors == 1


@needs_synth
def test_renderer_places_each_note_at_its_sample_and_is_silent_before_the_start():
    midi = midi_with([(1.0 + 0.5 * i, 1.4 + 0.5 * i, 60 + i) for i in range(4)])
    score = score_from_midi(midi, beats=[1.0, 1.5, 2.0, 2.5, 3.0], downbeats=[1.0], meter='4/4')
    clock = FixedClock(120, None)
    renderer = Renderer(score, clock)
    silent = renderer.render(0.0, 4800)
    clock.start_t = 0.2                                     # beat 0 at 0.2 s
    audio = np.concatenate([renderer.render(0.1 + 0.01 * i, 480) for i in range(100)])
    renderer.close()
    assert np.abs(silent).max() < 1e-4                      # FluidSynth's dither only
    assert np.abs(renderer.timing_errors()).max() < 1 / 48000 + 1e-9
    onset = np.argmax(np.abs(audio).max(1) > 1e-3) / 48000 + 0.1
    assert onset == pytest.approx(0.2, abs=0.005)           # the first note sounds at its beat


def test_conductor_clock_lines_up_with_a_new_grid_by_whole_beats():
    clock = ConductorClock()
    clock.set_grid(0, 0.0, 0.5, 1)
    clock.start(0.0, 0)
    for t in np.arange(0, 2, 0.01):
        clock.position(t)
    clock.set_grid(0, 2.15, 0.4, 2)                         # a new tempo, its beats 0.15 s off the music's
    for t in np.arange(2, 4, 0.01):
        p = clock.position(t)
    grid = clock.grid_position(4 - 0.01)
    assert abs((p - grid) - round(p - grid)) < 0.01         # music beats fall on the new grid's beats


def test_each_part_gets_its_channel_and_drums_the_drum_channel_with_groove_notes_mapped():
    from player import DRUM_BANK, DRUM_CHANNEL
    midi = midi_with([(1.0, 1.4, 60)])
    bass = pretty_midi.Instrument(33)
    bass.notes = [pretty_midi.Note(80, 40, 1.0, 1.4)]
    drums = pretty_midi.Instrument(0, is_drum=True)
    drums.notes = [pretty_midi.Note(80, 22, 1.0, 1.1), pretty_midi.Note(80, 36, 1.5, 1.6)]
    midi.instruments += [bass, drums]
    score = score_from_midi(midi, [1.0, 1.5, 2.0], [1.0], '4/4', soundfont='gm', drum_map={22: 42})
    assert score.programs == {0: (0, 0), 1: (0, 33), DRUM_CHANNEL: (DRUM_BANK, 0)}
    on = score.kind == NOTE_ON
    assert sorted(zip(score.channel[on], score.a[on])) == [(0, 60), (1, 40), (DRUM_CHANNEL, 36), (DRUM_CHANNEL, 42)]
    # On the piano SoundFont every part plays the piano (it has no other program)
    assert score_from_midi(midi, [1.0, 1.5, 2.0], [1.0], '4/4').programs[1] == (0, 0)


def test_a_groove_loops_by_whole_bars():
    from player import loop_score
    # Two and a half bars of 4/4: a note on every beat, the last beat at position 10
    midi = midi_with([(0.5 * i, 0.5 * i + 0.1, 60 + i) for i in range(11)])
    score = score_from_midi(midi, [0.5 * i for i in range(11)], [0.0, 2.0, 4.0], '4/4')
    looped = loop_score(score, 3)
    on = looped.beat[looped.kind == NOTE_ON]
    # Copies start every 8 beats (the half bar is cut), the last copy keeps it
    assert np.allclose(on, list(range(8)) + list(range(8, 16)) + list(range(16, 27)))
    assert looped.end == 16 + score.end and np.all(np.diff(looped.beat) >= 0)
    assert loop_score(score, 1) is score
