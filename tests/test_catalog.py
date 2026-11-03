import numpy as np
import pytest

from catalog import build_catalog, catalog_row, pick_tracks


def segment(meter, beat_interval, bars=8, asap_beats_per_bar=None, title='Piece', composer='Someone'):
    """An ASAP-style segment with a steady beat; ASAP marks 6/8 with 2 beats per bar."""
    per_bar = asap_beats_per_bar or {'2/4': 2, '3/4': 3, '4/4': 4, '6/8': 2, '3/8': 3}[meter]
    beats = list(np.arange(bars * per_bar + 1) * beat_interval + 1.0)
    return {'composer': composer, 'title': title, 'midi_filename': f'{title}.midi', 'beats': beats,
            'downbeats': beats[::per_bar], 'time_signatures': {1.0: meter}}


def test_tempo_is_in_beats_per_minute_and_six_eight_counts_eighths():
    assert catalog_row(segment('3/4', 0.5))['bpm'] == pytest.approx(120)
    # ASAP's 6/8 beat is a dotted quarter: one every 2 s is 30 per minute, so 90 eighths per minute
    assert catalog_row(segment('6/8', 2.0))['bpm'] == pytest.approx(90)


def test_meters_we_do_not_conduct_and_meter_changes_are_left_out():
    changing = segment('3/4', 0.5)
    changing['time_signatures'] = {1.0: '3/4', 5.0: '2/4'}
    assert catalog_row(segment('3/8', 0.5)) is None
    assert catalog_row(changing) is None


def test_steady_share_drops_with_rubato():
    rubato = segment('4/4', 0.5)
    rubato['beats'] = list(np.cumsum([1.0] + [0.5, 0.8] * 16))
    assert catalog_row(segment('4/4', 0.5))['steady'] == 1.0
    assert catalog_row(rubato)['steady'] < 0.6


def test_picker_matches_meter_and_closest_tempo_once_per_piece():
    catalog = build_catalog([
        segment('3/4', 60 / 92, title='A'), segment('3/4', 60 / 91, title='A'),   # two performances of A
        segment('3/4', 60 / 80, title='B'), segment('3/4', 60 / 100, title='C'),
        segment('4/4', 60 / 90, title='D'),                                       # right tempo, wrong meter
        segment('3/4', 60 / 300, title='E'),                                      # outside the conducting range
    ])
    picks = pick_tracks(catalog, '3/4', 90, n=10)
    assert list(picks.title) == ['A', 'C', 'B']
    assert picks.bpm.iloc[0] == pytest.approx(91)
