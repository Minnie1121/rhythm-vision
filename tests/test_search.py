import pandas as pd

from search import SearchIndex, display_name, pinyin


def catalog():
    rows = [
        ('classical', 'Chopin', 'Etudes_op_10_5', '2/4', 121.0, 0.9),
        ('classical', 'Chopin', 'Etudes_op_10_5', '2/4', 118.0, 0.5),     # a second performance: one piece
        ('classical', 'Bach', 'Fugue_bwv_846', '4/4', 48.0, 0.8),
        ('classical', 'Liszt', 'Too_fast', '4/4', 260.0, 0.9),             # outside the conducting range
        ('pop', '南拳妈妈', '下雨天', '4/4', 64.0, 1.0),
        ('pop', '南拳妈妈', '下雨天', '2/4', 64.0, 1.0),                     # the same song in two meters
        ('drums', 'Drummer 1', 'funk groove1, eval session #1', '4/4', 138.0, 1.0),
    ]
    return pd.DataFrame([{'genre': g, 'composer': c, 'title': t, 'meter': m, 'bpm': b, 'steady': s,
                          'midi_filename': f'{t}.mid', 'start': 0.0} for g, c, t, m, b, s in rows])


def labels(pieces):
    return [p.label for p in pieces]


def test_one_entry_per_piece_with_all_its_meters_and_its_steadiest_performance():
    index = SearchIndex(catalog())
    assert len(index.pieces) == 4                       # the too-fast piece is left out
    song = next(p for p in index.pieces if p.genre == 'pop')
    assert song.meters == ['4/4', '2/4']
    etude = next(p for p in index.pieces if p.composer == 'Chopin')
    assert etude.rows['2/4'].bpm == 121.0 and etude.label == 'Chopin: Etudes op 10 5'


def test_words_match_by_start_inside_and_close_spelling():
    index = SearchIndex(catalog())
    assert labels(index.search('chop')) == ['Chopin: Etudes op 10 5']
    assert labels(index.search('opin')) == ['Chopin: Etudes op 10 5']
    assert labels(index.search('chopn etude')) == ['Chopin: Etudes op 10 5']
    assert labels(index.search('bach fugue')) == ['Bach: Fugue bwv 846']
    assert index.search('bach etude') == []             # every word must match
    assert labels(index.search('funk')) == ['Drummer 1: funk groove1, eval session #1']
    assert len(index.search('')) == 4


def test_chinese_names_are_found_by_pinyin_or_by_characters():
    index = SearchIndex(catalog())
    assert pinyin('下雨天') == 'xia yu tian' and pinyin('Chopin') == ''
    expected = ['南拳妈妈: 下雨天 (xia yu tian)']
    assert labels(index.search('xia yu')) == expected
    assert labels(index.search('xiayutian')) == expected
    assert labels(index.search('nan quan')) == expected
    assert labels(index.search('下雨')) == expected


def test_display_name_turns_underscores_into_spaces():
    assert display_name('Piano_Sonatas_10-1') == 'Piano Sonatas 10-1'
