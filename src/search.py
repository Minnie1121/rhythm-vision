"""Find a piece in the catalog by name: composer or artist, title, and for Chinese names their pinyin.

Each piece is one entry, with every meter it can be played in (a POP909 song is in 4/4 and 2/4) and, for each, the
catalog row to play (the steadiest performance when MAESTRO has several). Only rows the picker could return are
searched: a meter we conduct, a typical tempo inside the conducting range.

Matching: every word typed must match a word of the entry, as the start of it or anywhere inside it, or as a close
spelling ("chopn" finds Chopin). Close spellings are looked up in the words of all entries once per typed word, so a
keystroke costs a few milliseconds, not a pass over every entry.

Example:
    python src/search.py chopin waltz
"""

import difflib
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache

from config import TEMPO_RANGE

FUZZY_CUTOFF = 0.75     # difflib similarity a typed word needs to count as a close spelling of a word
GENRE_ORDER = {'classical': 0, 'pop': 1, 'drums': 2}


def display_name(text):
    """A catalog name as shown: MAESTRO's underscores become spaces."""
    return re.sub(r'\s+', ' ', str(text).replace('_', ' ')).strip()


def has_cjk(text):
    return any(ord(ch) >= 0x2E80 for ch in text)


@lru_cache(maxsize=None)
def pinyin(text):
    """Pinyin of the Chinese characters in `text`, syllables separated by spaces ('' without any)."""
    if not has_cjk(text):
        return ''
    from pypinyin import lazy_pinyin
    syllables = [s.strip() for s in lazy_pinyin(text) if s.strip() and not has_cjk(s)]
    return ' '.join(re.sub(r'[^a-z0-9 ]', '', s.lower()) for s in syllables).strip()


def words(text):
    return re.findall(r'[a-z0-9]+|[⺀-￿]+', text.lower())


@dataclass
class Piece:
    composer: str
    title: str
    genre: str
    rows: dict                  # {meter: catalog row (pandas Series)}
    words: list = field(default_factory=list)
    text: str = ''

    @property
    def meters(self):
        return list(self.rows)

    @property
    def label(self):
        """'Composer: Title', with the title's pinyin after a Chinese title."""
        title = display_name(self.title)
        sound = pinyin(title)
        return f'{display_name(self.composer)}: {title}' + (f' ({sound})' if sound else '')

    @property
    def bpm(self):
        return float(next(iter(self.rows.values())).bpm)


class SearchIndex:
    def __init__(self, catalog, bpm_range=TEMPO_RANGE):
        low, high = bpm_range
        rows = catalog[catalog.bpm.between(low, high)]
        if 'genre' not in rows.columns:
            rows = rows.assign(genre='classical')
        rows = rows.sort_values('steady', ascending=False)      # the steadiest performance of each piece first
        pieces = {}
        for _, row in rows.iterrows():
            key = (row.genre, row.composer, row.title)
            piece = pieces.setdefault(key, Piece(row.composer, row.title, row.genre, {}))
            piece.rows.setdefault(row.meter, row)
        meter_order = {'4/4': 0, '3/4': 1, '2/4': 2, '6/8': 3}
        self.pieces = sorted(pieces.values(), key=lambda p: (GENRE_ORDER.get(p.genre, 9), display_name(p.composer),
                                                             display_name(p.title)))
        for p in self.pieces:
            p.rows = dict(sorted(p.rows.items(), key=lambda item: meter_order.get(item[0], 9)))
            names = f'{display_name(p.composer)} {display_name(p.title)}'
            sounds = f'{pinyin(display_name(p.composer))} {pinyin(display_name(p.title))}'
            p.text = f'{names} {sounds} {p.genre}'.lower()
            p.words = words(p.text)
            # Pinyin syllables run together too ('xiayutian'), as people often type them
            p.words += [''.join(sounds.split())] if sounds.strip() else []
        self.vocabulary = sorted({w for p in self.pieces for w in p.words})

    @lru_cache(maxsize=256)
    def _close(self, token):
        """Words of the index spelled close to `token`, with their similarity."""
        matcher = difflib.SequenceMatcher(b=token)
        close = {}
        for word in self.vocabulary:
            if abs(len(word) - len(token)) > max(2, len(token) // 3):
                continue
            matcher.set_seq1(word)
            if matcher.real_quick_ratio() >= FUZZY_CUTOFF and matcher.quick_ratio() >= FUZZY_CUTOFF:
                ratio = matcher.ratio()
                if ratio >= FUZZY_CUTOFF:
                    close[word] = ratio
        return close

    def _token_score(self, piece, token):
        """How well a typed word matches the piece: 3 a word's start, 2 inside a word, 1 a close spelling, 0 none."""
        best = 0.0
        close = None
        for word in piece.words:
            if word.startswith(token):
                return 3.0
            if token in word:
                best = max(best, 2.0)
            elif best < 2.0:
                close = self._close(token) if close is None else close
                if word in close:
                    best = max(best, close[word])
        return best

    def search(self, query):
        """The pieces matching every word of `query`, best first; all pieces for an empty query."""
        tokens = words(query)
        if not tokens:
            return list(self.pieces)
        scored = []
        for i, piece in enumerate(self.pieces):
            scores = [self._token_score(piece, t) for t in tokens]
            if min(scores) > 0:
                whole = query.strip().lower() in piece.text
                scored.append((-sum(scores) - 2 * whole, i, piece))
        return [piece for *_, piece in sorted(scored, key=lambda s: s[:2])]


def main():
    from catalog import load_catalogs
    index = SearchIndex(load_catalogs())
    found = index.search(' '.join(sys.argv[1:]))
    print(f'{len(found)} of {len(index.pieces)} pieces')
    for piece in found[:15]:
        print(f'{piece.label:60s} {piece.genre:10s} {" ".join(piece.meters):10s} {piece.bpm:5.0f}')


if __name__ == '__main__':
    main()
