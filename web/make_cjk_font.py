"""Make the small Chinese font the web version draws POP909's song titles and artists with (assets/cjk/), since the
browser has none of the system fonts hud.CJK_FONTS lists for the desktop.

Noto Sans SC (SIL Open Font License 1.1; the full 18 MB font is downloaded to data/fonts/) is fixed at one weight and
cut down to the characters in the catalog's Chinese names. As the licence asks of a modified version, the result has
its own family name. Run it again when the catalog changes (web/export_scores.py first):

    python web/make_cjk_font.py
"""

import sys
from pathlib import Path

import pandas as pd
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from search import display_name, has_cjk  # noqa: E402

URL = 'https://raw.githubusercontent.com/google/fonts/main/ofl/notosanssc/'
FULL = ROOT / 'data/fonts/NotoSansSC.ttf'
OUT = ROOT / 'assets/cjk'
NAME = 'RhythmVisionCJK'
WEIGHT = 500


def download():
    import httpx
    FULL.parent.mkdir(parents=True, exist_ok=True)
    for name, path in (('NotoSansSC%5Bwght%5D.ttf', FULL), ('OFL.txt', OUT / 'OFL.txt')):
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(httpx.get(URL + name, follow_redirects=True, timeout=120).raise_for_status().content)


def main():
    download()
    catalog = pd.read_csv(ROOT / 'web/catalog.csv')
    text = ''.join(display_name(v) for col in ('composer', 'title') for v in catalog[catalog.score >= 0][col])
    chars = sorted({ch for ch in text if has_cjk(ch)})
    font = instancer.instantiateVariableFont(TTFont(FULL), {'wght': WEIGHT})
    options = subset.Options()
    options.name_IDs = ['*']
    options.layout_features = []
    options.hinting = False
    subsetter = subset.Subsetter(options)
    subsetter.populate(text=''.join(chars) + ' ')
    subsetter.subset(font)
    for record in font['name'].names:       # a modified version takes its own name (OFL 1.1, Reserved Font Names)
        if record.nameID in (1, 3, 4, 6, 16, 17, 21, 22):
            record.string = {1: NAME, 3: f'{NAME}-subset', 4: NAME, 6: NAME, 16: NAME, 17: 'Regular',
                             21: NAME, 22: 'Regular'}[record.nameID]
    OUT.mkdir(parents=True, exist_ok=True)
    font.save(OUT / f'{NAME}.ttf')
    print(f'{len(chars)} characters, {(OUT / f"{NAME}.ttf").stat().st_size / 1e3:.0f} KB')


if __name__ == '__main__':
    main()
