"""Put the web version together in _site/ (what GitHub Pages serves): the page, the app's Python code, fonts, the
catalog, the piece scores and the MediaPipe model. Standard library only, so GitHub's build machine needs nothing.

    python web/build.py                     # build _site/
    python web/build.py --serve             # build, then serve it at http://localhost:8000 (the camera needs
                                            # localhost or https)
"""

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / '_site'
WEB = ROOT / 'web'

# The desktop modules the browser runs (app.py's camera, window and sound card parts are never called there)
MODULES = ['app', 'catalog', 'config', 'events', 'filters', 'gestures', 'hud', 'meter', 'music_data', 'player',
           'rhythm', 'search', 'tempo', 'tracker', 'visuals']
PAGE = ['index.html', 'main.js', 'style.css']


def build():
    if SITE.exists():
        shutil.rmtree(SITE)
    SITE.mkdir()
    for name in PAGE:
        shutil.copy(WEB / name, SITE / name)
    # Python's files, at the same places under py/ as in the repo, so config.ROOT finds the fonts and the catalog
    sources = {f'src/{m}.py': f'src/{m}.py' for m in MODULES}
    sources['web/rv_web.py'] = 'web/rv_web.py'
    sources['data/music/catalog.csv'] = 'web/catalog.csv'      # where catalog.load_catalog reads it
    sources['web/pinyin.json'] = 'web/pinyin.json'                # search's pinyin of the Chinese names
    sources.update({str(p.relative_to(ROOT)): str(p.relative_to(ROOT)) for p in [*sorted((ROOT / 'assets/fonts').glob('*.ttf')), ROOT / 'assets/emoji/emoji_u270c.png', ROOT / 'assets/cjk/RhythmVisionCJK.ttf']})
    files = list(sources)
    for path, source in sources.items():
        (SITE / 'py' / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / source, SITE / 'py' / path)
    (SITE / 'py/files.json').write_text(json.dumps(files))
    shutil.copytree(WEB / 'scores', SITE / 'scores')
    shutil.copytree(WEB / 'drums', SITE / 'drums')      # the drum kit's sounds (web/export_drums.py)
    (SITE / 'model').mkdir()
    shutil.copy(ROOT / 'data/models/holistic_landmarker.task', SITE / 'model/holistic_landmarker.task')
    (SITE / '.nojekyll').touch()        # serve files as they are
    count = sum(1 for p in SITE.rglob('*') if p.is_file())
    size = sum(p.stat().st_size for p in SITE.rglob('*') if p.is_file())
    print(f'Built {SITE}: {count} files, {size / 1e6:.1f} MB')


def serve(port=8000):
    import functools
    import http.server
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(SITE))
    print(f'Serving http://localhost:{port} (Ctrl+C to stop)')
    http.server.ThreadingHTTPServer(('localhost', port), handler).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    build()
    if args.serve:
        serve(args.port)
