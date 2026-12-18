# Rhythm Vision

A starting point for a Python computer vision project.

## Tentative project structure

```text
rhythm-vision/
│
├── src/
│   ├── app.py          # Entry point, UI, and application state
│   ├── tracker.py      # MediaPipe tracking
│   ├── rhythm.py       # Beat detection, BPM, phase, and prediction
│   ├── gestures.py     # Recognize playback commands
│   ├── music_data.py   # Download datasets and prepare MIDI loops
│   ├── player.py       # MIDI playback and scheduling
│   ├── visuals.py      # Landmarks, motion trails, and beat indicators
│   ├── events.py       # Data passed between modules (MotionFrame, BeatEvent, TempoState, Command)
│   ├── filters.py      # One Euro smoothing
│   ├── synthetic.py    # Synthetic conducting takes with exact beat times
│   ├── record.py       # Record conducting sessions along to a click track
│   ├── replay.py       # Save, load, and replay recorded sessions
│   └── config.py       # Shared settings
│
├── data/
│   ├── models/                     # MediaPipe .task files
│   ├── music/
│   │   ├── [dataset folders]       # Original musics datasets
│   │   └── loops/                  # Prepared MIDI loops; deploy a selected subset
│   ├── gestures/                   # Motion recordings and beat annotations
│   └── README.md                   # Download links, versions, setup instructions
│
├── tests/                           # pytest: python -m pytest tests
│
├── notebooks/                       # Experiments and evaluation
├── reference/                       # Reference material (e.g. conducting pattern diagrams)
├── requirements.txt                 # Python dependencies
├── README.md                        # Setup and documentation
└── .gitignore
```

## Music genres (extended-version branch)

Press **c**, **p** or **d** in the desktop app (or start it with `--genre`) to pick the genre of the music:

| Key | Genre | Source | Sound |
| --- | --- | --- | --- |
| c | classical | MAESTRO piano performances, beats from ASAP | FreePats Upright Piano KW |
| p | pop | POP909 piano arrangements (MIT licence file, CC BY 4.0 in its README) | GeneralUser GS (General MIDI) |
| d | drums | Groove MIDI Dataset grooves (Magenta, CC BY 4.0), looped | GeneralUser GS drum kit |

`python src/music_data.py` downloads everything; the app downloads what is missing on its first run.

## Find a piece (extended-version-search branch)

Press **f** in the desktop app to search every piece by composer, artist or title. Close spellings count ("chopn"),
and Chinese names can be typed in pinyin ("xia yu" finds 下雨天). Up and down move, Enter chooses, Esc closes. A
piece chosen before the music plays in its own meter once you conduct and confirm; chosen while music plays, it takes
over from the next downbeat (or, in another meter, waits for you to conduct it).

## Web version

The app also runs in the browser, with nothing to install: the camera image stays on the visitor's computer. It is
the same Python code as the desktop app (run by Pyodide), with MediaPipe's JavaScript tracker and a sampled piano;
see `web/rv_web.py`. Every push to main publishes it to GitHub Pages (`.github/workflows/pages.yml`).

```bash
python web/build.py --serve       # try it at http://localhost:8000 before pushing
python web/export_scores.py       # only after changing the catalog or player.score_from_midi
```

## Getting started

Create and activate a virtual environment from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## Development

Add tracking logic to `src/tracker.py`.

Planned additions include an application entry point (`src/app.py`),
a dependency list (`requirements.txt`), and model storage (`data/models/`).


## Gesture set

Most common time signature that we will define

conducting gesture -> time signature & tempo (how fast each beat is)
* 4/4
* 3/4
* 6/8
* 2/4


* down beat: strong point down
* 

1. To get a track
* conducting gesture
* put in a time signature and a tempo

2. Adjust the playing track live
* volume up
* volume down
* tempo up
* tempo down
1 action -> 1 outcome and 1 action -> 2 outcomes