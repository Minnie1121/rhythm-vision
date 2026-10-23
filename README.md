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
│   ├── datasets.py     # Download datasets and prepare MIDI loops
│   ├── player.py       # MIDI playback and scheduling
│   ├── visuals.py      # Landmarks, motion trails, and beat indicators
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
├── tests/
│
├── notebooks/                       # Experiments and evaluation
├── requirements.txt                 # Python dependencies
├── README.md                        # Setup and documentation
└── .gitignore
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
