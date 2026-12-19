# Rhythm Vision

Conduct in front of your webcam, and a piece in your meter plays at your tempo: classical piano, pop or a drum
groove. The app follows your beat
while the music plays: conduct faster and it speeds up, slower and it slows down. Hand gestures pause it, change the
volume, set a new tempo and pick another piece.

**Try it in the browser:** https://minnie1121.github.io/rhythm-vision/ (nothing to install; the camera image stays
on your computer). It has all three genres and the search, like the desktop app.

## Run it on your computer

You need Python 3 (tested with 3.13), a webcam and speakers. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
brew install fluid-synth           # the synthesizer; Linux: apt install libfluidsynth3; Windows: downloaded for you
python src/app.py
```

The first run downloads the music and SoundFonts it needs into `data/` (see Data below). `python src/music_data.py` downloads everything ahead of time.

## How to conduct

| Step | Gesture | What happens |
| --- | --- | --- |
| Start | Raise your conducting hand above your shoulder and hold it still | The app gets ready |
| Conduct | Conduct a 2/4, 3/4, 4/4 or 6/8 pattern | The screen shows the meter and tempo it finds |
| Play | Raise an open palm and hold it still (or press Enter) | A piece in that meter starts on a downbeat, at your tempo |
| Tempo | Keep conducting | The music follows your beat; it keeps the last tempo when you stop |
| New tempo | Hold your conducting hand still above your head, then conduct the new tempo | The music changes once the new tempo is steady |
| Volume | Make a fist with your free hand, then slide it right (louder) or left (softer) | Opening the hand lets go |
| Another piece | Swipe a ✌ with your free hand: right for the next piece, left for the previous one | Hold the ✌ still to play the piece shown; an open palm keeps the current one |
| Pause | Open palm, held still | An open palm again carries on |
| Start over | Cross your forearms in an X and hold them | Back to the start from any step |

The screen shows the hints for each step. The conducting patterns drawn on it are traced from
`reference/conducting_patterns.png`.

## Keys

| Key | What it does |
| --- | --- |
| Enter | Play in the meter found |
| 2, 3, 4, 6 | Play in 2/4, 3/4, 4/4 or 6/8 instead |
| Esc | Start over |
| f | Find a piece by name |
| c, p, d | Classical, pop or drums for the next piece; while music plays, a piece of that genre takes over from a downbeat |
| q | Quit |

## Music genres

Press **c**, **p** or **d** before, while or after conducting (or start with `python src/app.py --genre pop`). The
screen shows the keys under the status line.

| Key | Genre | Music | Sound |
| --- | --- | --- | --- |
| c | classical | MAESTRO piano performances, beats from ASAP | FreePats Upright Piano KW |
| p | pop | POP909 piano arrangements of Chinese pop songs | GeneralUser GS (General MIDI) |
| d | drums | Groove MIDI Dataset grooves, looped to 5 minutes | GeneralUser GS drum kit |

If a genre has no piece in the meter you conducted, the screen says so and nothing changes.

## Find a piece

Press **f** to search every piece by composer, artist or title, before or while the music plays. Close spellings
count ("chopn" finds Chopin), and Chinese titles can be typed in pinyin, with or without spaces ("xia yu" finds
下雨天). Up and down move, Enter chooses, Esc closes. While the search box is open, every key is typed into it.

- **Chosen before the music:** raise your hand, conduct the piece's meter, then show an open palm or press Enter.
  The piece plays in its own meter. Esc clears the choice.
- **Chosen while the music plays:** pieces in the current meter are listed first, and one of them takes over from
  the next downbeat. A piece in another meter stops the music and waits for you to conduct its meter.

## Other ways to run it

```bash
python src/app.py --save ruby                     # save the screen with the music, and the landmarks, to data/sessions/
python src/app.py --replay data/sessions/<name>   # play a saved session back, keys included
python src/app.py --replay data/gestures/<take> --auto-confirm --volume 0 --no-window   # a check without a window
python src/app.py --camera 1                      # another webcam
```

## Web version

The website runs the same Python code as the desktop app (in the browser through Pyodide), with MediaPipe's
JavaScript tracker; see `web/rv_web.py`. There is no server: the page is static files, and everything runs on the
visitor's computer. Classical and pop play on a sampled grand piano (POP909's tracks are all piano), and drums on
sounds rendered from the desktop's General MIDI drum kit. Chinese song titles are drawn with a small font cut from
Noto Sans SC. Every push to `main` publishes it to GitHub Pages (`.github/workflows/pages.yml`).

```bash
python web/build.py --serve       # try it at http://localhost:8000 before pushing
python web/export_scores.py       # only after changing a catalog or player.score_from_midi
python web/export_drums.py        # after export_scores, if the drum notes changed (needs lame)
python web/make_cjk_font.py       # after export_scores, if the Chinese names changed
```

## Tests

```bash
python -m pytest tests
```

The tests use synthetic conducting with exact beat times and recorded takes; none needs a webcam.

## Project files

```text
rhythm-vision/
├── src/
│   ├── app.py            # Entry point: the states (idle, ready, conducting, playing, paused), gestures and keys
│   ├── tracker.py        # MediaPipe Holistic tracking of the hands and body
│   ├── filters.py        # One Euro smoothing
│   ├── rhythm.py         # Beat detection
│   ├── tempo.py          # Tempo and beat phase (a phase-locked loop on the beats)
│   ├── meter.py          # Meter detection (2/4, 3/4, 4/4, 6/8)
│   ├── gestures.py       # Start, open palm, crossed arms, volume fist, ✌ swipe
│   ├── search.py         # Find a piece by name: close spellings and pinyin
│   ├── catalog.py        # The pieces of each genre, with their meters and tempos, and picking one for a meter and tempo
│   ├── music_data.py     # Dataset and SoundFont downloads
│   ├── player.py         # MIDI playback through FluidSynth, following the conductor's beat
│   ├── hud.py            # The screen
│   ├── visuals.py        # Wrist trail and beat marks
│   ├── events.py         # Data passed between modules
│   ├── config.py         # Shared settings
│   ├── synthetic.py      # Synthetic conducting takes with exact beat times
│   ├── record.py         # Record conducting takes along to a click track
│   ├── replay.py         # Save, load and replay recorded takes
│   ├── evaluate.py       # Beat detection scored against known beats (F-measure, tempo error)
│   ├── check_session.py  # Replay a recorded session and report lost-wrist frames
│   └── plot_take.py      # Plot a take's wrist motion against the clicks and beats
├── web/                  # The browser version (page, Python bridge, build script, piece scores)
├── tests/                # pytest
├── data/                 # Downloaded datasets, recordings and sessions (only the MediaPipe model is in git)
├── assets/               # Fonts and the ✌ image
├── reference/            # The conducting pattern diagram
├── EDA/                  # Data exploration
├── proposal.md           # The project proposal
├── PLAN.md               # Phases, decisions and their status
├── UI.md                 # Screen layout notes
└── AGENT_LOG_*.md        # Logs of the AI coding agent's work, by date
```

## Data

- **MAESTRO v3** (Google Magenta): piano performances recorded as MIDI, downloaded from Hugging Face.
- **ASAP** (Foscarin et al.): beat and downbeat annotations for MAESTRO performances, which give each piece its meter
  and tempo.
- **POP909** (Wang et al.): 909 pop songs as piano MIDI with beat annotations (MIT licence file; CC BY 4.0 in its
  README).
- **Groove MIDI Dataset** (Google Magenta, CC BY 4.0): drum performances recorded as MIDI.
- **FreePats Upright Piano KW**: the piano SoundFont for classical (CC0).
- **GeneralUser GS v2.0.3** (S. Christian Collins): the General MIDI SoundFont for pop and drums.
- **MediaPipe Holistic**: the hand and body landmark model (`data/models/holistic_landmarker.task`).
