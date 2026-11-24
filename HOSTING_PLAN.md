# Hosting Plan: Rhythm Vision on Hugging Face Spaces

**Audience:** a coding agent implementing the web port.
**Goal:** a free, public URL where anyone can conduct with their webcam and hear a piece play in their meter at their tempo — no install.

Read this whole file before writing code. It tells you what to reuse, what to replace, and the exact data contract between Python and the browser.

---

## 1. Decisions already made (do not re-litigate)

- **Host:** Hugging Face Spaces, **free CPU tier**, **Docker SDK** (not the Streamlit/Gradio SDK — we need a real WebRTC data channel for low-latency audio).
- **Audio moves to the browser.** The server does NOT render or play audio. FluidSynth, the soundfont, `sounddevice`, and `pyfluidsynth` are removed from the deployed server. Note events are computed server-side and played client-side with a JS soundfont piano.
- **Tracking stays on the server.** Webcam frames are sent to Python; MediaPipe runs there. This reuses the existing tracker/rhythm/state code unchanged.
- Target users: a grader and a few classmates, not scale. Correctness and "it works from a link" beat performance tuning.

---

## 2. Architecture

```
Browser (static HTML/JS)                     HF Space (Docker: FastAPI + aiortc)
─────────────────────────                    ─────────────────────────────────────
getUserMedia webcam ──video track──────────► aiortc receives frames
                                               → HolisticTracker.process()
                                               → MotionFrameBuilder → MotionFrame
                                               → Session.update(frame)   (reused as-is)
                                               → WebPlayer captures Score + ConductorClock
JS audio scheduler  ◄──RTCDataChannel (JSON)── server pushes state + clock position
  plays notes on                                 (~20–30 Hz) and the full Score on confirm
  smplr piano via Web Audio
overlay canvas      ◄──(landmarks in JSON)──── (optional: draw landmarks/beat dot client-side)
```

**Why this shape:** the hard real-time audio (glitch-free note scheduling) happens locally in the browser on its own audio clock. The network only carries a stream of "current score-beat position + tempo" updates; the browser dead-reckons between them. This matches the existing design where `ConductorClock` already separates *grid* (tempo/phase) from *score position*.

---

## 3. What to reuse unchanged

These modules already have the right seams. Do **not** rewrite them:

- `src/events.py` — `MotionFrame`, `BeatEvent`, `TempoState`, `Command`.
- `src/tracker.py` — `HolisticTracker`, `MotionFrameBuilder`, `landmarks_dict`, `conductor_view`.
- `src/rhythm.py`, `src/tempo.py`, `src/meter.py`, `src/filters.py`, `src/gestures.py` — all tracking/beat/gesture logic.
- `src/app.py` — `Session`. **Key seam:** `Session(catalog=..., make_player=...)`. The docstring on `Session` already states the player contract: `make_player(score, clock)` returns an object with `start()` (returns the time its first block sounds), `stop()`, `.latency`, and `.renderer.finished`. We exploit this to inject a browser-backed player.
- `src/catalog.py` — `load_catalog`, `pick_tracks`, `track_segment`, `asap_segments`.
- `src/player.py` — reuse `Score`, `score_from_midi`, `load_track`, `ConductorClock`, `conductor_beats`. Do **not** reuse `Renderer`, `Player`, `preferred_output`, `import_fluidsynth` (these are the FluidSynth/sound-card path we're replacing).

## 4. What to build

### 4.1 `src/web_player.py` — the server-side audio replacement

A drop-in for `default_player` that satisfies the `make_player(score, clock)` contract but produces **no audio**. It just holds the `Score` and `ConductorClock` so the server loop can read them.

```python
# Sketch — adjust to match the real contract in app.py Session._play / ._follow.
from time import monotonic

class WebPlayer:
    """Stands in for player.Player. No sound card: the browser plays the audio.
    Exposes the Score and clock so the server can stream note schedule + position."""
    def __init__(self, score, clock, volume=1.0):
        self.score = score            # player.Score (beat positions of note events)
        self.clock = clock            # player.ConductorClock
        self.volume = volume
        self._started = None
        class _R:                     # minimal stand-in for renderer.finished
            finished = False
        self.renderer = _R()

    def start(self):
        # Session._play expects start() to return "the time its first block sounds".
        # There is no sound card, so anchor to now; the browser aligns to its own clock.
        self._started = monotonic()
        return self._started

    def stop(self):
        self._started = None

    @property
    def latency(self):
        return 0.0
```

Notes for the implementer:
- `Session._play` calls `clock.set_grid(...)`, `clock.start(...)`, then `self.player.start()`, and keeps updating `clock` via `_follow`. All of that stays. `WebPlayer` just needs to exist and expose `.volume`, `.renderer.finished`, `start()`, `stop()`.
- `.renderer.finished` must flip to `True` when the piece ends so `Session._follow` returns to Idle. Compute it from `clock.position(now) >= score.end`. Update it on each server tick (see 4.2) rather than only in the dataclass.
- Pass volume changes through to the browser: the browser applies gain; the server just forwards `player.volume`.

### 4.2 `server/app.py` — FastAPI + aiortc signaling and frame loop

Responsibilities:
1. Serve the static frontend (section 4.3) at `/`.
2. `POST /offer` — accept a WebRTC SDP offer, add the incoming video track, create one `RTCDataChannel` named `"rv"`, return the answer. (Standard aiortc pattern.)
3. For each incoming video frame: convert to `ndarray` (`frame.to_ndarray(format="bgr24")`), feed the existing pipeline:
   ```
   builder.keep_off = session.hand_kept_off
   motion = builder.update(t, landmarks_dict(tracker.process(image, ts_ms)))
   tempo  = session.update(motion)
   ```
   Reuse `camera_frames` in `src/app.py:257` as the reference for the exact calls (`HolisticTracker`, `MotionFrameBuilder`, `landmarks_dict`, monotonic timestamp in ms, `builder.keep_off`).
4. On a **separate ~20–30 Hz timer** (not per video frame — frames may arrive irregularly), send a JSON `state` message on the data channel (section 5).
5. Handle inbound data-channel messages: key presses (`enter`, `esc`, meter digits `2/3/4/6`) → `session.key(name, t)`; and `start`/`volume` hints if you add UI buttons.
6. On confirm (state transitions to `playing`), send the full `score` message **once** (section 5).

Run MediaPipe in a worker thread or `run_in_executor` — it is CPU-bound and must not block the event loop.

### 4.3 `server/static/` — the browser frontend

Plain HTML + JS (no build step — keep it simple for a student project and for the Docker image). Files: `index.html`, `main.js`, `style.css`.

Responsibilities:
- `getUserMedia({video:true})`, create `RTCPeerConnection`, add the camera track, create/receive the `"rv"` data channel, POST the offer to `/offer`.
- Show the live camera locally (`<video>` element, mirrored to match the "conductor's view"). You do **not** need the server to send video back — overlay beat/landmark dots on a `<canvas>` from the `state` JSON instead (less bandwidth, lower latency).
- Render the `message` lines (the same strings `Session.message()` returns) as an on-screen HUD.
- **Audio scheduler** (the core of the browser rework) — section 6.
- Buttons/keys for `enter` (confirm), `esc` (restart), and meter `2/3/4/6`, sent over the data channel.

---

## 5. Data contract (server → browser, JSON over the `"rv"` data channel)

Keep messages small and send `state` at ~20–30 Hz.

**`state`** (every tick):
```json
{
  "type": "state",
  "t": 123.45,                      // server monotonic seconds (browser only uses deltas)
  "state": "playing",               // idle|ready|conducting|playing|paused
  "message": ["Playing: ...", "..."],// exactly Session.message(tempo)
  "meter": "4/4",
  "bpm": 92.0,
  "position": 37.482,               // clock.position(now): current SCORE-beat position, or null
  "playing": true,                  // state == 'playing' (not paused/idle)
  "volume": 1.0,
  "overlay": {                      // optional, for the canvas; omit landmark spam if bandwidth is tight
    "wrist": [0.42, 0.63],          // conductor-view coords, y up, 0..1
    "beat_dot": true                // true on the frame a BeatEvent fired (for a flash)
  }
}
```

**`score`** (once, when a track is confirmed):
```json
{
  "type": "score",
  "title": "Composer: Title (4/4)",
  "end": 128.0,                     // Score.end, in score beats
  "events": [                       // from player.Score; include only NOTE_ON/NOTE_OFF/CONTROL you will play
    {"beat": -0.5, "kind": 2, "a": 60, "b": 80},   // kind: 0=NOTE_OFF 1=CONTROL 2=NOTE_ON (see player.py)
    {"beat":  0.0, "kind": 2, "a": 64, "b": 72}
  ]
}
```
Build `events` by zipping `score.beat / kind / a / b`. For a first cut you may **ignore CONTROL (pedal) events** and play only note on/off — simpler, still musical. Note it as a known simplification.

**browser → server:** `{"type":"key","name":"enter","t":<browser audio time>}` etc.

---

## 6. Browser audio scheduler (the bulk of the rework)

Use **[smplr](https://github.com/danigb/smplr)** `SplendidGrandPiano` (maintained, loads piano samples from a CDN, Web Audio native). `Tone.js` + a sampler is an acceptable alternative. Avoid the unmaintained `soundfont-player` unless the others fail.

Algorithm (classic Web Audio look-ahead scheduler):
1. On the `score` message: store `events` sorted by `beat`; reset a cursor to the first event index; create the piano.
2. Maintain a locally-estimated **score position** `pos(audioTime)`:
   - From each `state` message take `position` and `bpm`. Convert bpm to beats/sec (**careful with 6/8**: `bpm` counts eighths — 6 per bar — the server already accounts for this; treat `position` units as *score beats* and advance at `bpm/60` score-beats per second).
   - Dead-reckon between messages: `pos = lastPosition + (now - lastMsgAudioTime) * bpm/60`.
   - Smooth toward each new `position` rather than snapping (e.g. close the gap over ~100 ms) to avoid jitter — mirrors how `ConductorClock` closes gaps over `PLAYER_CORRECT_BEATS`.
   - When `playing` is false (paused/idle) freeze `pos`.
3. Every ~25 ms, look ahead ~120 ms: for each event whose `beat <= pos(now + lookahead)` and not yet fired, schedule it on the piano at the Web Audio time corresponding to its beat (`audioCtx.currentTime + (event.beat - pos(now)) * 60/bpm`). Apply `velocity = b` and master `gain = volume`.
4. On re-anchor (a large jump in `position`, or `state`→`idle`): stop all notes, reset the cursor to the new position.

Acceptance: notes land on the conductor's beats within perceptual tolerance; no stuck notes on pause/stop; tempo changes track within a beat or two.

---

## 7. Assets on the Space (keep the image small)

- **MediaPipe model** `data/models/holistic_landmarker.task`: commit via **git-lfs**, or download in the Dockerfile at build time. Confirm `tracker.py:MODEL_PATH` resolves on the Space.
- **MIDI + beat annotations:** do NOT ship all of MAESTRO. Pre-select a **small subset** — at least one track per meter (`2/4, 3/4, 4/4, 6/8`), ideally 2–3 each — and bundle only those MIDI files plus their ASAP beat/downbeat annotations. Build a **trimmed catalog** that `load_catalog`/`pick_tracks` can read so `Session._play` finds a track offline. See `README.md` ("deploy a selected subset") and `src/catalog.py`.
- **No soundfont on the server** — the browser's smplr loads piano samples from its own CDN. Remove `SOUNDFONT_PATH`/`download_soundfont` from the server path.
- Verify nothing in the server import graph pulls in `fluidsynth`/`sounddevice`. `music_data.py` and `player.py` import those lazily — keep the web server off those code paths.

---

## 8. Dependencies for the Space

Create `server/requirements.txt` (server only — much smaller than the dev `requirements.txt`):
```
fastapi
uvicorn[standard]
aiortc
av
opencv-python-headless        # headless: no GUI libs on the Space
mediapipe
numpy
pandas
pretty_midi
huggingface_hub               # only if the model is pulled at runtime
```
Explicitly NOT included: `pyfluidsynth`, `sounddevice`, `mir_eval`, `pytest`, `opencv-python` (use the headless build).

`Dockerfile` (sketch):
```dockerfile
FROM python:3.11-slim
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# HF Spaces expose port 7860
EXPOSE 7860
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
```
Keep `src/` importable from `server/app.py` (set `PYTHONPATH=/app/src` or use package-relative imports).

---

## 9. Deployment steps

1. Create a Space: **SDK = Docker**, hardware = **CPU basic (free)**, visibility = Public.
2. The Space is a git repo. Add it as a remote and push (model file via git-lfs if committed):
   ```
   git remote add space https://huggingface.co/spaces/<user>/rhythm-vision
   git push space main
   ```
3. Watch the build logs on the Space page; first build is slow (mediapipe + av wheels).
4. Open the Space URL, grant camera permission, test the full flow (section 10).
5. HF requires a `README.md` header block for Spaces metadata — add it to the repo root README or a Space-specific one:
   ```
   ---
   title: Rhythm Vision
   emoji: 🎵
   sdk: docker
   app_port: 7860
   pinned: false
   ---
   ```

---

## 10. Acceptance test (manual)

On the live URL, in Chrome, with a webcam:
1. Camera preview appears, mirrored.
2. Raise conducting hand above shoulder, hold still → HUD shows **Ready**.
3. Start conducting → **Conducting**, meter + BPM appear.
4. Open palm (or Enter button) → **Playing**, piano starts on a downbeat and follows your tempo.
5. Speed up / slow down → the music tracks within a beat or two.
6. Flat hand held, moved up/down → volume changes.
7. Open palm → **Paused** (music stops, no stuck notes); open palm again → resumes.
8. Cross forearms (or Esc) → back to **Idle**, music stops.

Also confirm: works after a cold start (free Spaces sleep when idle — first load ~30 s); second browser/tab works independently.

---

## 11. Known risks & honest limits (tell the user, don't hide)

- **Latency:** frames round-trip to the server, so the conducting *feel* is looser than the desktop app (expect ~100–300 ms). The browser dead-reckoning (section 6) hides most of it for audio, but gesture response lags.
- **Free CPU only:** MediaPipe Holistic is heavy. If the frame rate is too low, downscale frames before `tracker.process`, cap input to ~15 fps, or switch to a lighter MediaPipe task (hands+pose separately). Measure before optimizing.
- **Cold starts / sleep:** free Spaces sleep; first visit is slow. Acceptable for a class demo.
- **Pedal/dynamics:** if CONTROL events are skipped in v1, piano sounds drier than the FluidSynth desktop version. Add pedal later.
- **Two-way WebRTC on a shared host:** aiortc needs STUN (and sometimes TURN) to traverse NAT. Configure a public STUN server (`stun:stun.l.google.com:19302`); most campus/home networks work without TURN, but some locked-down networks may not — note this to the user.

---

## 12. Suggested build order

1. `server/app.py` serving a static page + echoing a hard-coded `state` message → prove the data channel works in the browser.
2. Wire in `HolisticTracker` + `MotionFrameBuilder` + `Session` with `WebPlayer`; stream real `state` + landmark overlay. (No audio yet — visual demo is already deployable.)
3. Build the trimmed catalog + MIDI subset; emit the `score` message on confirm.
4. Browser audio scheduler with smplr (section 6).
5. Volume, pause/stop edge cases, 6/8 timing check.
6. Deploy to HF; run section 10; tune frame rate if needed.

Stop after step 2 is itself a valid milestone — a public, working *visual* demo — if time runs short.
