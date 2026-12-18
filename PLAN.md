# Rhythm Vision — Build and Test Plan

Oct 23, 2026

We build in five phases, each closed by a test that must pass before the next starts. Synthetic conducting data tests the rhythm code from day one, and team recordings with a click track give the real benchmark.

## Status

Phase 1 is done: 36 tests pass and a live take replayed with 0% of frames missing the wrist. Phase 2 is done: the beat detector passes its synthetic gate, and the recordings gate is partially met by team decision (see Phase 2). Phase 3 is done: synthetic gates pass, and the recordings gate is partially met by team decision, with known problems listed under Phase 3 to revisit. Phase 4 is in progress: catalog, picker, player and app states are built; its gate is not met yet. Phase 5 is in progress: gestures are built, and the app's new screen (Arcade look, `hud.py`) the hand-above-head tempo change and V-swipe piece picking are built and await a live check. Phase 6 (the web version on GitHub Pages, Dec 17) is in progress: it runs in Chrome on a recorded take and awaits a live check and the first deploy. Phase 7 (genres: classical, pop and drums, on the `extended-version` branch, Dec 17) is in review: built and tested offline, awaiting a live listen. Phase 8 (find a piece by name, on the `extended-version-search` branch, Dec 17) is in review: built and tested offline, awaiting a live try. Per-phase progress is under Phase progress below.

| Area | State | How it was checked |
| --- | --- | --- |
| `tracker.py`: MediaPipe Holistic (face, pose, both hands) with webcam preview | Built | Runs live |
| MAESTRO MIDI + metadata from Hugging Face | Built | Files byte-identical to the official release (MD5); 1,276 pieces |
| MAESTRO audio, fetched per file from the 108 GB zip | Built | One 19 MB WAV in 6 s |
| ASAP beats, downbeats and meters joined to MAESTRO | Built | 519 pieces; beats sit a median 2 ms from MIDI note onsets |
| Gesture set draft and conducting-pattern reference | Draft | README and `reference/conducting_patterns.png` |
| Phase 1 foundations: data shapes, smoothing, conductor-view tracking, synthetic takes, recorder, replay | Built | 36 pytest tests; real-photo check of wrist labels and mirror flip |
| Phase 2: `rhythm.py` beat detector and tempo, `evaluate.py`, recorder upgrades, 25 recorded takes | Built | 64 pytest tests; synthetic F 0.97-0.98, BPM error ≤ 1.3%; recordings mean F 0.56-0.64 (bars 2-7, lag removed) |
| Phase 3: `tempo.py` phase-locked loop, `meter.py`, `RhythmTracker`, hand picker fix | Built | 90 pytest tests; synthetic meter 71/72, lock 4 beats, predictions 6-15 ms; recordings meter 19/24, predictions median 28-53 ms |
| Phase 4: `catalog.py`, `player.py` (FluidSynth), `app.py` states and meter confirmation | Built, runs live | 101 pytest tests; note placement within 0.01 ms; played along with all 24 recordings offline (`evaluate.py --playback`) |
| `gestures.py`, `visuals.py` | Built, runs live | pytest tests (open palm, crossed arms, volume lever, wrist trail) |
| `hud.py`: the app screen, Arcade look (UI.md) | Built; live camera check pending | 155 pytest tests in all; screenshots of a synthetic session in every state |

## Definitions to agree on

These must be written down before coding, because rhythm, gestures and evaluation all depend on them. Defaults are proposals; change any you disagree with.

**Motion and beats**

| Item | Proposed definition |
| --- | --- |
| Coordinate frame | MediaPipe normalized x, y; flip x so it matches the conductor's own view (webcam is mirrored); flip again for left-handed conductors; y measured upward |
| Smoothing | One Euro filter on the tracked wrist (or head) point |
| Beat (ictus) | A local speed minimum with a sharp direction change, after a stroke of at least a minimum size, at least 250 ms after the previous beat |
| Downbeat | The beat that ends the longest downward stroke from the top of the pattern |
| Meter templates | From the reference diagram, directions between beats: 2/4 = D, U · 3/4 = D, R, U · 4/4 = D, L, R, U · 6/8 = D, L, L, R, R, U (the slow 6/8 pattern is the only 6/8; fast 6/8 is out of scope) |
| Tempo range | 40–200 BPM; outside it, assume a doubled or halved beat |
| Tempo estimate | Median beat interval over the last 4 beats, then smoothed by a Kalman filter or phase-locked loop |
| Locked | Tempo stays within ±3% for 4 consecutive beats; time-to-lock is measured from the first beat to that moment |

**Interaction**

| Item | Proposed definition |
| --- | --- |
| Hand roles | One hand only: its conducting pattern gives both the time signature and the speed |
| States | Idle → Ready → Conducting → Playing ↔ Paused → Idle |
| Start | Dominant hand raised above the shoulder and still for 0.5 s |
| Command rule | Fires after a 0.4 s hold with the hand still, then a 1 s cooldown; one gesture has one meaning per state |
| Commands | conduct a 2 bars, and the time signature and tempo shown pick and start a matching track from the library. Later: adjust the playing track live (louder/softer, tempo ±5%, stop, pause/resume) |
| While playing an instrument | Not for now; revisit once conducting works |

**Music and timing**

| Item | Proposed definition |
| --- | --- |
| Track library | MAESTRO pieces covered by ASAP (beats from ASAP), Groove MIDI (beats from its own grid), our own loops in 2/4, 3/4, 4/4, 3/8, 6/8. In 6/8 our BPM counts eighth notes (6 per bar) but ASAP marks 2 beats per bar, so ASAP 6/8 beats are split in 3 before matching |
| MIDI playback | Convert note times to beat positions using the track's beats; play beat positions at the conductor's tempo through FluidSynth |
| Audio playback | Time-stretch the recording so its local tempo matches the conductor |
| Demo set | 8–12 pieces under 3 minutes, at least two per target meter |
| Latency budget | Camera, tracking, beat decision and audio output measured separately; beat prediction schedules notes early by the measured total |

## Module interfaces

Fix these data shapes first so each person can build and test a module alone. Every module takes a timestamped input and returns plain data, which lets recorded sessions be replayed offline.

```python
@dataclass
class MotionFrame:          # tracker.py -> rhythm.py, gestures.py
    t: float                # seconds, monotonic
    wrist: tuple | None     # dominant-hand (x, y), conductor-view frame
    head: tuple | None
    hands: dict             # 'left'/'right' -> 21 landmarks

@dataclass
class BeatEvent:            # rhythm.py -> app.py, visuals.py
    t: float
    strength: float         # stroke size, used for downbeats
    is_downbeat: bool

@dataclass
class TempoState:           # rhythm.py -> app.py, player.py
    bpm: float
    phase: float            # 0..1 position within the current beat
    beat_in_bar: int
    meter: str | None       # '2/4', '3/4', '4/4', '6/8'
    next_beat_t: float      # predicted
    locked: bool

@dataclass
class Command:              # gestures.py -> app.py
    name: str               # 'louder', 'softer', 'tempo_up', 'stop', ...
    value: float | None
    t: float
```

The flow is `tracker → smoothing → rhythm + gestures → app (states) → player`, with `visuals` reading from all of them.

## Build plan

Five phases follow the proposal's weeks. A phase is done only when its test gate passes; Claude builds every phase (Agent Track), and the team records the test sessions.

| Phase (proposal weeks) | Build | Test gate | Status |
| --- | --- | --- | --- |
| 1. Foundations (3) | Interfaces above; One Euro smoothing; synthetic trajectory generator from the reference patterns; recording tool that saves video, landmarks and click times | Generator produces all 4 meters at a chosen BPM; a recorded session replays with identical landmarks | Done |
| 2. Beats and tempo (3–4) | Beat detection on the wrist; tempo estimate; offline evaluation script | Synthetic: beat F-measure ≥ 0.95 and BPM error ≤ 2%. Team recordings: F-measure ≥ 0.8 | Done (recordings gate partially met) |
| 3. Prediction and meter (5–6) | Kalman filter or phase-locked loop; downbeat and meter templates; ~~finger-count fallback~~ (dropped, team decision Nov 2) | Meter accuracy ≥ 90% on 2/4, 3/4, 4/4 and 6/8; time-to-lock ≤ 4 beats; predicted beats within 40 ms | Done (recordings gate partially met) |
| 4. Playback and commands (7–8) | Track picker from the conducted meter and tempo; beat-position MIDI player with FluidSynth; audio time-stretch; state machine in `app.py` | Player timing jitter ≤ 5 ms; picked track matches the conducted meter and tempo in ≥ 90% of takes | In progress |
| 5. Integration and evaluation (9–11) | Visuals; full benchmark on all recordings; demo set | All metrics below reported; end-to-end latency measured; demo runs 10 minutes without a restart | In progress |

## Phase progress

Updated when a phase's steps or test gate change. A phase moves to Done only when its gate passes.

### Phase 1: Foundations (Done)

- [x] `src/events.py`: shared data shapes (`MotionFrame`, `BeatEvent`, `TempoState`, `Command`)
- [x] `src/filters.py`: One Euro filter, tuned for beat timing (min cutoff 3 Hz, beta 20)
- [x] `src/tracker.py`: MediaPipe wrist to conductor view (mirror flip, y up, left-handed flip); conducting hand picked by movement; low-visibility wrists dropped
- [x] `src/synthetic.py`: synthetic takes for 2/4, 3/4, 4/4, 6/8 with exact beats, tempo ramps, jitter, sloppiness, dropout
- [x] `src/record.py`: click-track recorder saving video, landmarks and click times
- [x] `src/replay.py`: save, load and replay sessions
- [x] Gate, synthetic part: 36 tests pass (all meters at 60/90/120 BPM; directions match the reference; replay gives identical frames)
- [x] Gate, live part: team records one take with `record.py`, it replays, fewer than 5% of frames miss the wrist (checked with `src/check_session.py`: 0 of 407 frames missing, replay identical, 19.5 fps measured)
- [x] Decided: the synthetic stroke into beat 1 now drops straight down, as in the reference (36 tests still pass)

Findings carried forward: beats must be found from 2D speed and direction change, because the lowest point drifts up to 100 ms on sideways beats; frame times are when the camera returns a frame, so camera delay is measured in phase 5.

### Phase 2: Beats and tempo (Done, recordings gate partially met)

- [x] `src/rhythm.py` beat detector: sharp turn in the wrist path (velocity before vs after), down-then-up only, minimum stroke size, at least 250 ms apart. Reports each beat about 0.2 s after it happens, with the beat's own time
- [x] Tempo: median of the last 4 beat intervals, kept within 40-200 BPM
- [x] `src/evaluate.py`: beat F-measure (`mir_eval`, +-70 ms) and median BPM error, on synthetic takes and recordings; `--middle-bars` scores bars 2 to second-to-last, `--lag-correct` removes each take's own median lag
- [x] Gate, synthetic part: F 0.97-0.98 and BPM error 0.7-1.3% across 2/4, 3/4, 4/4, 6/8 at 60/90/120 BPM, also with 20 fps, tracking noise, sloppy strokes, late/early beats and 5% lost wrist
- [~] Gate, recordings part: F >= 0.8. **Partially met** (team decision, Oct 27): 2 of 16 clean takes pass. Bars 2-7 with each take's lag removed: mean F 0.64 on Ruby's second set, 0.56 on Minnie's new set. Raw F (whole take, no correction): 0.32-0.35
- [x] Recordings: Ruby (two sets) and Minnie, 2/4, 3/4, 4/4, 6/8 at 90 and 120 BPM. 60 BPM not recorded
- [x] `src/record.py`: background camera reader (newest frame only), full-screen window, keep/redo screen with the wrist-loss share; `src/check_session.py`, `src/plot_take.py` (plots in `images/`)

**Why the gate is closed as partially met.** The app needs the meter, the tempo and a stable phase, not each beat within 70 ms of a click. In bars 2-7 the downbeat is the biggest drop of its bar in 90% of Ruby's bars and 83% of Minnie's (excluding a take with the hand out of frame). Phase 3's gates (meter accuracy, time-to-lock, tempo error, prediction error) test what the app needs on the same recordings; if meter accuracy fails, the detector is revisited.

Findings:
- Real hands do not bounce like the synthetic model. The hand drops, stops, then rises. The last beat of the bar (beat 3 in 3/4, beat 4 in 4/4) is often an upward sweep with no turn at the click, so it is found 40-190 ms early. Beat 1 is usually found late, because the big drop starts near the click.
- Detected beats lag the clicks by 50-200 ms, differing per take; it is people following a click plus camera delay. Within a take, beats scatter 30-90 ms around the lag. Even searching only near each true click, the best motion feature fits a constant lag within 70 ms for only about 56% of beats, so F >= 0.8 at 70 ms against clicks is not reachable for most takes.
- 120 BPM takes score clearly better than 90 BPM takes for both people.
- Tuning does not generalise: two attempts (settings grid, then sideways turns and a tempo-based minimum gap) improved the tuning set but not the held-out set, and the tempo-based gap can lock onto half the tempo. Both were reverted.
- Recording quality matters: the camera buffer fix and better framing raised tracking from about 20 to 27 fps and cut wrist-outside-image from a median of 11% to 1%. The tracking check still counts a wrist guessed outside the image as present; it should count it as missing.
- The last beat of a take is never found (no frames follow it); the count-in produces extra beats unless excluded.

### Phase 3: Prediction and meter (Done, recordings gate partially met)

- [x] `src/tempo.py`: phase-locked loop on a beat grid (phase pulled by each beat's error, period toward the median of the last 5 beat intervals); missed beats skipped, extra beats ignored, restart after 3 extras in a row or when the grid runs at double or half the beat
- [x] `src/meter.py`: meter and downbeat from the drop into each beat; the true meter separates downbeat drops from the others best. Reported after 12 beats (two bars of 6/8)
- [x] Locked state (tempo at 4 consecutive beats within ±3%) and time-to-lock; `RhythmTracker` in `rhythm.py` gives `TempoState` per frame
- [x] `src/evaluate.py --tracking`: meter, downbeat accuracy, time-to-lock, next-beat prediction error, on synthetic takes and recordings (clicks plus the take's lag as truth, count-in clicks included)
- [x] Gate on synthetic takes: meter 71/72, lock after 4 beats (12 with tracking noise), predictions 6-15 ms. 86 tests pass
- [~] Gate on recordings: meter ≥ 90%, lock ≤ 4 beats, predictions ≤ 40 ms. **Partially met** (team decision, Nov 2), after the hand picker fix: meter 19/24 (79%); lock within 4 beats in 2 of 24 takes, median 9-14 beats per set; predictions median 28 ms (ruby-v2), 53 ms (Minnie), 43 ms (Ruby first set)
- [x] Tried and reverted: a line fit through the last 12 beats for tempo and phase (meter and prediction got worse; one take locked onto double tempo); the sideways pattern added to the meter score (no gain on recordings, synthetic meter fell from 12/12 to 9/12)

Settings were chosen on `ruby-v2_*` and checked on Minnie's new set (held out) and Ruby's first set. Findings so far: the motion carries the meter (at the end of each take the best-scoring meter is right in 8/8 of Ruby's second set and 6/8 of Minnie's); 6/8 is the weak meter (3 of the 4 misses) and is briefly called 3/4 when first reported; lock and prediction suffer from beats within a bar being uneven by up to about 20%. The sideways pattern does tell the meters apart when read at the click times (6/8 vs 3/4, 4/4 vs 2/4), but not at the detected beat times, which are 50-200 ms off.

- [x] Tried and reverted (Nov 2): option 2, reshaping the detector. Moving the last beat to the fastest point of its upward sweep helped the tuning set (lock within 4 beats in 4 of 8 takes instead of 1) but cost one correct meter on each held-out set, whether the last beat was picked by the size of the rise or by grid position. The start of the big drop as beat 1 fits the clicks worse than the current detector. Details in `AGENT_LOG_11022026.md`

- [x] Fixed (Nov 2): the hand picker followed the resting hand when it hung below the frame (up to 188 switches in a take; now at most 2). Guessed wrists outside the image no longer pick the hand, and a take is left out of the benchmark when the wrist is unseen in more than 20% of its frames (none is now). Recordings after the fix: meter 19/24, F 0.59-0.70, details in `AGENT_LOG_11022026.md`

- [x] Fixed (Nov 17): the beat grid threw away late downbeats. Conductors land beat 1 about 0.4 of a beat late, right at the grid's 0.4 limit for a beat to count, so 1 in 6 detected downbeats in 4/4 (1 in 5 in 6/8) were discarded, and the meter check then skipped those bars for the true meter but not for 2/4. `PLL_OUTLIER` raised from 0.4 to 0.5 (every beat goes to its nearest grid beat). Recordings: meter 19/24 → 21/24; meter right when first shown 12/24 → 15/24; shown in 24/24 (was 23); picked track 11/24 → 14/24; music starts after 5.5 s (was 6.6); lock and prediction unchanged; synthetic results and beat F unchanged. Cost: a sudden tempo jump above about 20% no longer restarts the grid; on beat-time simulations 120 → 70 BPM settles in 6 beats instead of 3, with predictions about 100-130 ms off during the change instead of 30-70 ms. Tested in `test_pll_follows_a_big_sudden_tempo_jump`. Still wrong: Minnie 4/4 @ 90 and @ 120 (called 2/4), Ruby first set 3/4 @ 90 (called 6/8)
- [x] Fixed (Nov 17, team request after live testing: beats were found from the body when the hand was out of view, and moving the body or the other arm changed the music's tempo):
  - The conducting wrist counts only if MediaPipe's hand model saw that hand in the last second (`HAND_SEEN`). The pose model always places a wrist, following the body, even out of view. The hand model misses the hand in about half the frames near a beat (motion blur; 44% seen near beats, 6% in one take), so a per-frame check was not usable; the 1 s check blocks 3 of 10,997 conducting frames on the recordings and changes no score. Dropping wrists outside the image instead was tried and rejected (beat F 0.656 → 0.620, downbeats 15/23 → 12/23: strokes dip below the frame)
  - Beats are found from the wrist relative to the body (the shoulder's movement since first seen is taken off). Recordings: beat F 0.656 → 0.688, prediction error 45 → 38 ms (now within the 40 ms target), picked track 14/24 → 15/24, music beats 56 → 47 ms from the click, downbeats right 15/23 → 17/23; music starts after 6.0 s (was 5.5). Meter and synthetic results unchanged
  - While the music follows the conductor, the free hand cannot become the conducting hand (it could, by moving more). With the tempo frozen (wrist gone) either hand may take over, as before. Following the conductor's tempo only when it is steady (locked) was tried and rejected: the conductor counts as steady only 44% of the playing time, and music timing fell from 46 to 61 ms
- [x] Recordings (Nov 17): 11 new takes (set B), scored apart from the original 24 (set A) so earlier results stay comparable: Minnie 4/4 @ 90 and @ 120 and Ruby 3/4 @ 90 re-recorded, and the first 60 BPM takes (all four meters, Ruby and Minnie). Tracked at only about 15 fps (the camera gave 31-35; the laptop was slower than on Oct 27, 23-28 fps); thinning set A to 15 fps explains only part of set B's lower scores. The re-recorded 4/4 takes get 4/4; Ruby's 3/4 @ 90 is again called 6/8 (as in her first set)
- [x] Recordings (Nov 22): 5 takes (set C), Ruby at 60 BPM in all four meters, tracked at 21.2-21.6 fps with 0-2.5% of frames missing the wrist. Meter: 2/4 and 6/8 right, 3/4 called 2/4, 4/4 none (extra small turns after beat 1, last beat missed). The 2/4 take's downbeats were relabelled by hand (Ruby was one beat off the click; see `label_note` in its meta.json). Two takes at 9-10 fps (Low Power Mode on, a different Python and mediapipe) were re-recorded. The recorder now shows the conducting wrist live and why it is lost (`src/visuals.py`). Details in `AGENT_LOG_11222026.md`
**Why the gate is closed as partially met.** The synthetic gates pass and the meter is right in about 4 of 5 recordings. Three detector reshapes did not transfer to held-out takes, and the finger-count fallback was dropped. Phase 4 lets the team hear whether the timing is good enough, and a meter confirmation step in the app covers the meter misses.

**Known problems, to revisit if Phase 4 playback is not good enough** (details in `AGENT_LOG_11022026.md`):
- **Meter wrong in 5 of 24 recordings.** Two pick a meter with half or double the bar (Minnie 4/4 @ 90 called 2/4, Ruby first set 3/4 @ 90 called 6/8); three never report one (ruby-v2 2/4 @ 120, Minnie 4/4 @ 120, Ruby first set 6/8 @ 90) because they never collect enough clean bars. Reporting the best guess anyway does not help (still 19/24). Cause of the missing clean bars (missed beats or grid restarts) not investigated.
- **Slow start.** The meter needs at least 12 beats and lock takes a median of 9-14 beats, so music would start after 3-4 bars (about 6-10 s at 90 BPM), not 2.
- **Loose timing.** Beats within a bar are uneven: the detector finds beat 1 about 50-130 ms late and the last beat 40-100 ms early, relative to the other beats. Prediction error is above 40 ms for Minnie and Ruby's first set.
- **Tempo error** per take 1-10% against the 3% target.
- **Small benchmark.** 24 takes from two people, no 60 BPM; one take moves meter accuracy by 4 points.

**Ways to fix them later:**
1. Learn each beat position's offset from the grid in the tracker once the meter is known (best candidate for lock and timing). Fitted per take, it would put 83-84% of beats within 70 ms instead of 59-69% (an upper bound). Relies on a correct meter, so build it after the meter confirmation step.
2. Find why the three takes never report a meter.
3. Record more people and 60 BPM takes, to know whether 79% is the real meter accuracy.

### Phase 4: Playback (In progress)

- [x] Track catalog, MAESTRO part (`src/catalog.py`, saved to `data/music/catalog.csv`): meter, typical tempo (6/8 in eighths: ASAP's 2 beats per bar times 3), share of steady beats and length for each ASAP segment with a single target meter. 349 tracks (4/4 182, 3/4 68, 6/8 60, 2/4 39), 283 within 40-200 BPM
- [ ] Track catalog: Groove MIDI, own loops. Needed most for slow 6/8 (0-1 pieces within 10% of any tempo below 95 BPM) and 3/4 (1-6 pieces per tempo); 2/4 has none below 65 or above 170 BPM
- [x] Track picker: closest tempo in the conducted meter (by ratio), steadier first, one performance per piece, typical tempo within 40-200 BPM. On the 24 recordings (tracker's meter and BPM at the end of the take): the top pick has the true meter in 19/24, and in all 19 its tempo is within 10% of the true tempo; 3 takes report no meter, 2 a wrong one
- [x] `player.py`: beat-position MIDI through FluidSynth (2.6.1, FreePats Upright Piano KW, CC0); notes and pedal as beat positions from ASAP's beats (6/8 split in 3), notes of another piece in the same file left out. Audio is rendered in the sound card callback with each event at its own sample; the music follows the tracker's beat grid without going backward, closing gaps over one beat. WASAPI on Windows: 22 ms output latency (MME 107 ms). Audio time-stretch on hold
- [x] `evaluate.py --playback`: the app plays along with each recording offline (simulated 22 ms sound card) and reports the picked track and how the music's beats sit against the clicks
- [x] `app.py` states: Idle → Ready → Conducting → Playing ↔ Paused, with the start gesture (wrist above the shoulder, still for 0.5 s; `MotionFrame` gained `shoulder`); pause after 3 beat periods without a beat, Idle after 10 s paused; `--replay <take>` runs it on a recording. Run live by the team with the webcam: music plays after Enter (Nov 2)
- [x] Meter confirmation: the app shows the detected meter and tempo; Enter plays the detected meter, 2/3/4/6 plays 2/4, 3/4, 4/4 or 6/8. The music starts on the next downbeat at least a beat ahead
- [x] Open palm (team decision, Nov 10; `src/gestures.py`): either hand, four fingers straight and spread apart (index to little finger at least 24°, each neighbouring pair at least 5°, thumb at least 25° from the index (lowered from 30°, 6°, 30° after live testing), middle finger within 45° of straight up (added: a sideways volume hand with its fingers drifting apart paused the music)), raised (wrist at most 0.2 below the shoulder) and held still 0.4 s; one command per hold, 1 s cooldown. While conducting it locks in the meter and tempo (as Enter); while playing it pauses; while paused it carries on. The automatic pause after 3 quiet beats and the 10 s return to Idle are removed
  - Spread rule added after live testing (fingers side by side paused the music). On the 26 recordings, conducting hands pass the straight-fingers rule in 5,803 of 8,839 frames, and the full rule in 12
- [x] Tempo hold (team decision, Nov 10): the music keeps the last tempo when the beats stop. With the conducting wrist out of the image for 1 s the tempo is frozen and the tracker starts afresh; the music follows again only once the returning wrist has conducted a steady (locked) tempo. A new grid is joined by whole beats, so the music's beats land on the conductor's
- [x] Volume fader (team decision, Nov 10): the free hand flat (four fingers straight and side by side, pointing within 35° of horizontal) and still for 0.3 s grabs the volume; its height then sets it (a third of the image spans 0 to 100%, up to 150%), until the hand drops or changes shape for 0.25 s. The conducting hand cannot grab it unless the tempo is frozen, and the hand picker never makes the fader hand the conducting hand. A volume bar on screen glows while held. Changed the same day, after live testing: the hand's height no longer sets the volume. It works like a lever: moved up (or down) from where it grabbed and held still for 0.3 s, the volume keeps rising (or falling) at 40% per s, between 0 and 200%, until the hand leaves the frame; held still back near the start (within 0.05), it stops. The tempo is held while the volume is held, and from the moment the free hand shows the flat shape until 1 s after it lets go that hand cannot become the conducting hand and the tempo is held (found in simulation: with conducting stopped, the raised volume hand was taken for the conducting hand, and the dropping hand afterwards moved the tempo). On the 26 recordings: no grabs and no palm commands while conducting On the 26 recordings: 18 grabs while conducting when the conducting hand could grab (it is often flat and pauses at slow beats), 1 after excluding it (during a count-in)
- [x] Crossed forearms (team decision, Nov 10): both forearms pointing up and crossed in an X for 0.5 s go back to Idle, as Esc (kept). On the 26 recordings: 84 of 12,802 frames look crossed for a moment while conducting, never for 0.5 s (no false trigger)
- [ ] Gate: timing jitter ≤ 5 ms; picked track matches in ≥ 90% of takes ("matches" to agree: proposed as the true meter and a typical tempo within 10% of the true tempo)
  - Jitter: **met for note placement** (every event within 0.01 ms of its target on the audio clock; no underruns in silent live runs). The sound card's own timing reports scatter 1.3 ms (MME) to 6 ms (WASAPI), which the player averages out; true end-to-end timing is measured in Phase 5 with the slow-motion video
  - Picked track: **not met.** Picked when the app first shows a meter: 11/24. At the end of each 8-bar take: 19/24. The early meter is often wrong (3/4 shown as 2/4, 6/8 as 3/4 or 4/4); the confirmation step lets the user correct it

**Playing along with the recordings** (a simulated user confirms the true meter as soon as one is shown; music beats against the clicks shifted by each take's lag): the music starts a median 6.6 s after the first conducted beat; music beats are a median 59 ms from the click, 46% within 50 ms; downbeats land on true downbeats in 14 of 22 takes (the others start on a wrong beat of the bar and stay there: the downbeat estimate is weak when the meter is first shown); 2 takes are too short for any music. The 8-bar recordings are too short to test waiting longer before starting.

### Phase 5: Integration and evaluation (In progress)

- [x] Screen (`hud.py`, Arcade look in UI.md): wrist trail, beat flash, conducting pattern, live tempo graph, meter
  confidence and timing panels (Nov 26; checked on a synthetic session and 6 new tests, live camera check by the team
  pending)
- [x] Volume gesture changed to a fist slider (Ruby's decision, Nov 26): a fist of the free hand held still for 0.3 s
  grabs the volume; while closed, sliding it to the person's right makes it louder, to their left softer (0 to 200%
  over 0.8 of the image width); opened or out of the frame for 0.5 s, it lets go (0.4 and 0.25 s at first;
  changed after Ruby's first live session, see the Nov 26 agent log). Same rules as the lever for the
  conducting hand, the hand picker and the held tempo. Synthetic tests only so far
- [x] Screen round 3 (Ruby, Dec 3): patterns traced from `reference/conducting_patterns.png`, meter bars frozen
  while the music plays, new hint text (see UI.md)
- [x] Tempo change while playing (Ruby's design, Dec 3): the conducting hand raised above the head and held still
  for 0.5 s freezes the music's tempo and starts a fresh tempo tracker (no new meter). The music keeps playing and
  follows the new tempo once it is steady (locked). An open palm raised above the head counts as this gesture, not
  as pause. Synthetic tests only so far
- [x] Picking another piece while playing or paused (Ruby's design, Dec 3): V-sign swipes of the free hand step
  through the pieces in the same meter (closest to the tempo first). The current piece plays on, and volume and
  tempo are held. Holding the V still for 1 s plays the shown piece from a downbeat; an open palm keeps the current
  one. Pieces load in a separate process, started with the app, so the camera loop does not freeze. Synthetic tests
  only so far
- [x] Picker fix (Dec 8): replaying Ruby's three Nov 26 sessions showed the picker opening by itself 3 times (the
  conducting hand read as a V on single frames while the tempo was frozen) and staying open up to 103 s, holding the
  tempo. Now only the free hand swipes, the V must be seen on 3 frames, the tempo is held only while a V is up, and an
  unused picker closes after 20 s. The hand-above-head hold is 1 s (was 0.5 s: it fired 1-3 times per session by
  accident). Replayed: the picker never opens, and the tempo reaches the music as often as without the V code
- [ ] V swipes live: how often MediaPipe reads the V, whether a swipe is missed or counted twice, and whether a V
  held after a swipe plays a piece by accident
- [ ] Tempo change live: whether raising the hand above the head is ever triggered by conducting, and how long the
  new tempo takes to be followed
- [ ] Fist slider on the recordings and live: how often MediaPipe loses a closed hand, and whether the free hand ever
  makes a fist while conducting (the flat hand grabbed 1 time in 26 recordings once the conducting hand was excluded)
- [ ] Full benchmark on all recordings; end-to-end latency with a phone slow-motion video; demo set
- [ ] Gate: all metrics reported; demo runs 10 minutes without a restart

### Phase 6: Web version on GitHub Pages (In progress)

Decided Dec 17 (Ruby): GitHub Pages, everything in the visitor's browser, rather than Hugging Face Spaces with
tracking on a server (`HOSTING_PLAN.md`), so the network adds no delay to the beat. The desktop app stays as it is.

- [x] Seam: JavaScript tracks the webcam with MediaPipe's JavaScript Holistic Landmarker (same model file) and passes
  each frame's landmarks in the desktop's `landmarks_dict` form to the desktop Python code (Session, hand picker,
  HUD), run unchanged by Pyodide. Glue in `web/rv_web.py`; page in `web/index.html`, `web/main.js`, `web/style.css`
- [x] Music: `WebPlayer` reads the ConductorClock block by block like `player.Renderer` and hands each note to the
  browser with its time; JavaScript plays it on a sampled grand piano (smplr's Splendid Grand Piano, loaded from its
  site; the 55 MB SoundFont is too big for a page) with the sustain pedal. Test: the same events, in order, within one
  sample of the Renderer's, through a tempo change, a jump and a pause (`tests/test_web.py`)
- [x] Pieces: the 283 playable catalog pieces exported as scores (`web/export_scores.py`, 20 MB in `web/scores/`)
  with the catalog (`web/catalog.csv`)
- [x] Desktop unaffected: only imports moved (MediaPipe and OpenCV in `tracker.py`, httpx and huggingface_hub in
  `music_data.py`) so the browser does not need them. 158 tests pass; a replayed take prints the same output as before
- [x] Same behaviour: the 3 saved Nov 26 sessions replay identically in desktop Python and in Pyodide (states and
  times, and all 24,564 music events). Python costs about 3 ms per frame in the browser
- [x] Chrome with a recorded take as the camera (ruby-v2 6/8 at 120 BPM): meter 6/8 found, the music plays. Tracking
  35 ms per frame in headless Chrome (about 23 fps)
- [x] Deploy: `web/build.py` puts the site together in `_site/`; `.github/workflows/pages.yml` publishes it on every
  push to main
- [ ] First deploy: push, then Settings > Pages > Source: GitHub Actions
- [ ] Live check in Chrome on a laptop: frame rate, whether the music feels on the beat, the gestures
- [ ] Safari and Firefox
- [ ] Remove the temporary session recorder (S key in `web/main.js`, web version only) once the V-sign and
  music-stopping problems are found (Ruby, Dec 17)

### Phase 7: Genres, on the `extended-version` branch (In review)

Asked Dec 17 (Ruby): add Groove MIDI with a General MIDI SoundFont, and choose the genre with keys: c classical, p pop,
d drums. Desktop app only; the web version still has classical only (pressing p or d there says so).

- [x] Data (`music_data.py`): POP909 (MIT licence file, CC BY 4.0 in its README; pinned GitHub commit) and the Groove MIDI Dataset (MIDI only,
  CC BY 4.0) are downloaded into `data/music/pop909/` and `data/music/groove/`. POP909's meters come from its
  `index.xlsx`: duple songs as 4/4 and also 2/4, triple as 3/4, compound duple as 6/8 (2 beats per bar, as ASAP).
  Groove's beats are its click grid from 0 s at the listed tempo, which matched its notes on the 6/8 grooves
  (quarter note = listed BPM); its 4/4 grooves are also offered in 2/4 (Groove has no 2/4), fills and grooves under 4
  bars left out
- [x] SoundFont: GeneralUser GS v2.0.3 (31 MB, free to use; `data/soundfonts/`) plays pop and drums; classical keeps
  the upright piano. Each MIDI track gets its own channel and program, drums the drum channel (bank 128). Groove's
  Roland notes 22, 26 and 58 (not General MIDI drums) are mapped to the closed hi-hat, open hi-hat and floor tom
- [x] Catalogs: `catalog_pop.csv` (1,765 rows: 857 songs in 4/4 and in 2/4, 28 in 3/4, 23 in 6/8, 13 of them inside
  40-200 BPM) and `catalog_drums.csv` (834 rows: 412 grooves in 4/4 and in 2/4, 5 in 3/4, 5 in 6/8), joined with the
  classical one by `load_catalogs` with a `genre` column; `pick_tracks(..., genre=)` keeps to one genre
- [x] Drum grooves loop by whole bars until they last 5 minutes at their own tempo (many are 10-60 s)
- [x] App: c, p, d set the genre (kept after Esc); `--genre` sets the first one. While playing or paused the closest
  piece of the new genre in the same meter takes over from a downbeat, as a V-picked piece does. A genre with nothing
  in the meter keeps the music (or keeps conducting) and shows a notice for 3 s
- [x] Screen: the genre in the status line and on the now-playing strip, the keys named in full (`KEYS: C CLASSICAL  P POP  D DRUMS`) on a line under the status, in every state, and Chinese
  titles drawn with a system CJK font (Hiragino Sans GB or STHeiti on a Mac, Microsoft YaHei or SimHei on Windows)
- [x] Tests: 167 pass (9 new: genre keys before, during and after the music, channels and drum map, looping, genre picker, the 2/4 and 4/4 POP909 segment, the
  Groove grid, genre keys, a genre missing a meter, switching genre while playing). Every genre and meter rendered
  offline through FluidSynth (20 s each): every event within half a sample (0.01 ms) of its time, as classical; about
  the same loudness as classical. The app replayed
  Ruby's Nov 26 session headless in each genre: the same states at the same times, 3 pieces played in each
- [ ] Live: listen to pop and drums through speakers, and conduct a drum groove (does following a drummer feel right?)
- [ ] Gate: the team is happy with how pop and drums sound and follow; then decide whether to merge into main

### Phase 8: Find a piece, on the `extended-version-search` branch (In review)

Asked Dec 17 (Ruby): let people find the piece they want, as another option next to genres. Ruby chose searching the
catalog over searching the internet for MIDI files, approved mockups first, and asked for F as the key, the keys
line kept off the screen's right edge, and no " · " in any text.

- [x] `search.py`: one entry per piece (1,403 in all) with every meter it plays in and the steadiest performance of
  each; only rows the picker could return (meters we conduct, 40-200 BPM). Every typed word must match a word's start,
  part of a word, or a close spelling (difflib, 0.75); Chinese names also by pinyin (`pypinyin`), spaced or run
  together. 1-5 ms a keystroke on the full catalog; the index takes 0.14 s, built when the app starts
- [x] App: f opens the search over the camera image, the music playing on; every key goes to it while it is open
  (so q does not quit and c, p, d, digits are typed); up and down move (`cv2.waitKeyEx`, codes for macOS, Windows
  and Linux), Enter chooses, Esc closes. A piece chosen before the music is held (green CHOSEN strip, its meter's
  pattern on the card) and plays in its own meter when the conducting is confirmed; a meter key it lacks is refused
  with a notice; Esc clears it. While playing, pieces in the playing meter are listed first; one of them takes over
  from a downbeat, one in another meter stops the music and waits to be conducted. A genre key clears a chosen piece
- [x] Screen: keys line `C CLASSICAL  P POP  D DRUMS  F FIND` (ends inside the volume bar's edge), titles with
  spaces instead of MAESTRO's underscores everywhere
- [x] Tests: 176 pass (9 new: grouping, matching, pinyin, names; the box taking every key, a chosen piece in its own
  meter, Esc order, choosing while playing in the same and another meter, key codes). Screenshots of the built search
  from the real Session and catalog. Ruby's Nov 26 session replays with output identical to before
- [ ] Live: try it with the webcam (does typing while conducting work, are the arrow keys right on Ruby's Mac and on
  Windows)

## Testing

We test in four layers, cheapest first, so most bugs are caught before anyone records a session. No public conducting dataset with beat labels exists, so our own recordings are the benchmark.

**Test layers**

1. **Unit tests on synthetic data** (`tests/`, pytest). Generate wrist paths from the reference patterns at known BPM and meter, then add jitter, tempo ramps and sloppy strokes. Answers are exact, so these run on every change.
2. **Offline replay on recordings.** Feed saved landmarks through `rhythm.py` and `gestures.py` and score against click-track truth. Same input every run, so results are comparable across code versions.
3. **Live timing tests.** Measure each latency stage from logged timestamps. Check end to end once with a phone slow-motion video showing both the hand and a screen flash on each played beat.
4. **User sessions.** A few non-team players try the demo; note where they get stuck and how often commands misfire.

**Recording protocol** (stored in `data/gestures/`)

- Each person conducts along to a click track in 2/4, 3/4, 4/4 and 6/8, at 60, 90 and 120 BPM, for about 30 s each.
- Add one session with a tempo change mid-take.
- Include left-handed and right-handed takes, and different distances and lighting.
- Save video, landmarks and click times together. Start each take with a clap so the audio and video clocks can be aligned.
- Record about 20 s of each command gesture and 5 minutes of conducting with no commands, for false-trigger counts.

**Metrics and targets**

| Metric | How measured | Target |
| --- | --- | --- |
| Beat F-measure | `mir_eval.beat`, ±70 ms window, against click times | ≥ 0.8 |
| Tempo error | Median absolute BPM error once locked | ≤ 3% |
| Time-to-lock | Beats from first beat until locked | ≤ 4 beats |
| Meter accuracy | Per take, with a confusion table | ≥ 90% |
| Prediction error | Predicted minus actual beat time | ≤ 40 ms median |
| Command recognition | Correct commands / commands shown | ≥ 90% |
| False commands | Per minute of conducting with no commands | ≤ 0.2 |
| End-to-end latency | Hand at beat to sound out, after prediction | Report; aim for under 50 ms perceived |
| Player timing | Jitter of scheduled notes against their target times | ≤ 5 ms |

These targets are agreed as final. They stay fixed from phase 2 on, so results cannot be tuned to fit.

## Risks and fallbacks

| Risk | Fallback |
| --- | --- |
| Rule-based beat detection misses beats from beginners or children | Train the small 1D CNN or GRU from the proposal on our recordings |
| Meter templates confuse meters for sloppy patterns (seen on recordings: 4/4 vs 2/4, 3/4 vs 6/8) | The user confirms or changes the detected meter in the app before the track starts (the finger-count sign was dropped, Nov 2) |
| Holistic plus a gesture model is too slow on a laptop | Use our own landmark geometry for commands instead of a second model |
| Audio time-stretch sounds bad at large tempo changes | Limit audio mode to about ±15%; use MIDI beyond that |
| Python scheduling jitter or synth latency is too high | Schedule notes ahead from the predicted beat; measure and offset the synth delay |
| Too few recordings for a meaningful benchmark | Weight synthetic tests more; report recording results with their sample size |

## Open decisions

- [ ] Phase 7 (genres): pop on the GM SoundFont's piano or the upright piano; whether the web version gets pop and
  drums too (smplr has drum machines, but scores would need exporting per genre); whether 4/4 music should be offered
  in 2/4 (done now for pop and drums, since neither dataset has 2/4)

- [ ] Time-stretch library for audio mode: on hold
- [x] SoundFont for FluidSynth: a piano-only SoundFont (Groove MIDI drums would need a second, drum SoundFont). Chosen Nov 2: FreePats "Upright Piano KW" (CC0, 54 MiB SF2), with FluidSynth 2.6.1; both fetched by `download_fluidsynth()` and `download_soundfont()` in `src/music_data.py` into `data/` (not in git)
- [x] Final metric targets, agreed before phase 2
- [x] Owners for each phase
