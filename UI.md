# UI

## Chosen look: Arcade (Nov 26, built)

![The app screen while playing](ui/arcade.png)

Ruby picked the "Arcade" concept (retro pixel look) from three mockups, with these changes: the camera image keeps its
own shape in a box at the top instead of filling the window; the BPM number moves into the tempo panel so nothing sits
on the video; no combo counter; no row of meter chips under the pattern. Built in `src/hud.py`; the app's states,
gestures and timing are unchanged.

| Part | What it shows | Where the data comes from |
| --- | --- | --- |
| Camera box (top left) | Mirrored camera, wrist trail as pixel squares, yellow square on the wrist, pink ring flashing on each beat (bigger on the downbeat) | `visuals.WristTrail`; flash from the tempo grid's phase, so it is on the beat, not ~0.2 s late like the detected beat |
| Right column | Title, status line, conducting pattern of the meter in use with a dot where the hand should be now, volume capsule, gesture hints for the current state | Pattern: the music's position while playing, else the tracker's beat grid and downbeat |
| Tempo panel | Big BPM and the last 15 s as a stepped line, a square on every beat (mint = downbeat); STEADY when locked | The music's tempo while playing, else the tracker's |
| Meter panel | Ten blocks per meter, lit by its share of the meter confidence; LOCKED / PLAYING / LISTENING | `MeterEstimator.scores()` (same scores `estimate()` picks from) |
| Timing panel | The last 20 beats against the beat grid: above the line early, below late; mint within 40 ms; mean error | `BeatEvent.error` (the phase-locked loop's error for that beat) |

Fonts: Press Start 2P and VT323 in `assets/fonts/` (SIL Open Font License, licences beside them). Drawing takes
about 8 ms per frame at 1280 x 720 (median on Ruby's Mac, synthetic session; p95 14 ms).

Second round of changes (Ruby, Nov 26): the track playing is shown along the bottom of the camera box, where a long
title fits; the BPM number sits further left; the volume bar is drawn exactly as in the mockup (white capsule, ball,
speaker icon, 0-100 below it), its outline turning pink while the fist holds it. Volume is now a fist slid sideways
(see PLAN.md, Phase 5).

Third round (Ruby, Dec 3):
- While picking a track, the "HEARD x/x" line is gone (the meter panel and pattern card already show it), and the
  first hint reads "OPEN PALM/ENTER KEY = PLAY" (it read "LEFT OPEN PALM" until Dec 17, when Ruby dropped
  "LEFT": either hand's palm works).
- The meter bars freeze once the music starts, at the tracker's scores at that moment. They stay frozen while the
  conductor changes tempo, since the meter is not asked again.
- While playing, a fourth hint, "HAND ABOVE HEAD = NEW TEMPO", and the status "CONDUCT THE NEW TEMPO" until the
  new tempo is steady. The pattern card is shorter so four hint chips fit below it, and the volume capsule matches
  the card's height.
- The pattern card draws the patterns traced from `reference/conducting_patterns.png` (2/4, 3/4, 4/4 and the slower
  6/8) instead of the hand-made bouncing shapes. Beat dots and numbers are placed as in the reference, and the
  butter square glides along the traced path from beat to beat.

Picking another piece (Ruby, Dec 3):
- The now-playing strip says "FREE HAND ✌ = CHANGE PIECE" on its right (Dec 17, Ruby: the conducting hand's V is
  ignored, so the hint names the other hand; ✌ is Noto Emoji's image in colour, the fonts have no emoji).
- While picking, the strip turns pink and shows "PICK n/N", the shown piece with "(PLAYING)" if it is the current
  one, and arrows that dim at either end of the line. A mint bar fills along the strip's bottom while the V is held
  still.
- The hint chips switch to "FREE ✌ SWIPE = NEXT/BACK" (the chip has no room for "HAND" next to the volume bar), "HOLD V STILL = PLAY IT", "OPEN PALM = KEEP CURRENT" and
  "CROSS ARMS = STOP". The status line reads "PICK A PIECE: SWIPE V", then "LOADING YOUR PIECE..." until the new
  piece starts.

## Earlier plan (Nov 23, superseded by the Arcade look above)

Make the launched app (`src/app.py` window) look like a modern product. **Visuals only — session logic, states, gestures and timing stay exactly as they are.**

## What we have now

A single OpenCV window: the mirrored camera feed with raw `cv2.putText` text (yellow Hershey font, top-left), a grey volume bar, and the wrist trail. It works, but reads like a debug overlay.

## What makes it look dated

- **Hershey font** — blocky, no anti-aliasing, one weight. This is 80% of the "cheap" feel.
- Text floats directly on busy video, so it's hard to read and has no hierarchy.
- No consistent color system; no motion; hard window edges.

## The plan

**1. Real typography (biggest win).** Render text with Pillow + a bundled TTF (e.g. Inter) instead of `putText`. Pillow is already installed. Anti-aliased, multiple weights/sizes. Add a small `src/hud.py` that draws onto the existing BGR frame — one `text()` helper the draw loop calls.

**2. Glass panels.** Put each text block on a translucent dark rounded-rect card (blur-free alpha blend) with generous padding. Instantly separates UI from video and lets us set hierarchy.

**3. Layout & hierarchy.** Three zones:
- Top-left: small status pill ("Conducting", "Playing").
- Center/lower hero card: large BPM + meter readout; track title secondary.
- Bottom strip: dim, small gesture hints (what's currently in `message()`).

**4. One color system.** Define a palette in `config.py`: dark neutral panels, white/grey text, one accent that shifts per state (idle grey → ready blue → conducting amber → playing green). Replace the per-element ad-hoc colors.

**5. Subtle motion.** Add a tiny easing helper (value → eased value per frame):
- Panels fade/slide in on state change instead of snapping.
- Volume fill and color animate smoothly (restyle `draw_volume`).
- Beat pulse: a soft accent ring that pulses on each detected beat / brighter on downbeats, reusing the wrist dot in `visuals.WristTrail`.
- Light vignette/dim over the raw feed so the UI always reads.

**6. Window polish.** Sensible default window size and centered title; keep `WINDOW_NORMAL` resizing.

## On-screen gesture guide

Right now commands are plain text lines. Replace them with small **icon chips** — a simple white line-glyph + short label on a translucent pill — shown only when relevant to the current state. Each chip gently animates to teach the motion.

| State | Command | Icon chip | Micro-animation |
|---|---|---|---|
| Idle | Raise your conducting hand to begin | ✋ hand rising above a shoulder line | hand drifts up and holds |
| Idle / any | Cross your forearms to reset | ⤬ two crossed arms | brief X flash |
| Ready | Start conducting | 🪄 baton with motion arc | arc sweeps once |
| Conducting | Open palm (or Enter) to play | 🖐 open palm | palm fades in, soft pulse |
| Conducting | Press 2 / 3 / 4 / 6 for a meter | time-signature tiles (²₄ ³₄ ⁴₄ ⁶₈) | the detected meter tile glows |
| Playing | Open palm to pause | ⏸ palm → pause bars | crossfade palm↔pause |
| Playing | Flat hand, move up/down for volume | ✋ sideways + up/down arrows | arrows breathe |
| Paused | Open palm to resume | ▶ palm → play triangle | crossfade |

A first-run **"how to conduct"** overlay (a 3-step card with these icons) can show on idle and fade out once the first beat is detected.

## Music theme & flourishes

Lean into a concert/podium identity so the features feel sophisticated:

- **Brand:** a treble-clef mark + "RHYTHM VISION" wordmark, brass-gold accent (`#F5A524`) like polished brass.
- **Tempo readout:** show it the musician's way — `♩ = 120` — alongside the big BPM number.
- **Meter as a time signature** stacked on a short staff fragment, not just "4/4" text.
- **Beat pulse:** the accent ring on the wrist dot pulses on every beat and flashes brighter + larger on the **downbeat** — a visible conductor's ictus.
- **Baton trail:** recolor the wrist trail as a glowing golden baton streak (warm → bright toward "now").
- **Now playing:** track title styled like a concert-program line — *Composer — Title* with a small spinning record / waveform ribbon.
- **Ambient staff:** very faint, slowly drifting staff lines + note glyphs (♪ ♫) behind the video edges for atmosphere (kept subtle so it never fights the camera feed).
- **State labels themed** (visual only, instructions unchanged): Idle → "Take the podium", Ready → "Raise your baton", Conducting → "Finding the pulse…", Playing → "Live".
- **Downbeat flash + volume glow** warm from blue→amber, matching the brass palette.

## Scope & sequencing

All changes live in a new `src/hud.py` plus restyled drawing in `app.py` / `visuals.py` and a palette block in `config.py`. No change to `Session`, trackers, gestures, player, or tests of behavior.

Suggested order (each shippable on its own):
1. Typography + palette — the dramatic jump.
2. Panels + layout.
3. Motion + beat pulse.

One new asset: a bundled `.ttf` font (~few hundred KB) under `src/` or `assets/`.

A mockup of the target look is in [`ui/mockup.png`](ui/mockup.png).
