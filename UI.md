# UI polish plan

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
