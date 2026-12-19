// Rhythm Vision in the browser. JavaScript does what the desktop app's camera, tracker and sound card did: the
// webcam, MediaPipe's Holistic Landmarker, drawing the screen and playing the piano. Everything else (the app's
// states, beat tracking, gestures, the conductor's clock and the HUD) is the desktop Python code, run by Pyodide;
// see rv_web.py for the seam between the two.

import { loadPyodide } from 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs';
import { FilesetResolver, HolisticLandmarker } from 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/vision_bundle.mjs';
import { SplendidGrandPiano } from 'https://cdn.jsdelivr.net/npm/smplr@1.3.0/+esm';

const MEDIAPIPE_WASM = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm';
const PACKAGES = ['numpy', 'pandas', 'opencv-python', 'pillow'];
const AUDIO_TICK = 20;          // ms between hand-overs of the music to the piano (rv_web.LOOKAHEAD covers a late one)
const GAIN = 0.8;               // piano level at volume 1 (the fist fader goes above 1)
const SCANLINE = 0.82;          // as hud.SCANLINE: every third row of the camera image darkened
const CAMERA_TINT = 'rgba(27, 20, 66, 0.18)';   // hud.CAMERA_AREA blended in at 18%, as on the desktop
const [NOTE_OFF, CONTROL, NOTE_ON, SILENCE, STOP, DRUM] = [0, 1, 2, 3, 4, 5];   // as player.py and rv_web.py
const DRUM_GAIN = 0.6;          // drum hit level at full velocity (the files peak at 0.9; web/export_drums.py)
const DRUM_FADE = 0.03;         // s: a drum sound cut short (pause, stop, an open hi-hat closed) fades this fast
const HI_HATS = new Set([42, 44, 46]);   // General MIDI's hi-hat: closing it (42, 44) cuts the open one (46)
const SUSTAIN = 64;

const $ = (id) => document.getElementById(id);
const screen = $('screen'), ctx = screen.getContext('2d');
const video = $('camera');
const hud = new OffscreenCanvas(1280, 720), hudCtx = hud.getContext('2d');
const now = () => performance.now() / 1000;

// fetch, with the file's name in the error (the browser's own message, "Failed to fetch", does not say which)
async function get(url) {
  let response;
  try {
    response = await fetch(url);
  } catch (error) {
    throw new Error(`${url}: ${error.message}`);
  }
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response;
}

// Each loading step names itself in the error, so a failure says what was being loaded
async function step(name, work) {
  try {
    return await work();
  } catch (error) {
    throw new Error(`${name} (${error.message})`);
  }
}

function status(text, share) {
  $('status').textContent = text;
  if (share !== undefined) $('fill').style.width = `${Math.round(100 * share)}%`;
}

// ---- loading: Python and the app's code, the tracker, the piano ----

async function loadPython() {
  status('LOADING PYTHON...', 0.05);
  const pyodide = await step('Python', () => loadPyodide());
  status('LOADING NUMPY, PANDAS, OPENCV...', 0.15);
  const problems = [];
  await step('Python packages', () => pyodide.loadPackage(PACKAGES, { errorCallback: (m) => problems.push(m) }));
  if (problems.length) throw new Error(`Python packages (${problems.join('; ')})`);
  status('LOADING THE APP...', 0.6);
  const files = await (await get('py/files.json')).json();
  await Promise.all(files.map(async (path) => {
    const data = new Uint8Array(await (await get(`py/${path}`)).arrayBuffer());
    pyodide.FS.mkdirTree(`/rv/${path.split('/').slice(0, -1).join('/')}`);
    pyodide.FS.writeFile(`/rv/${path}`, data);
  }));
  pyodide.FS.mkdirTree('/rv/web/scores');
  pyodide.runPython("import sys; sys.path[:0] = ['/rv/src', '/rv/web']");
  return pyodide;
}

async function loadTracker() {
  const vision = await step('the tracker', () => FilesetResolver.forVisionTasks(MEDIAPIPE_WASM));
  const options = (delegate) => ({
    baseOptions: { modelAssetPath: 'model/holistic_landmarker.task', delegate },
    runningMode: 'VIDEO',
  });
  try {
    return await HolisticLandmarker.createFromOptions(vision, options('GPU'));
  } catch (error) {
    console.warn('GPU tracking unavailable, using the CPU', error);
    return await step('the tracker model', () => HolisticLandmarker.createFromOptions(vision, options('CPU')));
  }
}

// Scores (web/export_scores.py) go into Python's file system, where rv_web.WebLoader looks for them
function scoreFetcher(pyodide) {
  const write = (index, bytes) => {
    const path = `/rv/web/scores/${index}.npz`;
    pyodide.FS.writeFile(`${path}.part`, bytes);
    pyodide.FS.rename(`${path}.part`, path);       // appears whole, so a half-written file is never read
  };
  const pending = new Set();
  const fetchScore = (index) => {                  // in the background, while the conductor decides
    if (pending.has(index)) return;
    pending.add(index);
    fetch(`scores/${index}.npz`).then((r) => r.arrayBuffer()).then((b) => write(index, new Uint8Array(b)))
      .catch((error) => console.error('Could not fetch score', index, error))
      .finally(() => pending.delete(index));
  };
  const fetchScoreNow = (index) => {               // the first piece: now (about 30 KB from the same site)
    const request = new XMLHttpRequest();
    request.open('GET', `scores/${index}.npz`, false);
    request.overrideMimeType('text/plain; charset=x-user-defined');
    request.send();
    if (request.status !== 200) throw new Error(`score ${index}: HTTP ${request.status}`);
    const text = request.responseText, bytes = new Uint8Array(text.length);
    for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i) & 0xff;
    write(index, bytes);
  };
  return [fetchScore, fetchScoreNow];
}

// ---- the drum kit: sounds rendered from the desktop's General MIDI kit, one file per drum note ----

class DrumKit {
  constructor(context, destination) {
    this.context = context;
    this.destination = destination;
    this.buffers = new Map();
    // Each sound is tried 3 times; one that still fails is left out with a warning (that drum is then silent),
    // so a lost download never stops the page from starting
    const sound = async (note) => {
      for (let attempt = 1; ; attempt++) {
        try {
          const data = await (await get(`drums/${note}.mp3`)).arrayBuffer();
          this.buffers.set(note, await context.decodeAudioData(data));
          return;
        } catch (error) {
          if (attempt === 3) { console.warn('Drum sound left out:', error.message); return; }
        }
      }
    };
    this.load = (async () => {
      const notes = await (await get('drums/notes.json')).json();
      await Promise.all(notes.map(sound));
    })();
  }

  // A hit of `note` at `velocity` at audio time `at`; returns what stop() needs, or null for a drum we have no sound of
  hit(note, velocity, at) {
    const buffer = this.buffers.get(note);
    if (!buffer) return null;
    const source = this.context.createBufferSource(), gain = this.context.createGain();
    source.buffer = buffer;
    gain.gain.value = DRUM_GAIN * (velocity / 127) ** 2;
    source.connect(gain).connect(this.destination);
    source.start(at);
    return { note, source, gain, end: at + buffer.duration };
  }

  stop(sound, at) {
    sound.gain.gain.setTargetAtTime(0, Math.max(at, this.context.currentTime), DRUM_FADE / 3);
    sound.source.stop(Math.max(at, this.context.currentTime) + DRUM_FADE);
  }
}

// ---- the piano: each Python WebPlayer is a voice; notes sound at the times Python gives ----

class Piano {
  constructor(context) {
    this.context = context;
    this.master = context.createGain();
    this.master.gain.value = GAIN;
    this.master.connect(context.destination);
    this.piano = SplendidGrandPiano(context, { destination: this.master });
    this.drums = new DrumKit(context, this.master);
    this.voices = new Map();
    this.ids = 0;
  }

  get load() { return Promise.all([this.piano.load, this.drums.load]); }

  // A time on the page's clock (s) -> the audio clock, so the note reaches the speakers then
  audioTime(t) {
    const stamp = this.context.getOutputTimestamp();
    const at = stamp.contextTime + (1000 * t - stamp.performanceTime) / 1000;
    return Math.max(at, this.context.currentTime);
  }

  voice(id) {
    if (!this.voices.has(id)) this.voices.set(id, { notes: new Map(), sustain: false, held: [], drums: [] });
    return this.voices.get(id);
  }

  release(voice, at) {
    for (const handles of voice.notes.values()) handles.forEach((h) => h.stop(at));
    voice.held.forEach((h) => h.stop(at));
    voice.drums.forEach((d) => this.drums.stop(d, at));
    voice.notes.clear();
    voice.held = [];
    voice.drums = [];
    voice.sustain = false;
  }

  drum(voice, note, velocity, at) {
    voice.drums = voice.drums.filter((d) => d.end > this.context.currentTime);
    if (HI_HATS.has(note) && note !== 46) {
      voice.drums.filter((d) => d.note === 46 && d.end > at).forEach((d) => this.drums.stop(d, at));
    }
    const sound = this.drums.hit(note, velocity, at);
    if (sound) voice.drums.push(sound);
  }

  play(events, volume) {
    this.master.gain.setTargetAtTime(GAIN * volume, this.context.currentTime, 0.02);
    for (let i = 0; i < events.length; i += 5) {
      const [id, t, kind, a, b] = events.slice(i, i + 5);
      const voice = this.voice(id), at = this.audioTime(t);
      if (kind === NOTE_ON) {
        const handle = this.piano.start({ note: a, velocity: b, time: at, stopId: `n${++this.ids}` });
        if (!voice.notes.has(a)) voice.notes.set(a, []);
        voice.notes.get(a).push(handle);
      } else if (kind === NOTE_OFF) {
        const handle = voice.notes.get(a)?.shift();
        if (handle) voice.sustain ? voice.held.push(handle) : handle.stop(at);
      } else if (kind === CONTROL && a === SUSTAIN) {
        voice.sustain = b >= 64;
        if (!voice.sustain) { voice.held.forEach((h) => h.stop(at)); voice.held = []; }
      } else if (kind === DRUM) {
        this.drum(voice, a, b, at);
      } else if (kind === SILENCE) {
        this.release(voice, at);
      } else if (kind === STOP) {
        this.release(voice, at);
        this.voices.delete(id);
      }
    }
  }
}

// ---- tracking: MediaPipe's result in the form of the desktop's tracker.landmarks_dict ----

function landmarksDict(result) {
  const points = (sets, withVisibility) => {
    const set = sets && sets[0];
    if (!set || !set.length) return null;
    return set.map((p) => withVisibility ? [p.x, p.y, p.z, p.visibility ?? 1] : [p.x, p.y, p.z]);
  };
  return {
    pose: points(result.poseLandmarks, true),
    left_hand: points(result.leftHandLandmarks, false),
    right_hand: points(result.rightHandLandmarks, false),
  };
}

// ---- the screen: the camera image under the HUD Python draws ----

let videoRect = [16, 16, 904, 484];
let scanlines = null;

function makeScanlines(width, height) {
  const canvas = new OffscreenCanvas(width, height), c = canvas.getContext('2d');
  c.fillStyle = `rgba(0, 0, 0, ${1 - SCANLINE})`;
  for (let y = 0; y < height; y += 3) c.fillRect(0, y, width, 1);
  return canvas;
}

function drawScreen(rgba) {
  const [x0, y0, x1, y1] = videoRect, w = x1 - x0, h = y1 - y0;
  ctx.save();
  ctx.translate(x1, y0);
  ctx.scale(-1, 1);                    // mirrored, as the desktop shows it
  ctx.drawImage(video, 0, 0, w, h);
  ctx.restore();
  ctx.fillStyle = CAMERA_TINT;
  ctx.fillRect(x0, y0, w, h);
  ctx.drawImage(scanlines, x0, y0);
  hudCtx.putImageData(new ImageData(rgba, 1280, 720), 0, 0);
  ctx.drawImage(hud, 0, 0);
}

// ---- start ----

async function main() {
  const loading = [loadPython(), loadTracker()];
  const [pyodide, landmarker] = await Promise.all(loading).catch((error) => {
    status('COULD NOT LOAD ' + error.message, 0);
    const retry = $('start');
    retry.textContent = 'TRY AGAIN';
    retry.disabled = false;
    retry.addEventListener('click', () => location.reload(), { once: true });
    throw error;
  });
  status('READY', 1);
  const start = $('start');
  start.disabled = false;
  start.focus();
  await new Promise((resolve) => start.addEventListener('click', resolve, { once: true }));
  start.disabled = true;

  const context = new AudioContext({ latencyHint: 'interactive' });
  const piano = new Piano(context);
  status('LOADING THE INSTRUMENTS + ASKING FOR THE CAMERA...', 0.5);
  let stream;
  try {
    [stream] = await Promise.all([
      navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } }, audio: false }),
      piano.load,
    ]);
  } catch (error) {
    status(error.name === 'NotAllowedError' ? 'CAMERA BLOCKED: ALLOW IT IN THE ADDRESS BAR, THEN RELOAD' :
      'COULD NOT START: ' + error.message, 0);
    start.disabled = false;
    throw error;
  }
  video.srcObject = stream;
  await video.play();

  const rv = pyodide.pyimport('rv_web');
  const [fetchScore, fetchScoreNow] = scoreFetcher(pyodide);
  const app = rv.WebApp(fetchScore, fetchScoreNow, now);
  videoRect = app.set_camera(video.videoWidth, video.videoHeight).toJs();
  scanlines = makeScanlines(videoRect[2] - videoRect[0], videoRect[3] - videoRect[1]);
  $('intro').remove();

  // The desktop's keys: Enter, Esc, a meter (2 3 4 6), a genre (c p d) and F to find a piece. While the search box is
  // open, every typed character, Backspace and the arrows go to it
  const KEYS = { Enter: 'enter', Escape: 'esc', ArrowUp: 'up', ArrowDown: 'down', Backspace: 'backspace' };
  document.addEventListener('keydown', (event) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const searching = app.searching;
    let name = KEYS[event.key] ?? null;
    if (!name && event.key.length === 1) {
      if (searching) name = event.key;
      else if ('2346cpdf'.includes(event.key.toLowerCase())) name = event.key.toLowerCase();
    }
    if (name) {
      event.preventDefault();
      app.key(name, now());
    }
  });

  // The music: handed to the piano on its own timer, so it keeps going between camera frames
  const lookahead = rv.LOOKAHEAD;
  setInterval(() => {
    const result = app.audio(now() + lookahead);
    const [events, volume] = result.toJs();
    result.destroy();
    if (events.length || piano.voices.size) piano.play(events, volume);
  }, AUDIO_TICK);

  // For checking it in the browser's console: rv.stats has the time each step of the latest frames took (ms)
  const stats = { frames: 0, track: [], python: [], draw: [] };
  window.rv = { pyodide, app, piano, context, stats };
  const keep = (list, value) => { list.push(value); if (list.length > 300) list.shift(); };

  let lastMs = -1;
  const onFrame = (_, metadata) => {
    try {
      const t = metadata.captureTime && Math.abs(metadata.captureTime - performance.now()) < 1000 ?
        metadata.captureTime / 1000 : now();
      lastMs = Math.max(Math.round(1000 * t), lastMs + 1);
      const a = performance.now();
      const result = landmarker.detectForVideo(video, lastMs);
      const b = performance.now();
      const landmarks = JSON.stringify(landmarksDict(result));
      const screenProxy = app.frame(t, landmarks);
      const c = performance.now();
      const buffer = screenProxy.getBuffer('u8clamped');
      try {
        drawScreen(buffer.data);
      } finally {
        buffer.release();
        screenProxy.destroy();
      }
      stats.frames++;
      keep(stats.track, b - a); keep(stats.python, c - b); keep(stats.draw, performance.now() - c);
    } catch (error) {
      console.error(error);
    }
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
}

main();
