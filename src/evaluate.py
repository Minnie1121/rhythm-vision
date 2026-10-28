"""Score beat detection against known beats: F-measure (mir_eval, +-70 ms) and tempo error.

Examples:
    python src/evaluate.py                          # synthetic takes
    python src/evaluate.py data/gestures/<take>     # recorded sessions (click times as truth)
    python src/evaluate.py --trim-count-in data/gestures/*/   # drop the count-in frames before detecting
    python src/evaluate.py --middle-bars data/gestures/*/     # score bars 2 to second-to-last only
    python src/evaluate.py --middle-bars --lag-correct data/gestures/*/   # also remove each take's own lag
"""

import sys
from dataclasses import replace

import mir_eval
import numpy as np

from config import BEATS_PER_BAR, METERS, TEMPO_BEATS
from replay import load_session, motion_frames
from rhythm import detect_beats, tempo_bpm
from synthetic import generate

WINDOW = 0.07  # seconds


def f_measure(truth, found):
    """Beat F-measure over the whole take (mir_eval's default 5 s trim would drop most of a short take)."""
    return mir_eval.beat.f_measure(np.asarray(truth), np.asarray(found), f_measure_threshold=WINDOW)


def tempo_error(truth, found):
    """Median relative tempo error: after each found beat, the estimate against the true tempo at the nearest true beat."""
    truth, found = np.asarray(truth), np.asarray(found)
    errors = []
    for i in range(TEMPO_BEATS, len(found)):
        j = int(np.argmin(np.abs(truth - found[i])))
        true, estimate = tempo_bpm(list(truth[:j + 1])), tempo_bpm(list(found[:i + 1]))
        if true is not None and estimate is not None:
            errors.append(abs(estimate - true) / true)
    return float(np.median(errors)) if errors else None


def score(truth, frames):
    found = [event.t for event in detect_beats(frames)]
    return f_measure(truth, found), tempo_error(truth, found), len(found)


# Conditions for the synthetic benchmark: name -> generate() keywords
CONDITIONS = {
    'clean': {},
    'camera at 20 fps': {'fps': 20.0},
    'tracking noise': {'jitter': 0.003},
    'sloppy strokes': {'sloppiness': 0.1},
    'late and early beats': {'timing_jitter': 0.02},
    'lost wrist (5%)': {'dropout': 0.05},
}


def synthetic_benchmark(bpms=(60, 90, 120), bars=8):
    print(f'{"condition":<22}{"F-measure":>10}{"tempo err":>11}{"worst F":>9}')
    overall = {}
    for name, options in CONDITIONS.items():
        scores = []
        for meter in METERS:
            for bpm in bpms:
                take = generate(meter, bpm, bars=bars, **options)
                f, err, _ = score(take.beats, take.frames)
                scores.append((f, err, meter, bpm))
        fs = [s[0] for s in scores]
        errs = [s[1] for s in scores if s[1] is not None]
        worst = min(scores)
        overall[name] = (np.mean(fs), np.mean(errs))
        print(f'{name:<22}{np.mean(fs):>10.3f}{100 * np.mean(errs):>10.1f}%{worst[0]:>9.3f}  ({worst[2]} @ {worst[3]})')
    return overall


def take_lag(truth, found):
    """Median time from each click to the nearest found beat, counting only beats within half a beat of a click."""
    if len(found) == 0:
        return 0.0
    half_beat = np.median(np.diff(truth)) / 2
    offsets = [found[np.argmin(np.abs(found - t))] - t for t in truth]
    offsets = [o for o in offsets if abs(o) < half_beat]
    return float(np.median(offsets)) if offsets else 0.0


def evaluate_session(folder, mode='all', lag_correct=False):
    """Score one recording. mode: 'all' (whole take), 'trim' (drop the frames before conducting starts, as if the
    count-in were cut from the video), or 'middle' (score only bars 2 to second-to-last, beats outside them ignored).

    lag_correct: shift the found beats by the take's own median lag before scoring. The lag is camera delay plus the
    person landing after the click; in the app there is no click and prediction hides the camera delay, so this score
    shows the detector's errors without them. Always report it next to the uncorrected score.
    """
    meta, samples = load_session(folder)
    start = samples[0][0]  # recordings use the monotonic clock; mir_eval wants small times
    truth = np.array(meta['beats']) - start
    frames = [replace(frame, t=frame.t - start) for frame in motion_frames(samples)]
    half_beat = (truth[1] - truth[0]) / 2
    if mode == 'trim':
        frames = [frame for frame in frames if frame.t >= truth[0] - half_beat]
    found = np.array([event.t for event in detect_beats(frames)])
    if mode == 'middle':
        per_bar = BEATS_PER_BAR[meta['meter']]
        truth = truth[per_bar:-per_bar]
        found = found[(found >= truth[0] - half_beat) & (found <= truth[-1] + half_beat)]
    lag = take_lag(truth, found)
    if lag_correct:
        found = found - lag
    return {'take': folder.name, 'f': f_measure(truth, found), 'tempo_error': tempo_error(truth, found),
            'found': len(found), 'clicks': len(truth), 'lag': lag}


def main():
    args = sys.argv[1:]
    mode, lag_correct = 'all', '--lag-correct' in args
    if lag_correct:
        args.remove('--lag-correct')
    for flag, name in (('--trim-count-in', 'trim'), ('--middle-bars', 'middle')):
        if flag in args:
            args.remove(flag)
            mode = name
    if not args:
        synthetic_benchmark()
        return
    from pathlib import Path
    for folder in args:
        r = evaluate_session(Path(folder), mode, lag_correct)
        err = 'n/a' if r['tempo_error'] is None else f"{100 * r['tempo_error']:.1f}%"
        print(f"{r['take']}: F {r['f']:.3f}, tempo error {err}, {r['found']} beats found vs {r['clicks']} clicks, "
              f"lag {1000 * r['lag']:+.0f} ms{' (corrected)' if lag_correct else ''}")


if __name__ == '__main__':
    main()
