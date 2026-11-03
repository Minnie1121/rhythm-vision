"""Score beat detection against known beats: F-measure (mir_eval, +-70 ms) and tempo error.

Examples:
    python src/evaluate.py                          # synthetic takes
    python src/evaluate.py data/gestures/<take>     # recorded sessions (click times as truth)
    python src/evaluate.py --trim-count-in data/gestures/*/   # drop the count-in frames before detecting
    python src/evaluate.py --middle-bars data/gestures/*/     # score bars 2 to second-to-last only
    python src/evaluate.py --middle-bars --lag-correct data/gestures/*/   # also remove each take's own lag
    python src/evaluate.py --tracking                          # Phase 3 on synthetic takes: meter, lock, prediction
    python src/evaluate.py --tracking data/gestures/*/         # Phase 3 on recordings
    python src/evaluate.py --include-all data/gestures/*/      # also score takes with the hand out of frame

Recordings missing the wrist (lost, or outside the camera image) in more than MAX_WRIST_MISSING of their conducting
frames are skipped unless --include-all is given; report both when quoting results.
"""

import sys
from dataclasses import replace

import mir_eval
import numpy as np

from config import BEATS_PER_BAR, MAX_WRIST_MISSING, METERS, TEMPO_BEATS
from replay import load_session, motion_frames, wrist_missing_share
from rhythm import RhythmTracker, detect_beats, tempo_bpm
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


def track_take(truth, downbeats, frames):
    """Phase 3 scores for one take: final meter, downbeat accuracy, time-to-lock and next-beat prediction error.

    truth and downbeats are the true beat times (for recordings, the clicks shifted by the take's lag). After every
    accepted beat the tracker's next grid beat is compared with the true beat that follows the matched true beat.
    """
    truth, downbeats = np.asarray(truth), np.asarray(downbeats)
    tracker = RhythmTracker()
    state, lock_beats, errors, late, reported = None, None, [], 0, []
    for frame in frames:
        events, state = tracker.update(frame)
        for event in events:
            j = int(np.argmin(np.abs(truth - event.t)))
            if lock_beats is None and tracker.lock.locked:  # in true beats, from the first detected beat
                lock_beats = j - int(np.argmin(np.abs(truth - tracker.first_beat)))
            if event.is_downbeat:
                reported.append(event.t)
            if tracker.lock.locked and j + 1 < len(truth):
                predicted = tracker.pll.grid_t + tracker.pll.period
                errors.append(predicted - truth[j + 1])
                late += frame.t > truth[j + 1]
    half = np.median(np.diff(truth)) / 2
    on_downbeat = [np.min(np.abs(downbeats - t)) < half for t in reported]
    return {'meter': state.meter if state else None,
            'downbeat_accuracy': float(np.mean(on_downbeat)) if on_downbeat else None,
            'time_to_lock': lock_beats,
            'prediction_error': float(np.median(np.abs(errors))) if errors else None,
            'late_predictions': late, 'predictions': len(errors)}


def synthetic_tracking(bpms=(60, 90, 120), bars=8):
    print(f'{"condition":<22}{"meter ok":>9}{"downbeats":>10}{"lock (beats)":>13}{"pred err":>9}')
    for name, options in CONDITIONS.items():
        rows = []
        for meter in METERS:
            for bpm in bpms:
                take = generate(meter, bpm, bars=bars, **options)
                r = track_take(take.beats, take.downbeats, take.frames)
                rows.append((r['meter'] == meter, r['downbeat_accuracy'] or 0, r['time_to_lock'],
                             r['prediction_error']))
        locks = [r[2] for r in rows if r[2] is not None]
        errors = [r[3] for r in rows if r[3] is not None]
        print(f'{name:<22}{sum(r[0] for r in rows):>6}/{len(rows):<2}{np.mean([r[1] for r in rows]):>10.2f}'
              f'{max(locks) if locks else "never":>13}{1000 * np.median(errors):>7.0f}ms')


def track_session(folder):
    """Phase 3 scores for a recording, against the clicks shifted by the take's own lag (see evaluate_session)."""
    meta, samples = load_session(folder)
    start = samples[0][0]
    frames = [replace(frame, t=frame.t - start) for frame in motion_frames(samples)]
    truth = np.array(meta['beats']) - start
    per_bar = BEATS_PER_BAR[meta['meter']]
    found = np.array([event.t for event in detect_beats(frames)])
    lag = take_lag(truth[per_bar:-per_bar], found)
    # People already move with the count-in, so its clicks count as true beats too
    count_in = np.array(meta['count_in_beats']) - start
    truth = np.concatenate([count_in, truth])
    downbeats = np.concatenate([count_in[::per_bar], np.array(meta['downbeats']) - start])
    r = track_take(truth + lag, downbeats + lag, frames)
    return {'take': folder.name, 'true_meter': meta['meter'], 'lag': lag, **r}


def usable_takes(folders, include_all=False):
    """The recordings to score; takes with the hand out of frame are reported and skipped unless include_all."""
    from pathlib import Path
    kept = []
    for folder in map(Path, folders):
        meta, samples = load_session(folder)
        missing = wrist_missing_share(meta, motion_frames(samples))
        if missing > MAX_WRIST_MISSING and not include_all:
            print(f'{folder.name}: excluded, wrist missing or outside the image in {100 * missing:.0f}% of frames')
        else:
            kept.append(folder)
    return kept


def main():
    args = sys.argv[1:]
    mode, lag_correct = 'all', '--lag-correct' in args
    if lag_correct:
        args.remove('--lag-correct')
    include_all = '--include-all' in args
    if include_all:
        args.remove('--include-all')
    if '--tracking' in args:
        args.remove('--tracking')
        if not args:
            synthetic_tracking()
            return
        for folder in usable_takes(args, include_all):
            r = track_session(folder)
            err = 'n/a' if r['prediction_error'] is None else f"{1000 * r['prediction_error']:.0f} ms"
            db = 'n/a' if r['downbeat_accuracy'] is None else f"{100 * r['downbeat_accuracy']:.0f}%"
            print(f"{r['take']}: meter {r['meter']} (true {r['true_meter']}), downbeats {db}, "
                  f"lock after {r['time_to_lock']} beats, prediction error {err}")
        return
    for flag, name in (('--trim-count-in', 'trim'), ('--middle-bars', 'middle')):
        if flag in args:
            args.remove(flag)
            mode = name
    if not args:
        synthetic_benchmark()
        return
    for folder in usable_takes(args, include_all):
        r = evaluate_session(folder, mode, lag_correct)
        err = 'n/a' if r['tempo_error'] is None else f"{100 * r['tempo_error']:.1f}%"
        print(f"{r['take']}: F {r['f']:.3f}, tempo error {err}, {r['found']} beats found vs {r['clicks']} clicks, "
              f"lag {1000 * r['lag']:+.0f} ms{' (corrected)' if lag_correct else ''}")


if __name__ == '__main__':
    main()
