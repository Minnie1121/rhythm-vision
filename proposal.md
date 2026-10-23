# Rhythm Vision — Project Proposal

## Abstract

This project proposes a real-time computer vision system that allows users to control musical accompaniment through natural hand and body movements. Using a webcam, the system will track gestures such as conducting, bouncing, or nodding to estimate tempo, detect beats, and infer the intended meter. It will then use this information to control and adapt MIDI-based backing tracks in real time. To reduce noticeable delay, the system will also predict upcoming beats and schedule the music accordingly. Additional gestures will allow users to adjust features such as tempo, key, repetition, and sound effects. Visual feedback, including motion trails and beat indicators, will help users understand what the system is detecting. Our goal is to create an intuitive and hands-free way for musicians, especially beginners, to interact with music without needing to enter technical values such as BPM or time signature.

## Problem Statement and Motivation

When creativity flows during a music sketching ideas or experiment session, amateur artists know how fast music feels but not the exact BPM or meter. Yet tools such as metronome or backing tracks need these numerical settings before musicians can play along. A purely reactive gesture system can also have noticeable delay and disrupt the creativity flow. Therefore, Our system addresses this by using computer vision to recognize conducting gestures, estimate the intended tempo and meter, predict upcoming beats, and recommend backing tracks by automatically previewing short excerpts that users can try hands-free.

The project is motivated by our shared interest in music and real-time human motion understanding. Ruby is a classically trained musician and she often found herself in a situation when the technicality disrupted her artistic flow. Minnie and Geri have experience with music and learning instruments. We want to explore whether gestures can provide an intuitive and expressive way to control accompaniment without entering numerical values or leaving the instrument. More broadly, the project connects movement, music, and visual feedback. On the technical side, we are also curious about whether beat prediction can reduce perceived system latency.

## Methodology (Key methods you propose to use, models, techniques, datasets, evaluation metrics, tools)

### Tempo and Beat Detection

It is going to be a real-time pipeline running on a laptop CPU from a webcam. We will start with some simple methods at each stage and add learning where measurements show the simple method fails.

Gestures set the tempo, pick a backtrack, then shape playback.

- **Pose tracking:** We will start with MediaPipe Hands and Pose (a pretrained network that detects the palm) to give 2D/3D keypoints for wrist position for conducting, and all other points for command gestures. We track the dominant wrist when the user conducts, and head or torso keypoints when they bounce or nod.

- **Beat detection.** Some metrics that can be calculated to detect beats are velocity (subtracting positions between frames), beat (a sharp reversal at the bottom of a stroke and a local minimum of height). We will also reject false beats by requiring a minimum stroke size, so small wiggles don't count, and a minimum time between beats, so one bounce doesn't fire twice. We will smooth trajectories (One Euro filter) and detect these events online.

- **Predictive tempo and phase tracking.** Detected beats feed a Kalman filter or phase-locked loop that estimates tempo (BPM) and phase and predicts the time of the next beat. The audio engine schedules that beat ahead of time, offset by the measured system latency.

- **Meter inference.** We estimate the meter (2, 3, or 4) from the periodicity of beat amplitude: accented downbeats have larger displacement or velocity. A finger-count gesture (hold up 3 fingers for 3/4) is a robust fallback and a baseline. For trained users we also compare against classifying the shape of the conducting pattern.

- **Learned fallback (if needed).** If heuristic beat detection fails on children’s motion, we train a small temporal model (1D CNN or GRU over keypoint sequences) on our collected data to output beat probability.

### Music generation

The backing track is MIDI rendered through a SoundFont or software synth, or the user’s own choice of music. Changing MIDI tempo only reschedules notes, so there are no time-stretch artifacts, and tempo can change smoothly mid-bar. Chord progressions are stored as scale degrees, so any key is one transposition. A genre is a bundle of drum groove, bass rhythm, chord style, and instrument sounds. Drum grooves come from the Groove MIDI Dataset; bass and chord patterns are written by us for 2/4, 3/4, 4/4, 3/8, and 6/8. We will extend to other time signatures if time allows.

### Secondary controls: key and genre

- **Key from instrument recognition.** A zero-shot CLIP-style model detects the instrument in frame (piano, guitar, violin, ukulele) and picks a comfortable default key. A beginner mode offers a pentatonic backing on piano black keys, where any note sounds consonant.

- **Genre from movement quality.** Kinematic features (smoothness/jerk, amplitude, sharpness of reversals) map to genre: flowing motion → ballad, sharp motion → rock or funk, bouncy motion → pop. A gesture menu is the fallback.

### Generative visuals

The same kinematics drive a particle and trail visualization that pulses on each detected beat. It is both the art and live feedback that shows users what the system detected.

## Datasets (public datasets, collected, or synthetic, that you propose to use)

### Gesture datasets include:

#### Self-collected gesture recordings

Collect webcam recordings of participants conducting (or moving along) with click tracks at different tempos and meters.

Start with a small set using our own team members, then expand to participants with different levels of musical experience if time allows.

The click track provides ground-truth beat timing and BPM, so these recordings can be used to evaluate tempo estimation, beat timing, time-to-lock, and meter detection.

#### Optional synthetic trajectories

Simplified 2D wrist-motion sequences generated with known tempo and beat timing.

These can be used as controlled test cases with adjustable noise, jitter, amplitude variation, or tempo changes.

This would be optional and mainly useful for debugging.

### Music datasets include:

- **MAESTRO:** Large collection of classical piano performances with aligned MIDI and audio.

- **POP909:** 909 pop songs in MIDI format, with accompaniment tracks and annotations such as beats, chords, keys, and tempo.

- **Groove MIDI Dataset:** Human-performed drum grooves in MIDI format with tempo and style information.

## Project Plan

### Weeks 1–2: Setup and motion tracking

Set up the webcam-based application and implement hand, wrist, head, and body tracking using MediaPipe. Define the initial gesture set and test real-time keypoint tracking.

### Weeks 3–4: Beat and tempo detection

Implement trajectory smoothing, beat detection, and tempo estimation from repeated movements such as conducting, bouncing, or nodding. Test performance across different tempos.

### Weeks 5–6: Beat prediction and meter detection

Add predictive tempo and phase tracking using a Kalman filter or phase-locked loop. Implement meter detection from accented beats and add finger-count gestures as a fallback.

### Weeks 7–8: Music playback and gesture controls

Connect the gesture system to MIDI backing tracks. Add controls for changing tempo, transposing the key, repeating sections, and adjusting selected music features through gestures.

### Week 9: System integration and visual feedback

Combine the computer vision, beat prediction, music playback, and gesture controls into one real-time application. Add visual feedback such as motion trails, beat indicators, and labels showing what the system detects.

### Weeks 10–11: Testing, fine-tuning, demo, and presentation

Test the full system using collected gesture recordings and evaluate tempo accuracy, beat timing, time-to-lock, meter recognition, and overall responsiveness. Fine-tune the system based on the results, fix remaining issues, and prepare the final demo, presentation, and project results.

## Expected Outcomes (e.g. system, demo, benchmark results)

A real-time application where users control a backing track through body and hand gestures instead of entering musical parameters manually.

- The system should recognize the intended tempo and time signature and update the accompaniment accordingly.

- Users should be able to adjust playback tempo, transpose the key, repeat sections, and trigger selected sound effects using predefined gestures. (If time allows, users can customize which gestures correspond to which controls.)

- The system should support built-in backing tracks from the selected MIDI datasets and allow users to upload their own MIDI files across different music styles.

- Benchmark results: Quantitative evaluation of tempo estimation, beat timing, time-to-lock, meter recognition, and end-to-end responsiveness.
