# Motor-imagery protocol

The participant imagines the movement. They do not squeeze, tap, or move the hands or feet. A real movement would let the classifier learn muscle artifact instead of the imagery.

On the cue screen the large word is `FISTS` or `FEET`.

- FISTS: Imagine repeatedly squeezing/opening both fists. Do not physically move.
- FEET: Imagine repeatedly moving/squeezing both feet. Do not physically move.

Those words come from the cue set chosen in the collector (`cue_sets` in `configs/channels.yaml`). The default, `fists_feet_imagery`, is the imagery task and can be recorded as train or held-out test. The check sets, `left_right_hand_movement` (FISTS slot shows `RIGHT HAND`, FEET slot shows `LEFT HAND`) and `fists_feet_movement`, are real movement and must be recorded as Pilot. A cue set changes only the screen words. Markers stay 1 and 2, and the session metadata records `cue_set`, `cue_labels`, `cue_sounds`, and `executed_movement`. `eyes_closed_open` is the separate eyes task, a fail-safe alpha switch with its own model. It shuffles `EYES CLOSED` (FISTS slot) and `EYES OPEN` (FEET slot) trials with tones: one long low tone means close the eyes, two short high tones mean open them. It can be recorded as train or held-out test, and only the eyes model trains on it.

Tones are listed under `sounds` in `configs/experiment.yaml`. The alpha check plays the close tone at eyes closed and the open tone at the second eyes open, so the participant does not need someone to read the screen.

The other cue sets play one short high tone at cue onset and one low tone when the 4 s window ends, identical for both classes. The demo plays the same two tones around its imagery window.

The progress line is `Block 2 of 4 · Trial 7 of 20`. It does not name the next condition.

## Timing

Defaults in `configs/experiment.yaml`:

| Interval | Seconds |
|---|---|
| Quiet baseline before the trials | 30 |
| Fixation (`+`) | 2 |
| Imagery, cue stays up | 4 |
| Rest (`+`) | 2 |
| Quiet baseline after the trials | 15 |

Leaving every value at those defaults sets `protocol_deviation` false. Changing any of them sets `protocol_deviation` true. The run still starts. It is kept out of the headline score unless evaluation is passed `--allow-deviation`.

The alpha check is a checkbox, not a session type: 20 s eyes open, 20 s eyes closed, 20 s eyes open. Those markers never enter the classifier.

## Trial counts

Each block has the same number of FISTS and FEET. The order is shuffled inside the block so neither condition appears more than three times in a row. The limit does not cross a self-paced break.

| Preset | Blocks | Per class per block | Headline |
|---|---|---|---|
| Debug | 1 | 10 | no |
| Study | 4 | 10 | yes, if timing is unchanged |
| Extended | 6 | 10 | yes, if timing is unchanged |
| Custom | chosen | chosen | only at default timing and 40 to 100 per class |

Custom bounds are 1–20 trials per class per block, 1–8 blocks, and at most 100 trials per class.

## Markers

| Code | Meaning |
|---|---|
| 1 | FISTS cue onset |
| 2 | FEET cue onset |
| 10 | Baseline / experiment start |
| 20 | Experiment end |
| 31, 32, 33 | Eyes open, eyes closed, eyes open |

The cue text is drawn, the window is flushed, and then one marker is inserted, in that same callback. The timestamp stored in `events.csv` is the BrainFlow time of the sample that carries the marker.

Each block must contain exactly the planned number of marker 1 and marker 2. A missing class marker, or an extra one, sets `marker_mismatch` and the trainer skips that folder. A missing end or alpha marker is recorded and does not, by itself, discard the class cues.

## Roles

Start stays off until both a participant ID and a role are chosen. The role is not preselected.

| Role | Fit | Headline test |
|---|---|---|
| pilot | no | no |
| train | yes, when the other rules below pass | no |
| heldout_test | no | yes, on a later calendar day |
| demo | no | no |

A folder is eligible to fit only when `session_role` is `train`, `purpose` is `study`, `protocol_deviation` is false, `marker_mismatch` is false, the block counts match, the recording is complete, and it is not synthetic.

`heldout_test` is score-only. It cannot fit, choose the model, or set the abstain threshold.

## What is saved

`data/openbci/sessions/<ID>/<YYYY-MM-DD_HH-MM-SS>/`

- `raw_brainflow.csv` — untouched BrainFlow matrix, channels as rows
- `eeg_samples.csv` — one sample per row, named channels plus the marker
- `events.csv` — trial identity and three diagnostic flags
- `session_metadata.json` — the size, timing, seeds, and order actually used

Abort and closing the window stop the stream, release the board, and save whatever samples were captured with `status: aborted`. If no samples arrived, nothing is written.

## Headline pair

For each person, the official pair is the earliest eligible train session and the earliest held-out session on a later calendar day. The scorer compares trials per block, block count, timing, channel map, and sampling rate. If those numbers differ it still scores the pair and says the protocols were not matched. Later weeks stay in the folder as additional sessions. They do not replace that pair.

A same-day second recording is a same-day holdout, not a next-day score.

The score is subject-specific. It is not the PhysioNet cross-subject result (about 0.63 on 8 channels, about 0.65 on 16).

The locked model is the tuned tangent-space SVM after Euclidean alignment, the highest 8-channel result of the PhysioNet study (notebook 11, 0.638 subject-independent balanced accuracy). The alignment reference is fit on the training session only and saved with the model. A later-day score applies that saved reference. `headline_balanced_accuracy_ea` is a separate refit in which the later day is aligned on its own trials. The held-out day does not choose the model. The PhysioNet 0.638 figure is a cross-subject result and is a different experiment from a personal demo score.

## Artifact flags

Acquisition writes `movement_flag`, `extreme_amplitude_flag`, and `artifact_flag` as false. The epoch step fills them and does not delete trials.

`movement_flag` uses the accelerometer on the headset. It means the head or the board moved more than it did during the opening baseline. It does not mean a fist or a foot moved.

`extreme_amplitude_flag` is computed on the 7–30 Hz analysis copy. A trial is flagged when any channel's standard deviation in the imagery window exceeds 100 µV. `artifact_flag` is the OR of the two flags.

The analysis copy is never written back over the raw file. It follows notebook 11: microvolts converted to volts, resampled to 128 Hz, then band-passed at 7–30 Hz with a firwin filter. The epoch is the MNE window from that notebook, −0.5 s to 4.0 s with both endpoints included (577 samples) and a baseline from −0.5 s through the cue sample at 0 s. A control window from 0.5 s to 4.0 s is that same epoch cropped, because a model that only works in the first half-second may be using the cue flash.

Euclidean alignment uses the same formula as notebook 11 section D1. For one session, the mean of the trial covariances `X @ X.T / n_times` is symmetrized, a relative ridge of `1e-6` times the mean eigenvalue is added, and each trial is multiplied by `R` to the power `-1/2`. The train session and the later-day session are aligned separately. Class labels are not used.

Notebook 11 also fits a muscle ICA on each PhysioNet recording before the epoch. This app does not. Eight channels leave seven components, and the live demo has to use the same epoch function as training. The comparison with notebook 11 is the sample rate, the band, the epoch, the baseline, and the D1 alignment.
