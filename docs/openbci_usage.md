# OpenBCI usage

Run these commands from the repository root after activating the virtual environment (see `docs/openbci_setup.md`):

```powershell
.venv/Scripts/Activate.ps1
```

Install and the COM-port check are in `docs/openbci_setup.md`. The electrode map is in `docs/electrode_mapping.md`. Timing, roles, and markers are in `docs/experiment_protocol.md`.

The task is motor imagery. Do not physically move the hands or feet. Close the OpenBCI GUI before connecting. This app owns the Cyton.

## 1. Acquire data

```powershell
python -m scripts.acquisition.main
```

On the setup screen:

1. Choose an existing ID such as `S01`, or add the next free ID. No real name is stored.
2. Choose a session role. Nothing is preselected.
   - `pilot` — practice. Not used to fit or to score.
   - `train` — day-one calibration. This is the session the model is fit on.
   - `heldout_test` — a later calendar day. Score only. It cannot change the model.
   - `demo` — a live menu session. Not a training set and not the headline test.
3. Leave the size on Study (4 blocks, 10 FISTS and 10 FEET per block) unless you are only checking the pipeline. Debug is 1 block and is never the headline.
4. Select the COM port, click Connect, and wait until the screen reports 8 EEG channels and 250 Hz.
5. Click Start Experiment.

Each trial is a fixation cross, then the word `FISTS` or `FEET` for 4 seconds, then a rest cross. Between blocks, rest and press Space. Abort saves whatever was captured and releases the board.

A finished session is a new folder:

```text
data\openbci\sessions\S01\2026-10-07_20-15-30\
```

| File | What it is |
|---|---|
| `raw_brainflow.csv` | Untouched BrainFlow matrix. Channels are rows. |
| `eeg_samples.csv` | One sample per row: time, C3, Cz, C4, P3, Pz, P4, O1, O2, marker. |
| `events.csv` | One row per cue, including artifact flags. Flags start false. |
| `session_metadata.json` | Role, timing, channel map, trial order, and marker check. |

Check the markers before anyone is trained on the file:

```powershell
python -m scripts.acquisition.verify_recording data\openbci\sessions\S01\2026-10-07_20-15-30
```

A Study session with the alpha check off should show marker `10` once, marker `1` forty times (FISTS), marker `2` forty times (FEET), and marker `20` once. If a class marker is missing, `session_metadata.json` contains `"marker_mismatch": true` and training will skip that folder.

Record the train session on day one. On a later day, take the cap off, put it back on, and record a `heldout_test` with the same Study size and the same timing. A second block on the same day is not the next-day test.

## 2. Train

After at least one completed `train` session with `purpose: study`, default timing, and no marker mismatch:

```powershell
python -m scripts.training.train_subject_specific --participant S01
```

The fit uses the earliest eligible train session only. It does not read the held-out day, and it does not read another participant. The lock is fit on the unaligned epochs. Those epochs match notebook 11: 128 Hz, 7–30 Hz, and −0.5 to 4.0 s including both endpoints (577 samples), with the baseline running through the cue sample. Euclidean alignment, scored later, uses that notebook's D1 formula and does not replace the lock. Muscle ICA from the notebook is not applied. The console names the locked model (`csp_lda` or `tangent_svm`) and an abstain threshold. The within-session cross-validation number printed with that lock is a debug score, not the headline.

Files written:

```text
models\subject_specific\S01\lock.json
models\subject_specific\S01\csp_lda.joblib
models\subject_specific\S01\tangent_svm.joblib
models\subject_specific\S01\mdm.joblib
```

`lock.json` names the winner. All three models are saved so the later-day table can show the ones that were not locked.

## 3. View results

List every person, without pooling them:

```powershell
python -m scripts.evaluation.evaluate_model
```

Score one person:

```powershell
python -m scripts.evaluation.evaluate_model --participant S01
```

If the later-day test does not exist yet, the command says that no personal accuracy is claimed. It does not invent a number.

When both days exist, the console prints the saved model's later-day score, including the training-session Euclidean alignment, then the score after the later day is realigned on its own trials. It also prints whether the two days used the same acquisition numbers, and how many trials were flagged. Flagged trials are counted and kept. The held-out day does not choose the model.

The same score is saved at:

```text
results\openbci\S01\official_pair.json
```

Read these fields:

| Field | Meaning |
|---|---|
| `headline_balanced_accuracy` | The saved model's later-day score. The model already includes Euclidean alignment from the training session. |
| `headline_balanced_accuracy_ea` | The same locked model, refit after unsupervised Euclidean alignment. Train and test are aligned separately. |
| `headline_control_balanced_accuracy` | Same model, without alignment, on 0.5–4.0 s, after the cue flash. |
| `headline_control_balanced_accuracy_ea` | Same model with alignment, on 0.5–4.0 s. |
| `locked_model` | `csp_lda` or `tangent_svm`. Alignment does not change this name. |
| `protocols_matched` | True only when block count, trials per block, timing, channel map, and sampling rate match. |
| `models` | Each model has `primary` and `control` from the saved lock, plus `primary_ea` and `control_ea` from the alignment refit. |
| `alignment_note` | Alignment uses no class labels and does not change the lock. |
| `same_day_holdout` | A same-day test, if one exists. It is not the headline. |
| `artifact_trials` | Cue trials flagged for head or board motion, or for amplitude above 100 µV. None are removed. |
| `additional` | Later sessions that do not replace this pair. |

The personal-label curve, once a later-day test exists:

```powershell
python -m scripts.evaluation.calibration_curve --participant S01
```

That writes `results\openbci\S01\calibration_curve.csv` with balanced accuracy at 10, 20, and 40 labeled trials per class, for CSP+LDA and tangent-space SVM. The `alignment` column is `none` or `euclidean`. At each count, the train alignment uses only those selected trials. The test alignment uses every test trial and no labels. `results\openbci\S01\zero_trial.json` is the separate foundation-model panel. It stays "not configured" until a checkpoint is deliberately added. No weights are downloaded.

Do not compare these subject-specific numbers with the PhysioNet cross-subject result of about 0.63–0.65. Those are different experiments.

## 4. Demo, after a lock exists

```powershell
python -m scripts.demo.assistive_ui
```

Pick the same participant. The window shows the official-pair score from `official_pair.json` when that file has a headline number. The menu runs the tuned tangent-space SVM after Euclidean alignment. Every item stays listed on one screen. Decisions start on their own. FEET moves the highlight. FISTS selects the highlighted item and the screen names the class it read. Below the threshold the menu says it is not sure and the highlight does not move. Details are in `docs/demo_protocol.md`.
