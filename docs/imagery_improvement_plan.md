# S01 imagery: plan to get past 0.65 and steady the Cyton setup

## Context

Fists vs feet scored 0.650 on its later-day test (11/11), while eyes closed/open scored 0.94 with the same cap, person and code. The code path works. What the recordings and earlier chats show:

- **Fists vs feet is weak on this cap even with movement.** The 11/11 session included slight real movement on purpose (a debug step) and still gave 0.65. The 11/1 real-movement session showed no fists vs feet difference during 0.5-4 s. So the limit is the setup and the task pair more than imagery skill.
- **The shared ear-clip reference is the hardware problem, not the offsets.** Offsets of -2,000 to -29,000 µV are normal (rail is ±187,500). The damage comes from the SRB2/BIAS ear clips shifting: all-channel steps of 9,000-94,000 µV (11/1, 11/11), 60 Hz hum going from 5 to 150 µV with clip contact or the charger, and 8-30 Hz channels correlated ~0.83, which hides small local differences such as C3 vs C4.
- **Headset placement is not measured.** A 1-2 cm shift moves C3/C4 off the hand area and changes from day to day.
- **Thin data and an easy-to-overfit model.** One 80-trial train day; 36 features into an RBF SVM with C=1000. Shuffled CV said 0.81, first half to second half of the day says 0.53-0.63.
- **Much of the class difference is not motor.** 8-13 Hz drops on all eight channels for FISTS, strongest at O1/O2.

Constraints: 3-5 recording days left; open to stick-on reference/bias electrodes, moving electrodes, and another task. No extra movement prompts or confirmations in the collector. The plan is cut into work packages (WP) that each fit one sitting.

Target: 0.70 or more on a clean later day. Not guaranteed; WP7 is the fallback.

## Work packages

Each work package updates the notes when it is done.

| WP | What | Needs headset |
|---|---|---|
| 0 | Notes only: record that 11/11 had slight movement | no |
| 1 | Reference/bias electrodes, placement, session checklist | yes |
| 2 | Signal-quality gate in the collector, report fixes | no |
| 3 | Offline study on existing data; screening cue sets | no |
| 4 | Make the chosen pair and model trainable | no |
| 5 | Recording days: screening, 2 train days, clean test | yes |
| 6 | Optional: feedback practice mode | no |
| 7 | Fallback: one imagery vs rest switch | only if triggered |

WP0, WP2 and WP3 can run in parallel. WP1 parts can be ordered today.

## WP0 Notes

One line each in `data/openbci/S01_session_index.md`, the project notes and a `note` on the `results/openbci/S01/heldout_days.json` entry: `2026-11-11_09-48-20` included slight real movement as a debug step, so 0.650 is not a pure imagery score. No relabelling, no collector prompt.

## WP1 Reference, placement, checklist (participant)

**Reference and bias.** Move the two connections from the ear clips to the bone behind each ear (mastoid): SRB2 (bottom SRB pin) on one side, BIAS (bottom BIAS pin) on the other. Three ways, in the order to try them:
1. Today: keep the ear clips, add gel or paste, tape each clip to the earlobe and tape the lead to the frame. Record one Debug session and check for no all-channel steps.
2. If the OpenBCI Gold Cup Electrodes are on hand: fill two cups with Ten20 paste (paste, not runny gel), press them onto alcohol-wiped skin behind each ear, cover each with medical tape, plug into the same two pins. No other parts needed.
3. Otherwise stick-on ECG electrodes with snap cables, below.
- Cable: OpenBCI "EMG/ECG Snap Electrode Cables" (shop.openbci.com). One end snaps onto the electrode, the other is a female header that fits the Cyton pins directly.
- Electrodes: "Kendall EMG/ECG Foam Solid Gel Electrodes" (OpenBCI shop, about $20 for 30). On Amazon search "Kendall foam solid gel ECG snap electrodes" or "3M Red Dot ECG snap electrodes"; any disposable Ag/AgCl snap electrode works.
- Wipe the skin with an alcohol pad, press the electrode for 10 s, tape the lead to the frame so its weight does not pull.

**Placement, every session.** With a soft tape measure: Cz is halfway from the bridge of the nose to the bump at the back of the skull, and halfway between the two ear openings over the top. Seat the Cz node there, check C3/C4 sit level and equally far from Cz, and take a phone photo from the front and side to match next time.

**Checklist.** Charged Cyton battery, laptop on battery with the charger unplugged, dongle on a USB extension about 1 m from the head, power-cycle the Cyton after any OpenBCI GUI use, wait 2-3 minutes after putting the cap on. Go/no-go (numbers from WP2): 60 Hz hum under about 10 µV, 1-40 Hz RMS 5-20 µV on every channel, no all-channel step in 60 s.

## WP2 Quality gate

- `scripts/acquisition/board_session.py`: add 60 Hz µV and 1-40 Hz RMS to the channel line (reuse the metric functions in `scripts/acquisition/quality_report.py`). Add a common-step detector: all eight medians shift by more than ~2,000 µV within 1 s. Reword "Check that electrode" for offsets under the 20,000 µV rule.
- `scripts/acquisition/ui.py` / `experiment.py`: show a reference-step warning at the next block break (display only, no confirmation); store `reference_steps` in metadata; add `reference_step_flag` to events within ±1 s of a step. Flags are counted, never used to delete trials. Detection stays out of the callback that inserts markers.
- `quality_report.py`: stop counting a backwards counter step as ~253 lost samples; add RMS over trial windows only.
- Tests in `tests/test_openbci_pipeline.py`. Check: the report on `2026-11-11_10-02-58` shows about 130 lost samples, not 14,028; on `2026-11-11_09-48-20` a trial-window RMS near 7-9 µV with the two break steps listed.

## WP3 Offline study and screening cue sets

New read-only script `scripts/analysis/imagery_candidates.py`; epochs from `annotate_and_epoch(..., processed_root=None)` in `scripts/preprocessing/epoch_trials.py`, alignment from `scripts/preprocessing/euclidean_alignment.py`, pipelines from `build_pipeline` in `scripts/training/models.py`.

- Data: 11/7 imagery, 11/11 (slight movement), archived 11/1 real fists/feet and left/right. All of it is development data now; none of it produces a headline.
- Scoring: leave-one-block-out within a day and train one day -> test the other. No shuffled CV. Self-check first: the current lock must reproduce 0.650 on 11/11.
- Fixed candidate list, so nothing is tuned by search:
  1. Current: 8 channels, 7-30 Hz, tangent SVM (baseline).
  2. Same features, linear classifier (shrinkage LDA or logistic regression).
  3. Motor channels only (C3, Cz, C4) and motor + parietal (drop O1/O2).
  4. Windows 0.5-4 s and 1-4 s.
  5. Reference-free band power: log power of Cz-C3, Cz-C4, C3-C4 in 8-13 and 13-30 Hz, LDA.
  6. Filter bank (8-12, 12-16, 16-24, 24-30 Hz) tangent space, linear classifier.
  7. PhysioNet pretraining on the same channels, then S01 trials added.
  8. Each class vs the pre-cue fixation window (early read for WP7).
- PhysioNet check (notebook 11 pipeline, same folds): fists vs feet (runs 6, 10, 14) against left vs right fist (runs 4, 8, 12) on the current eight channels, and both again on a motor-centred eight. This says which pair and montage the public data favours.
- Screening cue sets in `configs/channels.yaml` (words only; pilot role; same markers 1/2):
  - `right_hand_feet_imagery`: RIGHT HAND / FEET. One hand gives a one-sided C3 change instead of both fists.
  - `left_right_hand_imagery`: RIGHT HAND / LEFT HAND. Needs C3 vs C4, which the shared reference was masking.
  - `hand_arithmetic`: RIGHT HAND / SUBTRACT (count down by 7s silently). A motor task against a non-motor one uses different brain areas and the parietal electrodes already on the cap.
  - existing `fists_feet_imagery` as the comparison.
- Output: `results/openbci/S01/imagery_candidates.json` and a short table. With 80 trials the standard error is about 0.055; a gap under 0.10 is not evidence, so prefer the simpler candidate.

**Gate 1 (with the WP3 table):** at most two pipelines carried forward, written into `docs/imagery_improvement_plan.md` before Day 1. The WP3 results and recommendation are in "Gate 1" at the end of this file.

## WP4 Make the chosen pair and model trainable (after Gate 2)

- The chosen cue set gets its own `task` key (`TASKS` in `scripts/common/config.py`) and lock folder, the way `eyes/` works, so the fists/feet lock and ledger stay untouched. Class words come from the cue set.
- Chosen pipeline added as a named model in `scripts/training/models.py` with its own `pipeline_name` in `lock.json`. Training and the demo keep the same epoch function.
- Multi-day training: `--use-all-train` aligns each train day on its own reference before pooling; `scripts/demo/realign.py` and the evaluator's `realign_per_session` path (built for eyes) serve the new task.
- Montage move only as a contingency (nothing reaches 0.65 in screening and the PhysioNet check favours the motor-centred eight): named montages in `configs/channels.yaml`, read from the session or lock, mixed montages never pooled. Eyes keeps the current montage.
- Tests: 577/449 epoch lengths unchanged, lock rules unchanged, new task never falls through to another task's lock.

## WP5 Recording days (recording, then scoring)

Each imagery session: eyes on the fixation cross, feel the movement about once a second, body still.

- **Day 1, screening (about 40 minutes of recording, all pilot).** New reference electrodes, measured placement. One real-movement session, right hand vs feet, as the setup check (beta at C3 should drop at least the ~10% seen on 11/1). Then the four screening cue sets, Custom 2 blocks x 10 per class (20 + 20) each, with breaks.
- **Gate 2 (same day).** Each pair is scored by leave-one-block-out with the Gate 1 pipelines. With 20 + 20 trials only a gap of about 0.15 means much. Take the best pair; if nothing stands out, take right hand vs feet. The pair is fixed from here on.
- **Day 2 and Day 3.** Chosen pair as `train`, Extended (60 + 60) each. After Day 2, report train-Day-2 -> test-Day-3-style numbers once Day 3 exists. Final lock after Day 3: `--use-all-train --replace-lock`, threshold from the training coverage curve.
- **Day 4, a later calendar day.** `heldout_test` Study, first 10 trials as the calibration block. The evaluator writes the clean number to that task's ledger.
- **Day 5, spare.** Second held-out day, or WP7.

## WP6 Optional: feedback practice

Collector option, `pilot` role only: after each window, score the epoch with the current model through `score_window` in `scripts/demo/assistive_ui.py` and show a bar for the cued class. Metadata records `feedback: true`; never trains or tests. Build only if Day 2-3 cross-day numbers are between 0.60 and 0.70 and a spare day exists.

## WP7 Fallback if Day 4 is under 0.70

A single switch: the better imagery class vs rest, driven through the existing scan mode (`MenuSession(scan=True)`), like the eyes task. Own cue set, task, lock, train day and later-day test. WP3 candidate 8 gives the early read.

## Verification

- `python -m unittest tests.test_openbci_pipeline tests.test_openbci_protocol` after every code WP; `tests.test_synthetic_markers` after any collector change.
- WP2: the two report checks above; a synthetic-board run shows the new channel line.
- WP3: baseline reproduces 0.650 before any candidate is trusted.
- WP5: `python -m scripts.acquisition.verify_recording <folder>` and `quality_report` on every new session; hum, RMS and step counts go into the project notes. Day 1 success for the hardware: no all-channel steps and hum under 10 µV for the whole session.
- End state: a `clean: true` ledger entry for Day 4 from a lock dated before it, with the calibration-block number beside it.

## Gate 1: WP3 results and recommendation (2026-11-13, decision record)

Source: `results/openbci/S01/imagery_candidates.json`, written by `python -m scripts.analysis.imagery_candidates` (`--part a`, `--part b`, `--part table` reprints the table). All of it is development data. No lock was created or replaced, and no number here is a headline. 11/11 included slight real movement on purpose.

**Self-check passed.** The saved lock scores 0.650 (52/80) on `2026-11-11_09-48-20`. A refit from `2026-11-07_09-50-41` by the same code also scores 0.650. It picks the same C=1000 and gamma=auto, and its alignment matrix equals the saved one.

### S01 candidates (balanced accuracy ± SE)

LOBO is leave-one-block-out within a day. `train ref` applies the training day's alignment to the other day, which is what the lock does today. `calib10` builds the test day's reference from its first 10 trials (labels not used) and scores the other 70. Movement is the archived 11/01 real fists/feet session, used for diagnosis only. "one class" means the model predicted the same class for every trial.

| Candidate | LOBO 11/07 | LOBO 11/11 | 07→11 train ref | 07→11 calib10 | 11→07 train ref | 11→07 calib10 | Movement LOBO |
|---|---|---|---|---|---|---|---|
| c1 baseline (lock) | 0.69 ± .05 | 0.68 ± .05 | **0.65** ± .05 | 0.66 ± .05 | 0.66 ± .05 | 0.64 ± .05 | 0.61 ± .05 |
| c2 tangent + LDA | 0.66 | 0.63 | 0.60 | 0.54 | 0.66 | 0.58 | 0.58 |
| c3a C3/Cz/C4 only | 0.69 | 0.58 | 0.44 | 0.50 one class | 0.53 | 0.56 | 0.54 |
| c3b motor+parietal | 0.65 | 0.65 | 0.51 | 0.50 one class | 0.58 | 0.57 | 0.51 |
| c4a window 0.5–4 s | 0.78 ± .05 | 0.76 ± .05 | 0.65 | 0.60 | 0.69 | 0.68 | 0.60 |
| c4b window 1–4 s | 0.79 ± .05 | 0.81 ± .04 | 0.70 ± .05 | 0.50 one class | 0.75 ± .05 | 0.71 ± .05 | 0.64 |
| c5 bipolar band power | 0.46 | 0.81 | 0.49 | 0.51 | 0.63 | 0.59 | 0.48 |
| c6 filter-bank tangent + LDA | 0.74 | 0.79 | 0.73 ± .05 | 0.59 | 0.70 | 0.70 | 0.59 |
| c7 PhysioNet + S01 | 0.73 | 0.64 | 0.59 | 0.63 | 0.55 | 0.59 | 0.56 |
| c8a FISTS vs fixation | 0.76 | 0.81 | 0.63 | 0.73 ± .05 | 0.70 | 0.59 | 0.79 |
| c8b FEET vs fixation | 0.70 | 0.85 | 0.61 | 0.63 | 0.65 | 0.66 | 0.65 |

Each SE is 0.04–0.06. A gap under about 0.10 is not evidence, and almost every gap in this table is under 0.10. The c8 rows use 80 windows from 40 trials, which are paired, so their SE is optimistic. Their "rest" is the fixation cross, while the task window shows a word on screen, so a visual difference is mixed into them.

What the table can and cannot say:
- **No candidate beats the baseline across days by a convincing margin.** The best day-to-day scores, c4b (0.70 / 0.75) and c6 (0.73 / 0.70) with the training-day reference, are only 0.05–0.09 above c1 (0.65 / 0.66).
- **Dropping the first 0.5–1 s helps within a day in every comparison.** LOBO rises from about 0.68 to 0.76–0.81 on both days, an increase of 0.08–0.14. This is the most consistent pattern in the table, but it is still borderline evidence.
- **The 10-trial calibration block is unstable for imagery.** It pushed c3a, c3b and c4b to a single class on 11/11. For eyes it worked. Do not rely on 10 trials to re-reference an imagery model.
- **Motor channels alone do worse across days** (c3a 0.44–0.53, c3b 0.51–0.58). The current model leans on P3/Pz/P4/O1/O2 more than on the motor strip. This fits the plan's note that much of the class difference is not motor.
- **The reference-free bipolar C3/Cz/C4 power reads the movement, not the imagery.** It scores 0.81 within 11/11 (slight real movement) and 0.46 within 11/07 (pure imagery). Under bipolar derivations, the pure-imagery day shows no lateral motor difference.
- **PhysioNet pretraining does not transfer.** The PhysioNet-only model scores 0.54 on 11/07 and 0.38 on 11/11. Adding S01 trials does not beat the baseline.
- **Imagery vs fixation (c8, for WP7) reads about 0.60–0.85.** FISTS vs rest reaches 0.73 day to day with the calibration block, and 0.79 on the real-movement session. That is an early sign that one imagery-vs-rest switch is reachable. The visual confound above still applies.
- The archived 11/01 right/left real-movement pilots (20 trials each, train one, test the other) score 0.35–0.85 with no pattern. They are too small to read.

### PhysioNet check: which pair and montage public data favours

This is the notebook 11 pipeline (EA per subject, tangent space, SVM tuned over the write-up grid) on all 109 subjects, with identical subject folds in all four cells (fold = subject rank mod 5). It uses no ICA and no CSP screening, the same as the Cyton apps, so it is not the write-up's 0.638. Runs 4/8/12 were downloaded from physionet.org on 2026-11-13 into a scratch folder outside the repository. Runs 6/10/14 are the existing `data/MNE-eegbci-data`.

| Pair \ montage | Cyton eight (C3 Cz C4 P3 Pz P4 O1 O2) | Motor eight (C3 Cz C4 FC1 FC2 CP1 CP2 Pz) |
|---|---|---|
| Fists vs feet (6, 10, 14), across subjects | 0.632 (fold SD 0.03) | 0.645 (0.04) |
| Left vs right fist (4, 8, 12), across subjects | 0.634 (0.02) | 0.646 (0.02) |
| Fists vs feet, within each subject (leave one run out) | **0.660** ± 0.014 | 0.643 ± 0.015 |
| Left vs right fist, within each subject | 0.591 ± 0.014 | 0.590 ± 0.014 |

- **Across subjects, all four cells are within 0.015 of each other.** That is no evidence for any pair or montage.
- **Within a subject**, which is closer to a personal decoder, fists vs feet beats left vs right by **0.070 ± 0.014** on the Cyton eight (71 of 109 subjects better) and 0.053 ± 0.013 on the motor eight.
- **Montage makes no difference** within a subject (0.017 ± 0.010 for fists/feet, 0.000 ± 0.011 for left/right).
- **So public data does not favour a different pair or a different montage.** If anything it argues against left vs right hand on eight channels. It cannot test right hand vs feet or hand vs arithmetic, because PhysioNet has neither. Day 1 screening is still the test for those.

### Recommendation

Carry forward at most these two pipelines to Day 1 scoring:
1. **c1 baseline** (current tangent SVM, −0.5–4 s). It is the reference everything is measured against, and WP4 needs no new code for it.
2. **c4b, the same pipeline on the 1–4 s window.** It is a one-setting change. It was higher than c1 in six of seven S01 comparisons, and the seventh was a calibration-block collapse. It also keeps the cue flash and the onset tone out of the epoch. The 0.5–4 s window (c4a) is the safer fallback if 1–4 s is too short for 20 + 20 screening trials.

Not carried forward: c6 (similar numbers to c4b, 144 features, more to go wrong), c5 (reads movement), c7 (no transfer), and c2/c3 (no better or worse). Keep c8 for WP7 only.

Notes for Gate 2 and WP4: score screening pairs by LOBO with the training-blocks reference. Treat any 10-trial calibration-block number for imagery with suspicion. Stay with the Cyton eight.

## Gate 2 and WP4 (2026-11-14)

**Gate 2:** `hand_arithmetic` (RIGHT HAND / SUBTRACT) with the **c1 baseline** pipeline (tuned tangent SVM, −0.5–4 s). Day 1 LOBO, 20 + 20 each (`results/openbci/S01/wp5_day1_scores.json`): hand/arithmetic c1 0.75 (c4b 0.55), right/left hand 0.625, right hand/feet 0.475, fists/feet 0.425. The pair is fixed from here on.

**WP4 done.** `hand_arithmetic` is its own task (`TASKS`, `REALIGN_TASKS` in `scripts/common/config.py`), trainable as train or held-out test, with its lock in `models/subject_specific/<ID>/hand_arithmetic/` and results in `hand_arithmetic_official_pair.json` / `hand_arithmetic_heldout_days.json`. The lock is the c1 tangent SVM with `pipeline_name: wp3_c1_tuned_tangent_svm_-0.5_4.0s` and `realign_per_session: true`. `--use-all-train` aligns each train day on its own reference before pooling; the latest train day's matrix is the demo's fallback. The montage contingency was not needed. The Day 1 screening folder stays a pilot.

Day 2 and Day 3: collector cue set "Right hand imagined vs silent subtraction (hand_arithmetic task)", role `train`, Extended. After Day 3: `python -m scripts.training.train_subject_specific --participant S01 --task hand_arithmetic --use-all-train --replace-lock`. Day 4: role `heldout_test`, Study; then `python -m scripts.evaluation.evaluate_model --participant S01 --task hand_arithmetic`.

## Calibration-block and classifier check (2026-11-15, after the two train days)

`python -m scripts.analysis.hand_arithmetic_calibration` (read-only; `results/openbci/S01/hand_arithmetic_calibration_check.json`). Train on one train day, test on the other; the test day's block 1 (10 + 10) is the calibration block and blocks 2–6 (100 trials) are scored. Balanced accuracy (RIGHT HAND / SUBTRACT recall):

| Train → test | Classifier | Training-day ref | Block 1 unlabelled | Block 1 labelled shift | Block 1 labelled refit | All-trial ref (not deployable) |
|---|---|---|---|---|---|---|
| 14 → 15 | tangent SVM (lock) | 0.56 (.88/.24) | 0.55 (.10/1.0) | 0.59 (.20/.98) | 0.63 (.32/.94) | 0.63 |
| 14 → 15 | tangent + LDA | 0.62 (.94/.30) | 0.57 | 0.58 | 0.57 | 0.69 |
| 14 → 15 | CSP + LDA | 0.50 (.98/.02) | 0.57 | 0.57 | 0.57 | 0.61 |
| 14 → 15 | MDM | 0.72 (.68/.76) | 0.57 | 0.66 | 0.57 | 0.67 |
| 15 → 14 | tangent SVM (lock) | 0.72 (.66/.78) | 0.59 (.96/.22) | 0.60 | 0.63 | 0.72 |
| 15 → 14 | tangent + LDA | 0.73 (.74/.72) | 0.62 | 0.59 | 0.60 | 0.72 |
| 15 → 14 | CSP + LDA | 0.70 (.48/.92) | 0.68 | 0.69 | 0.67 | 0.68 |
| 15 → 14 | MDM | 0.58 (.76/.40) | 0.63 | 0.62 | 0.63 | 0.62 |

- **A block-1 calibration, labelled or not, does not help.** It often flips the bias to the other class.
- **No classifier is better in both directions.** Each one's two numbers differ by 0.10–0.20, larger than the gaps between classifiers. The tangent SVM's 15 → 14 score was 0.58 on all 120 trials with another tuning seed earlier the same day and 0.72 here on blocks 2–6, so one cross-day number moves by about ±0.1.
- **Why block 1 fails:** block 1 is unlike the rest of its own day. Mean signal power in block 1 is 1.7× (11/14) and 2.4× (11/15) the median of blocks 2–6, and its covariance mean is as far from blocks 2–6 (Riemannian distance 0.78 and 1.15) as one day is from the other (1.14). Blocks 2–6 sit 0.19–0.46 from their day mean (one 0.70). The signal is still settling during the first block after the cap goes on.
- Decision: no labelled calibration and no classifier change; no code change to the apps. The lock stays as fitted 2026-11-15 11:28. Practical change for the next recording: wait about 10 minutes with the cap on (or run a throwaway Debug pilot) before pressing Start, so block 1 is not the settling period.

## Settling check: is block 1 the problem? (2026-11-15)

`python -m scripts.analysis.hand_arithmetic_settled` (read-only, sibling of the calibration script; `results/openbci/S01/hand_arithmetic_settled_check.json`). Balanced accuracy on test-day blocks 3–6 only (80 trials, SE about 0.055) in every cell; recalls are RIGHT HAND / SUBTRACT. The tuned SVM is the mean [range] over 5 tuning seeds. A = train all six blocks, unlabelled alignment from test block 1. B = train blocks 2–6, training-day reference. C = B + unlabelled alignment from test block 2. D = B + block 2 labelled, line shifted. E = B + block 2 labelled, refit. F = B, test aligned on its blocks 2–6 (transductive). G = F but trained on all six blocks (transductive).

| Train → test | Classifier | A | B | C | D | E | F | G |
|---|---|---|---|---|---|---|---|---|
| 14 → 15 | tangent SVM (lock) | 0.56 [0.53–0.60] (.27/.84) | 0.55 [0.54–0.59] (.85/.26) | 0.64 [0.60–0.68] (.48/.79) | 0.69 [0.59–0.76] (.68/.71) | 0.61 [0.59–0.65] (.29/.94) | 0.71 [0.60–0.76] (.56/.86) | 0.69 [0.68–0.71] (.53/.86) |
| 14 → 15 | tangent + LDA | 0.56 (.12/1.0) | 0.66 (.95/.38) | 0.68 (.50/.85) | 0.69 (.53/.85) | 0.68 (.42/.93) | 0.71 (.57/.85) | 0.76 (.62/.90) |
| 14 → 15 | CSP + LDA | 0.54 (.07/1.0) | 0.57 (.97/.17) | 0.68 (.38/.97) | 0.69 (.40/.97) | 0.69 (.42/.95) | 0.75 (.70/.80) | 0.65 (.42/.88) |
| 14 → 15 | MDM | 0.56 (.12/1.0) | 0.59 (.95/.23) | 0.61 (.25/.97) | 0.62 (.28/.97) | 0.56 (.15/.97) | 0.75 (.60/.90) | 0.65 (.42/.88) |
| 15 → 14 | tangent SVM (lock) | 0.60 [0.54–0.61] (.97/.23) | 0.57 [0.55–0.61] (.88/.28) | 0.64 [0.55–0.75] (.74/.53) | 0.68 [0.62–0.75] (.71/.64) | 0.72 [0.56–0.78] (.82/.62) | 0.67 [0.61–0.75] (.76/.57) | 0.78 [0.78–0.79] (.85/.71) |
| 15 → 14 | tangent + LDA | 0.64 (.93/.35) | 0.62 (.90/.35) | 0.70 (.62/.78) | 0.75 (.78/.72) | 0.74 (.80/.68) | 0.71 (.65/.78) | 0.80 (.82/.78) |
| 15 → 14 | CSP + LDA | 0.70 (.75/.65) | 0.74 (.55/.93) | 0.68 (.72/.62) | 0.72 (.72/.72) | 0.75 (.72/.78) | 0.71 (.72/.70) | 0.70 (.75/.65) |
| 15 → 14 | MDM | 0.64 (.68/.60) | 0.53 (.75/.30) | 0.53 (.75/.30) | 0.61 (.72/.50) | 0.55 (.80/.30) | 0.59 (.72/.45) | 0.61 (.72/.50) |

Conclusion:
- **Settling idea: only weakly supported.** For the locked tangent SVM, calibrating on block 2 instead of block 1 gains C +0.08 / +0.04, D +0.13 / +0.08, E +0.05 / +0.12 (14→15 / 15→14), roughly 1–2 SE of a difference (about 0.08) and with tuning-seed ranges of 0.06–0.2. Only D reaches the 0.10 bar, and only in one direction. The other classifiers move the same way for C/D in both directions only for tangent+LDA (+0.12/+0.06 for C) and CSP+LDA (+0.14/−0.02); MDM does not.
- **Dropping block 1 from training does not help.** F − G (same test alignment, blocks 2–6 vs all six): SVM +0.02 / −0.11, tangent+LDA −0.05 / −0.09, CSP+LDA +0.10 / +0.01, MDM +0.10 / −0.02. No classifier gains by about 0.10 in both directions; the lock's classifier loses in one.
- **One-class bias is not fixed by training on blocks 2–6 alone** (B: recalls still .85/.26 and .88/.28). Block-2 alignment (C–E) balances recalls for the SVM somewhat, but that is a calibration effect, not evidence that block 1 spoils the training day.
- **Refit the lock without block 1 before Day 4: not shown.** Keep the 2026-11-15 11:28 lock. Nothing was refitted.
- Practical line stands: let the cap settle about 10 minutes before Start so the test day's first block is usable as calibration; the block-2 results are only suggestive and cost 20 more trials of calibration.

## Same-day refit check (2026-11-15)

`python -m scripts.analysis.hand_arithmetic_refit` (read-only; `results/openbci/S01/hand_arithmetic_refit_check.json`). Test set in every row: all 40 trials of the 11/14 10:00 pilot (read only; it stays `trainable_task: false`). Balanced accuracy (RIGHT HAND / SUBTRACT recall); SE about 0.08. The tuned SVM is the mean [range] over 5 tuning seeds.

| Row | Tangent SVM | Tangent + LDA |
|---|---|---|
| 1. Train 11/14 13:15 (cap refitted, same day), training-day ref | 0.73 [0.68–0.78] (.63/.84) | 0.78 (.65/.90) |
| 2. Same, pilot aligned on its own 40 trials | 0.77 [0.72–0.82] (.61/.92) | 0.75 (.60/.90) |
| 3. Train 11/15 (other day), training-day ref | 0.70 [0.62–0.72] (.63/.77) | 0.75 (.80/.70) |
| 4. Same, pilot aligned on its own 40 trials | 0.73 [0.70–0.75] (.72/.75) | 0.78 (.80/.75) |
| 5. Leave one block out inside the pilot | 0.68 [0.62–0.75] (.63/.73) | 0.68 (.65/.70) |

Riemannian distance between covariance means: pilot to 11/14 train1 1.12, pilot to 11/15 train2 1.02, train1 to train2 1.14. Mean power, pilot / blocks 2–6: 1.97 of train1, 1.69 of train2.

Conclusion:
- **(c) not distinguishable, and neither (a) nor (b) holds.** Rows 1 and 3 differ by 0.03 (SVM) and 0.03 (LDA), far inside the SE of 0.08; no row collapses to one class (recalls 0.60–0.90).
- Refitting the cap alone did **not** produce the one-class collapse seen between train days, so (b) is not shown. Row 1 is not clearly better than row 3, so (a) is not shown either.
- The pilot sits as far from train1 in covariance (1.12) as train1 sits from train2 (1.14), and carries about twice the signal power. A distance that size did not hurt a 40-trial test here, so covariance distance alone does not predict the collapse.
- Caveat: 40 trials, one session, and the pilot had its own screening-day timing; this is a hint only. No app code or lock changed.

## Day 3 (11/18) and filtering checks (2026-11-18) — resume here

### Day 3 recording

`2026-11-18_19-57-01_right_sub_train3`: hand_arithmetic, train, Extended 60 + 60, markers matched, default timing, eligible. Quality report in `results/openbci/S01/signal_quality_2026-11-18_19-57-01_right_sub_train3/`.

- The channel line was amber in blocks 1–2 only. Replaying the live line (4 s windows every 2 s): O2 60 Hz hum ~20 µV in blocks 1–2, O1 ~11 µV in block 2, every other pin under 10 µV. After the ~4 min break before block 3, all pins were under 8 µV. Hum is outside the 7–30 Hz band.
- Trial-window 1–40 Hz RMS 9–13 µV. 5 small common steps (~2,100–2,900 µV), none inside a trial. ~79 samples lost by counter, ~0 by clock.
- Block 1 power 2.1× and block 2 1.3× blocks 3–6 (the same settling pattern as 11/14 and 11/15).

### Lock

- Refit 2026-11-18 20:03:17 with `--use-all-train --replace-lock` on 11/14 + 11/15 + 11/18, each day EA-aligned on its own reference. `tangent_svm` C 1000 gamma auto, threshold 0.65 from the curve (covers 41%, 0.83 out of fold), fallback alignment 11/18. The current recipe is unchanged; only the data changed.
- The two-day lock (11/15 11:28) is archived in `data/openbci/archive/2026-11-18_hand_arithmetic_two_day_lock/`.

### Development numbers

All read-only, all with Euclidean alignment per day. Results are in `results/openbci/S01/hand_arithmetic_*` (named below). Balanced accuracy, SVM / tangent+LDA. "First 10" = test day aligned on its first 10 trials, the other 110 scored (deployable, the Day 4 setup). "All trials" = test day aligned on all its own trials (transductive, upper bound, not usable live). One day of 120 trials has SE about 0.04.

Within 11/18 (`hand_arithmetic_train3_check.json`): leave-one-block-out 0.65 / 0.72 (lowest of the three days; 11/14 0.76, 11/15 0.75). Blocks 1–2 → 3–6: 0.54 / 0.56 (one class). Blocks 3–6 → 1–2: 0.73 / 0.70, so blocks 1–2 are not junk.

One train day → another (first 10):

| Trained on | → 11/14 | → 11/15 | → 11/18 |
|---|---|---|---|
| 11/14 | — | ~0.59 (one class) | 0.50 / 0.50 (all SUBTRACT) |
| 11/15 | 0.54–0.58 | — | 0.67 / 0.71 |
| 11/18 | 0.66 / 0.65 | 0.69 / 0.69 | — |

11/18 is the best teacher and the only day that never collapsed to one class.

Leave one day out, two days → the third (`hand_arithmetic_lodo_drop_early.json`, SVM mean of 3 tuning seeds):

| Train → test | Training-day ref | **First 10** | Block 2 calibration, scored on 3–6 | All trials |
|---|---|---|---|---|
| 11/14 + 11/15 → 11/18 | 0.55 / 0.53 | **0.56 / 0.51** | 0.63 / 0.65 | 0.63 / 0.63 |
| 11/15 + 11/18 → 11/14 | — | **0.59 / 0.62** | 0.74 / 0.73 | 0.72 / 0.71 |
| 11/14 + 11/18 → 11/15 | — | **0.74 / 0.77** | 0.80 / 0.80 | 0.76 / 0.75 |

The 11/15 row is the easiest test day (clean first trials). The fair summary of the current recipe is the mean, about 0.62 / 0.63. Block 2 as calibration is better on every row (costs 20 trials instead of 10).

### Does dropping blocks help? No.

- Drop 11/18 blocks 1–2 only (train on 11/18 alone or with one other day, test 11/14 and 11/15): up in 5 of 16 cells, down in 9, sometimes by more than 0.10.
- Drop block 1, or blocks 1–2, from every train day: no better than all blocks (`hand_arithmetic_lodo_drop_early.json`).
- All 22 drop-0/1/2-block sets of 11/18 (`hand_arithmetic_train3_block_combos.json`): means 0.64–0.72 against 0.70 / 0.68 with nothing dropped. The best set wins by about 0.02: noise.

### Label-free rules (`hand_arithmetic_lodo_rules.json`)

Leave one day out, first 10 as calibration, single tuning seed. Rules use no labels and are applied the same way to the training days and the test day's reference.

| Rule | → 11/14 | → 11/15 | → 11/18 | **Mean** |
|---|---|---|---|---|
| Current recipe (EA, all trials) | 0.60 / 0.62 | 0.67 / 0.77 | 0.59 / 0.51 | **0.62 / 0.63** |
| Drop outlier trials (Riemannian distance > median + 3 MAD, per day) | 0.57 / 0.64 | 0.75 / 0.76 | 0.74 / 0.73 | **0.69 / 0.71** |
| EA reference without outlier trials (all trials trained) | 0.59 / 0.62 | 0.68 / 0.76 | 0.73 / 0.67 | 0.67 / 0.69 |
| Drop blocks with power > 1.5× day median (catches block 1 on all three days) | 0.64 / 0.62 | 0.58 / 0.72 | 0.49 / 0.51 | 0.57 / 0.62 |
| Riemannian re-centre + stretch (tangent features scaled to unit mean distance per day) | 0.66 / 0.65 | 0.77 / 0.75 | 0.68 / 0.65 | **0.70 / 0.69** |

Outliers flagged: 11/14 12 trials, 11/15 3, 11/18 6 (3 in block 1, and the first 10 trials of 11/18 contain outliers). Most of the outlier-rule gain is on 11/18. Re-centre + stretch is the most even across the three days. Caveats: three test days, five rules compared, so part of the gain may be chance. Neither rule is in the app; using one means changing trainer, demo, realign and evaluator together so live scoring matches training.

### Open decisions and next steps

1. **Recording days left?** The plan started with 3–5; 11/14, 11/15 and 11/18 used three.
2. **If two or more days are left (recommended):** record train 4 on a new day (role `train`, Extended, hand_arithmetic). Cap on 10 minutes before Start; re-press O1/O2 until the line is green before block 1. Same evening: score the 20:03 lock on train 4 with first-10 calibration under the current recipe, outlier rejection, and re-centre + stretch. Pick the method from four days, build it into the app if it is not the current recipe, refit on all four train days. Then held-out on a **later calendar day** than train 4 (role `heldout_test`, Study), then `evaluate_model --task hand_arithmetic`.
3. **If only one day is left:** skip train 4; decide the method from the three days above (re-centre + stretch leans ahead) and refit before recording the held-out day.
4. The method must be fixed before the held-out day is recorded. Do not let the held-out day choose it.
