# Assistive demo

The demo is a four-item menu. It does not classify every sample. One cued imagery window produces at most one action, then the menu waits out a cooldown.

Default items in `configs/demo.yaml`:

| Item | Spoken line |
|---|---|
| WATER | I would like water. |
| FOOD | I am hungry. |
| BATHROOM | I need the bathroom. |
| HELP | I need help. |
| PAIN | I am in pain. |
| YES | Yes. |
| NO | No. |
| STOP | Please stop. |

FEET moves the highlight to the next item. FISTS selects the highlighted item and, when speech is available, speaks the line. If confidence is below the threshold stored with that person's model, the screen says it is not sure and the highlight does not move. Unsure is not a third class.

The imagery window is 4 seconds, the same length the model was trained on, with 0.5 seconds of pre-cue rest so the live epoch is −0.5 to 4.0 s. The screen stays up a quarter-second longer so the sample at 4.0 s is in the buffer. That sample is part of the MNE epoch used in notebook 11. The extra quarter-second is not added to the epoch. One short high tone sounds when the imagery window opens and one low tone when it closes, the same tones the collector plays around each training cue (`sounds` in `configs/experiment.yaml`). Every item stays listed on one screen. The highlighted row is the current item. A decision starts on its own after the previous cooldown, so the person does not press a button to begin one. After the window, the screen names the class it read. FEET moves only the highlight. FISTS leaves the highlight where it is and shows that the item was selected.

The threshold comes from that person's training coverage curve. Until a curve exists, the demo abstains below 0.80 and says so. The number shown beside the menu is the later-day score of the saved model, which already applies the training-session Euclidean alignment. When a second score is in the file, that is the same comparison after the test session is realigned on its own trials. The menu runs the tuned tangent-space SVM with Euclidean alignment, the highest 8-channel result of the PhysioNet study (notebook 11). A within-session cross-validation number is not that score. A refit that uses later training days is stored separately and is not what this screen loads.

The demo loads only the selected person's lock. If that person has no lock, it does not start and it does not open another person's model. If the dongle drops, it stops issuing actions and releases the board.

## Commands

From the repository root, with the virtual environment active:

```text
python -m scripts.demo.calibration --participant S01
python -m scripts.demo.assistive_ui
```

Calibration does not open the COM port. It locks the model from the earliest eligible train session, writes the official-pair score when a later-day test exists, and writes the 10/20/40 personal-label curve. `--record` opens the collector first and trains only after that window has closed.

`--use-all-train` writes a demo refit sidecar and does not replace the headline lock. Adding `--replace-lock` replaces the headline lock, still leaving out any train session dated after the official held-out test.

The zero-trial foundation point is a separate panel. No weights are downloaded in this pass, so that panel reports that the model is not configured.

## Eyes task

The setup screen offers a second task, eyes closed versus eyes open, as a fail-safe when imagery is not yet reliable. It loads the person's separate eyes lock. The window timing is the same. It scans: after every window the highlight moves on by itself unless the window is read as eyes closed at or above the threshold, which selects the highlighted item and speaks it. Eyes open is the less certain reading live, so it is never needed to act. Two short high tones at the end of the window mean open the eyes. Below the locked threshold the menu is not sure and does not move. This is an alpha switch, not motor imagery, and it is reported separately.

The eyes lock is Euclidean-aligned. On each demo day, record a short eyes session first (any role except train, for example Pilot with the Debug preset), then run `python -m scripts.demo.realign --participant S01 --task eyes --session <that folder>`. The setup screen names the alignment in use. Without a same-day realignment the demo falls back to the training day's alignment.
