# OpenBCI Cyton setup (Windows)

This app records the Cyton, shows the motor-imagery cues, and inserts markers into the same BrainFlow stream. The OpenBCI GUI must stay closed while it runs. One Python process owns the board.

The electrode map is not the Ultracortex default. See `docs/electrode_mapping.md` before the first session. CH1 is C3, CH2 is Cz, CH3 is C4, CH4 is P3, CH5 is Pz, CH6 is P4, CH7 is O1, and CH8 is O2.

Day-one recording, training, and where to read the score are in `docs/openbci_usage.md`.

## 1. Install Python

Install Python 3.11 or newer from [python.org](https://www.python.org/downloads/) and check "Add python.exe to PATH". The project was developed on Python 3.14. The python.org installer includes Tk, which the apps need.

## 2. Create the virtual environment

From the repository root:

```powershell
python -m venv .venv
```

## 3. Install requirements

```powershell
.venv/Scripts/Activate.ps1
```

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` covers the recording app, training, evaluation, and the demo. The quantum notebooks also need `requirements-quantum.txt`.

## 4. Identify the Cyton COM port

Plug in the Cyton dongle. In Device Manager, open Ports (COM & LTP) and note the USB Serial Device, for example `COM3`. Ports 10 and above are passed to BrainFlow as `\\.\COM10`. The setup screen lists the ports it can see. You can also type one.

## 5. Close the OpenBCI GUI

The GUI and this app cannot share the dongle. Close the GUI, including a window left open in the background, before connecting.

## 6. Run the collector

From the repository root:

```powershell
python -m scripts.acquisition.main
```

Choose or add an anonymous ID such as `S01`. Choose a session role. Study is the headline training size: 4 blocks of 10 FISTS and 10 FEET. Connect, wait until the screen reports 8 EEG channels and 250 Hz, then start. The task is imagery only. Do not physically move the hands or feet.

Debug (1 block) checks the pipeline. It is not a headline session. Synthetic board recordings are marked and are excluded from scores.

## After a recording

The folder is `data\openbci\sessions\<ID>\<date_time>\`.

To list every nonzero marker:

```powershell
python -m scripts.acquisition.verify_recording data\openbci\sessions\S01\<date_time>
```

A study session with the alpha check off should show marker 10 once, marker 1 forty times, marker 2 forty times, and marker 20 once. Marker 1 is FISTS onset. Marker 2 is FEET onset. If a class marker is missing, `session_metadata.json` has `"marker_mismatch": true` and that folder is not used to fit a model.

## Train and test

Fit only after a completed train session:

```powershell
python -m scripts.training.train_subject_specific --participant S01
python -m scripts.evaluation.evaluate_model --participant S01
```

With no participant ID, evaluation prints a table of people and does not pool them. A personal accuracy is reported only when a later-day held-out session exists. See `docs/experiment_protocol.md` and `docs/demo_protocol.md`.
