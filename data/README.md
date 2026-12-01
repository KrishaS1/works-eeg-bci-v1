# Data

Nothing in this folder except this file is committed.

## PhysioNet EEGMMIDB

The notebooks download it through MNE. To fetch the runs used by the two research scripts (subjects 1 to 30, runs 6, 10, 14), from the repository root:

```powershell
python -c "from mne.datasets import eegbci; [eegbci.load_data(s, [6, 10, 14], path='data', update_path=False) for s in range(1, 31)]"
```

Then:

```powershell
python scripts/load_and_preprocess_eeg.py
```

`scripts/load_and_preprocess_eeg.py` reads `data/MNE-eegbci-data/files/eegmmidb/1.0.0`. Set `EEG_DATA_ROOT` to use a copy somewhere else.

## S01 Cyton recordings

Download from the [S01 EEG data release](https://github.com/KrishaS1/works-eeg-bci-v1/releases/tag/data-v1).

| Item | Value |
|---|---|
| File | [`S01_eeg_data.zip`](https://github.com/KrishaS1/works-eeg-bci-v1/releases/download/data-v1/S01_eeg_data.zip) (397 MB) |
| SHA-256 | `58eb0716b1165ffd189ba3b4a0f7e8bf1388b42d2b480a618e525eb82781e0d7` |

Check the download before unzipping. The printed value must match the one above (letter case does not matter). On Windows:

```powershell
Get-FileHash S01_eeg_data.zip -Algorithm SHA256
```

On macOS or Linux, run `shasum -a 256 S01_eeg_data.zip`.

Unzip it into the **repository root**. It creates:

| Path | Contents |
|---|---|
| `data/openbci/sessions/S01/` | Recording sessions |
| `data/openbci/archive/` | Earlier pilots and replaced models |
| `data/openbci/demo_logs/S01/` | Live demo decisions |
| `data/openbci/S01_session_index.md` | What each recording is |
| `models/subject_specific/S01/` | The locked models used for scoring |

The participant is identified only as `S01`. The `.joblib` model files are Python pickles: load them only from the official download, after checking the checksum.
