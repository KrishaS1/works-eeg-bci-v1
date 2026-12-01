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

**Not published yet.** The download link and checksum will be listed here.

| Item | Value |
|---|---|
| File | `S01_eeg_data.zip` |
| Link | to be added |
| SHA-256 | to be added |

Unzip it into the **repository root**. It creates:

| Path | Contents |
|---|---|
| `data/openbci/sessions/S01/` | Recording sessions |
| `data/openbci/archive/` | Earlier pilots and replaced models |
| `data/openbci/demo_logs/S01/` | Live demo decisions |
| `data/openbci/S01_session_index.md` | What each recording is |
| `models/subject_specific/S01/` | The locked models used for scoring |

The participant is identified only as `S01`. The `.joblib` model files are Python pickles: load them only from the official download, after checking the checksum.
