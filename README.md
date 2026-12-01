# EEG motor-imagery BCI: classical vs quantum kernels, and an 8-channel assistive demo

Two separate studies share this repository.

1. **PhysioNet study** (`notebooks/`): classical and quantum kernels compared on the public EEGBCI motor-imagery dataset, across subjects.
2. **OpenBCI Cyton apps** (`scripts/`): a recording app, a subject-specific trainer and evaluator, and an assistive menu controlled from one person's EEG with an 8-channel cap.

The two kinds of score are different experiments. PhysioNet numbers are cross-subject. Cyton numbers belong to one participant (`S01`) and are not pooled.

This is a research project. It is not a medical device.

## PhysioNet study

**Notebook `11_eeg_classical_vs_quantum_reusable.ipynb` is the final version of this study**, including the quantum-kernel comparisons. Notebooks 01 to 07 are kept to show how the work developed. See [notebooks/README.md](notebooks/README.md).

## Repository layout

| Folder | Contents |
|---|---|
| `scripts/acquisition` | Recording app, BrainFlow session, markers, signal-quality report |
| `scripts/preprocessing` | Epochs and Euclidean alignment, shared by training and the live demo |
| `scripts/training`, `scripts/evaluation` | Subject-specific models, locking, later-day scoring |
| `scripts/demo` | Assistive menu |
| `scripts/analysis` | Read-only studies on the S01 recordings |
| `configs` | Montage, cue sets, timing, demo menu |
| `notebooks` | PhysioNet study |
| `results` | Saved tables and score files |
| `docs` | Protocols, setup, usage, figures |
| `hardware/stl` | Printed parts for the headset |
| `tests` | Unit tests and a synthetic-board end-to-end check |

## Install

Requires Python 3.11 or newer (developed on Python 3.14, Windows 11). The recording app and demo use Tk, which the python.org installer includes. On Linux install it from the system packages (for example `python3-tk`), plus PortAudio (`libportaudio2`) for sound and `espeak-ng` for speech.

Windows PowerShell, from the repository root:

```powershell
python -m venv .venv
```

```powershell
.venv/Scripts/Activate.ps1
```

```powershell
python -m pip install --upgrade pip
```

```powershell
python -m pip install -r requirements.txt
```

For the notebooks and quantum experiments:

```powershell
python -m pip install -r requirements-notebooks.txt
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

| File | For |
|---|---|
| `requirements.txt` | Recording app, training, evaluation, demo, tests |
| `requirements-quantum.txt` | The above plus Qiskit |
| `requirements-notebooks.txt` | The above plus Jupyter and plotting |
| `requirements-lock.txt` | Exact versions of a tested environment. Use it if a newer release changes behaviour; saved models are sensitive to the scikit-learn version |

## Check the install (no hardware needed)

```powershell
python -m unittest tests.test_openbci_pipeline tests.test_openbci_protocol tests.test_screening_cue_sets tests.test_hand_arithmetic_task
```

End to end with BrainFlow's synthetic board and a hidden window:

```powershell
python -m unittest tests.test_synthetic_markers
```

The recording app also has a synthetic-board option, so the cue screens can be tried without a headset:

```powershell
python -m scripts.acquisition.main
```

Synthetic recordings are marked and are never scored.

## With an OpenBCI Cyton

Hardware: OpenBCI Cyton with USB dongle, 8 EEG channels at 250 Hz, on a 3D-printed headset.

| CH1 | CH2 | CH3 | CH4 | CH5 | CH6 | CH7 | CH8 |
|---|---|---|---|---|---|---|---|
| C3 | Cz | C4 | P3 | Pz | P4 | O1 | O2 |

This is not the Ultracortex default order. Read [docs/electrode_mapping.md](docs/electrode_mapping.md), then [docs/openbci_setup.md](docs/openbci_setup.md) and [docs/openbci_usage.md](docs/openbci_usage.md). The protocols are in [docs/experiment_protocol.md](docs/experiment_protocol.md) and [docs/demo_protocol.md](docs/demo_protocol.md).

## Score the S01 recordings

The recordings and the locked models are distributed separately from the code. Follow [data/README.md](data/README.md), then:

```powershell
python -m scripts.evaluation.evaluate_model --participant S01
```

```powershell
python -m scripts.evaluation.evaluate_model --participant S01 --task eyes
```

An earlier eyes model is scored from its archived lock:

```powershell
python -m scripts.evaluation.evaluate_model --participant S01 --task eyes --lock-dir data/openbci/archive/2026-11-07_eyes_alpha_lock
```

Evaluation rewrites files under `results/openbci/S01/`. To train a model from your own recordings:

```powershell
python -m scripts.training.train_subject_specific --participant S01 --task eyes
```

A model locked after its test day was recorded is flagged, and its score on that day is not a headline.

## Notes

- `docs/imagery_improvement_plan.md` is the running record of the imagery experiments, including what did not work.
- `configs/foundation.yaml` is a placeholder for testing a pretrained EEG model. No weights are included or downloaded.
- Dataset: [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/). Cite the dataset and PhysioNet as that page asks.

## License

MIT, Copyright (c) 2026 Krisha Sharma. See [LICENSE](LICENSE). The headset files in `hardware/stl/` are OpenBCI Ultracortex parts under GPL v3; see [hardware/README.md](hardware/README.md).
