# PhysioNet notebooks

**`11_eeg_classical_vs_quantum_reusable.ipynb` is the final version.** Its saved outputs are included.

| Notebook | Stage |
|---|---|
| `01_exploration` | First look at the data |
| `02_pipeline` | First classification pipeline |
| `03_pipeline_tuned` | Tuning and subject selection |
| `04_clean_pipeline` | Cleaned model comparison across subjects |
| `05_cyton_8ch16ch_pipeline` | Restricted to 8 and 16 channels, first quantum kernel |
| `06_cyton_8ch16ch_pipeline_with_tuning` | Tuned comparison |
| `07_cyton_8ch16ch_pipeline_with_tuning` | Quantum-kernel diagnostics, including projected quantum kernels |
| `11_eeg_classical_vs_quantum_reusable` | **Final.** Reusable, checkpointed comparison |

## Running

Install `requirements-notebooks.txt`, then start Jupyter from the repository root. MNE downloads the data into `data/` on first use (see `data/README.md`); if it asks whether to save that folder as the default dataset path, either answer works. Tables are written to `results/`.

Notebooks 01 to 07 are historical. Their outputs are cleared, some cells expect model files made by earlier cells or earlier runs that are not shipped, and they were not re-run for this release.

Notebook 11 resumes from the checkpoint files in `results/` (for example `trial_level_pqk_vs_classical.json`). Delete a checkpoint to recompute it. Quantum-kernel runs can take many hours.
