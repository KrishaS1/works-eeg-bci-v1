import os
import numpy as np
import mne
from mne import Epochs
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("Libraries imported successfully.")

# CONFIG
# Repository data folder by default. Set EEG_DATA_ROOT to use another copy.
DATA_ROOT = os.environ.get("EEG_DATA_ROOT") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "MNE-eegbci-data", "files", "eegmmidb", "1.0.0",
)

# LOAD + PREPROCESS
def load_and_preprocess(subjects=range(1, 11)):
    X_list = []
    y_list = []
    group_list = []
    
    print(f"Loading data for {len(subjects)} subjects...")
    
    for subject in subjects:
        try:
            subject_dir = os.path.join(DATA_ROOT, f"S{subject:03d}")
            if not os.path.exists(subject_dir):
                continue
                
            runs = []
            for run_num in [6, 10, 14]:
                edf_file = os.path.join(subject_dir, f"S{subject:03d}R{run_num:02d}.edf")
                if os.path.exists(edf_file):
                    raw = mne.io.read_raw_edf(edf_file, preload=True, verbose=False)
                    raw.pick("eeg")
                    runs.append(raw)
            
            if not runs:
                continue
                
            raw = mne.concatenate_raws(runs)
            events, event_id = mne.events_from_annotations(raw)
            epochs = Epochs(raw, events, event_id={'T1': 1, 'T2': 2},
                           tmin=-1, tmax=4, baseline=None, preload=True, verbose=False)
            
            data = epochs.get_data()
            labels = epochs.events[:, -1] - 1
            
            X_list.append(data)
            y_list.append(labels)
            group_list.extend([subject] * len(labels))
            
            print(f"  Subject {subject:03d}: {data.shape[0]} trials")
            
        except Exception as e:
            print(f"  Subject {subject:03d} skipped: {e}")
            continue
    
    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    groups = np.array(group_list)
    
    print(f"Raw data shape: {X.shape} | Classes: {np.bincount(y)}")
    
    # ROBUST EUCLIDEAN ALIGNMENT
    print("Applying Euclidean Alignment...")
    
    n_trials, n_chans, n_times = X.shape
    covs = np.zeros((n_trials, n_chans, n_chans))
    
    for i in range(n_trials):
        cov = np.cov(X[i]) + np.eye(n_chans) * 1e-6
        covs[i] = cov
    
    mean_cov = np.mean(covs, axis=0)
    
    eigvals, eigvecs = np.linalg.eigh(mean_cov)
    eigvals = np.clip(eigvals, 1e-8, None)
    sqrt_mean_cov_inv = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    
    X_ea = np.zeros_like(X)
    for i in range(n_trials):
        X_ea[i] = sqrt_mean_cov_inv @ X[i]
    
    # Flatten features
    X_features = X_ea.reshape(n_trials, -1)
    
    scaler = StandardScaler()
    X_features = scaler.fit_transform(X_features)
    
    print(f"Preprocessed features shape: {X_features.shape}")
    return X_features, y, groups

# Test run
if __name__ == "__main__":
    X, y, groups = load_and_preprocess(subjects=range(1, 11))