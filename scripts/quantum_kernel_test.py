import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.decomposition import PCA
import warnings
import datetime
import pandas as pd

warnings.filterwarnings('ignore')

def timestamp():
    return datetime.datetime.now().strftime("%H:%M:%S")

print(f"[{timestamp()}] Libraries imported successfully.")

# Load preprocessing function
from load_and_preprocess_eeg import load_and_preprocess

print(f"[{timestamp()}] Loading data (more subjects)...")
X_features, y, groups = load_and_preprocess(subjects=range(1, 31))   # Increased subjects

print(f"[{timestamp()}] Original feature shape: {X_features.shape}")

print(f"[{timestamp()}] Applying PCA...")
pca = PCA(n_components=8)      # Improved number of components
X_pca = pca.fit_transform(X_features)

print(f"[{timestamp()}] Reduced shape: {X_pca.shape}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.3, random_state=42, stratify=y
)

print(f"[{timestamp()}] Train: {X_train.shape} | Test: {X_test.shape}")

# ===================== CLASSICAL =====================
print(f"[{timestamp()}] Training Classical RBF SVM...")
from sklearn.svm import SVC
classical_svm = SVC(kernel='rbf', C=1.0, random_state=42)
classical_svm.fit(X_train, y_train)
acc_class = accuracy_score(y_test, classical_svm.predict(X_test))
print(f"[{timestamp()}] Classical Accuracy: {acc_class:.4f}")

# ===================== QUANTUM =====================
print(f"[{timestamp()}] Setting up Quantum Kernel...")
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC

feature_map = ZZFeatureMap(feature_dimension=8, reps=1, entanglement='linear')
quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)

print(f"[{timestamp()}] Training Quantum SVC...")
qsvc = QSVC(quantum_kernel=quantum_kernel)
qsvc.fit(X_train, y_train)

acc_q = accuracy_score(y_test, qsvc.predict(X_test))
print(f"[{timestamp()}] Quantum Kernel Accuracy: {acc_q:.4f}")

# ===================== SAVE RESULTS =====================
print(f"[{timestamp()}] Saving results...")

results = {
    'Model': ['Classical RBF SVM', 'Quantum Kernel QSVC'],
    'Accuracy': [acc_class, acc_q],
    'Subjects': [len(np.unique(groups)), len(np.unique(groups))],
    'PCA_Components': [8, 8],
    'Date': [datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")] * 2
}

df = pd.DataFrame(results)
timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"results/eeg_quantum_comparison_{timestamp_str}.csv"

os.makedirs("results", exist_ok=True)
df.to_csv(filename, index=False)

print(f"[{timestamp()}] Results saved to: {filename}")
print("\nFinal Results:")
print(df)