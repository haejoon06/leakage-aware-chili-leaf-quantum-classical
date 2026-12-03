from __future__ import annotations

import math
import time

import numpy as np
import pennylane as qml
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC
from torch import nn


def angle_scale(x: np.ndarray) -> np.ndarray:
    """Map train-standardized/PCA features to stable rotation angles."""
    return np.pi * np.tanh(np.asarray(x, dtype=np.float64) / 2.0)


def quantum_states(x: np.ndarray, qubits: int, depth: int = 2) -> np.ndarray:
    """Deterministic angle-encoded entangled statevectors for a fidelity kernel."""
    device = qml.device("default.qubit", wires=qubits)

    @qml.qnode(device)
    def circuit(row):
        for wire in range(qubits):
            qml.Hadamard(wires=wire)
        for layer in range(depth):
            for wire in range(qubits):
                qml.RY(row[wire], wires=wire)
                qml.RZ((layer + 1) * row[(wire + layer) % qubits] / depth, wires=wire)
            for wire in range(qubits):
                qml.CZ(wires=[wire, (wire + 1) % qubits])
        return qml.state()

    return np.asarray([circuit(row) for row in angle_scale(x)], dtype=np.complex128)


class QSVCClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, qubits=6, depth=2, C=1.0):
        self.qubits = qubits; self.depth = depth; self.C = C

    def fit(self, x, y):
        self.classes_ = np.unique(y)
        self.train_states_ = quantum_states(x, self.qubits, self.depth)
        kernel = np.abs(self.train_states_ @ self.train_states_.conj().T) ** 2
        self.model_ = SVC(C=self.C, kernel="precomputed", probability=True, random_state=0)
        self.model_.fit(kernel, y)
        return self

    def predict_proba(self, x):
        states = quantum_states(x, self.qubits, self.depth)
        kernel = np.abs(states @ self.train_states_.conj().T) ** 2
        return self.model_.predict_proba(kernel)

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


class _VQCNet(nn.Module):
    def __init__(self, qubits: int, depth: int, classes: int, reupload: bool = False):
        super().__init__()
        self.qubits = qubits; self.depth = depth; self.reupload = reupload
        self.theta = nn.Parameter(0.05 * torch.randn(depth, qubits, 3, dtype=torch.float64))
        self.head = nn.Linear(qubits, classes, dtype=torch.float64)
        device = qml.device("default.qubit", wires=qubits)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            if not reupload:
                qml.AngleEmbedding(inputs, wires=range(qubits), rotation="Y")
            for layer in range(depth):
                if reupload:
                    # Data re-uploading restores input-dependent rotations at
                    # every variational block and increases expressivity
                    # without adding trainable parameters.
                    qml.AngleEmbedding(inputs, wires=range(qubits), rotation="Y")
                for wire in range(qubits):
                    qml.Rot(*weights[layer, wire], wires=wire)
                for wire in range(qubits):
                    qml.CNOT(wires=[wire, (wire + 1) % qubits])
            return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(qubits))
        self.circuit = circuit

    def forward(self, x):
        values = self.circuit(x, self.theta)
        if isinstance(values, tuple):
            values = torch.stack(values, dim=-1)
        return self.head(values)


class VQCClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, qubits=6, depth=2, epochs=28, learning_rate=0.025, patience=5,
                 seed=0, reupload=False, batch_size=32, label_smoothing=0.0):
        self.qubits = qubits; self.depth = depth; self.epochs = epochs
        self.learning_rate = learning_rate; self.patience = patience; self.seed = seed
        self.reupload = reupload; self.batch_size = batch_size
        self.label_smoothing = label_smoothing

    def fit(self, x, y, x_val=None, y_val=None):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        self.classes_, encoded = np.unique(y, return_inverse=True)
        mapping = {label: index for index, label in enumerate(self.classes_)}
        val_encoded = None if y_val is None else np.asarray([mapping[v] for v in y_val])
        train_x = torch.tensor(angle_scale(x), dtype=torch.float64)
        train_y = torch.tensor(encoded, dtype=torch.long)
        valid_x = train_x if x_val is None else torch.tensor(angle_scale(x_val), dtype=torch.float64)
        valid_y = train_y if val_encoded is None else torch.tensor(val_encoded, dtype=torch.long)
        self.network_ = _VQCNet(self.qubits, self.depth, len(self.classes_), reupload=self.reupload)
        optimizer = torch.optim.Adam(self.network_.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        best, best_state, wait = math.inf, None, 0
        self.history_ = []
        generator = torch.Generator().manual_seed(self.seed)
        for epoch in range(self.epochs):
            self.network_.train()
            order = torch.randperm(len(train_x), generator=generator)
            losses = []
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(
                    self.network_(train_x[batch]), train_y[batch],
                    label_smoothing=self.label_smoothing)
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.network_.parameters(), 1.0); optimizer.step()
                losses.append(float(loss.detach()))
            self.network_.eval()
            with torch.no_grad():
                val_loss = float(nn.functional.cross_entropy(
                    self.network_(valid_x), valid_y,
                    label_smoothing=self.label_smoothing))
            self.history_.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_loss": val_loss})
            if val_loss < best - 1e-5:
                best, wait = val_loss, 0
                best_state = {k: v.detach().clone() for k, v in self.network_.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience: break
        self.network_.load_state_dict(best_state)
        return self

    def predict_proba(self, x):
        self.network_.eval()
        rows = torch.tensor(angle_scale(x), dtype=torch.float64)
        outputs = []
        with torch.no_grad():
            for start in range(0, len(rows), 64):
                outputs.append(torch.softmax(self.network_(rows[start:start + 64]), dim=1).cpu().numpy())
        return np.concatenate(outputs)

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


def circuit_complexity(qubits: int, depth: int) -> dict:
    return {"qubits": qubits, "depth": depth,
            "single_qubit_gates": int(qubits + 3 * qubits * depth),
            "two_qubit_gates": int(qubits * depth),
            "trainable_circuit_parameters": int(3 * qubits * depth)}


def noisy_vqc_probabilities(x, state_dict, qubits, depth, classes, shots=None,
                            depolarizing=0.0, readout=0.0, seed=0):
    """Evaluate trained circuit/head using an explicit mixed-state noise model."""
    qml.capture.disable()
    device = qml.device("default.mixed", wires=qubits, shots=shots, seed=seed)
    weights = state_dict["theta"].detach().cpu().numpy()
    head_weight = state_dict["head.weight"].detach().cpu().numpy()
    head_bias = state_dict["head.bias"].detach().cpu().numpy()

    @qml.qnode(device)
    def circuit(row):
        qml.AngleEmbedding(row, wires=range(qubits), rotation="Y")
        for layer in range(depth):
            for wire in range(qubits):
                qml.Rot(*weights[layer, wire], wires=wire)
            for wire in range(qubits):
                qml.CNOT(wires=[wire, (wire + 1) % qubits])
            if depolarizing:
                for wire in range(qubits): qml.DepolarizingChannel(depolarizing, wires=wire)
        if readout:
            for wire in range(qubits): qml.BitFlip(readout, wires=wire)
        return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(qubits))

    features = np.asarray([circuit(row) for row in angle_scale(x)], dtype=float)
    return torch.softmax(torch.tensor(features @ head_weight.T + head_bias), dim=1).numpy()
