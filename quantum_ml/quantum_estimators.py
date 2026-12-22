"""Picklable simulated-quantum estimators compatible with model_wrapper.ScoredModel.

All quantum circuits use Qiskit's ZZFeatureMap and RealAmplitudes executed on local CPU
statevector simulation (never real QPU hardware).
"""
import warnings

import numpy as np
from qiskit import transpile
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit.quantum_info import Operator, Statevector
from qiskit_machine_learning.kernels import FidelityStatevectorKernel
from scipy.optimize import minimize
from sklearn.base import BaseEstimator
from sklearn.svm import SVC, OneClassSVM

warnings.filterwarnings(
    "ignore",
    message=".*probability.*deprecated.*",
    category=FutureWarning,
)


def build_feature_map(n_qubits: int, reps: int, entanglement: str = "linear"):
    raw_fm = ZZFeatureMap(feature_dimension=n_qubits, reps=reps, entanglement=entanglement)
    fm_params = list(raw_fm.parameters)
    fm_circ = transpile(raw_fm, basis_gates=["h", "p", "rz", "rzz", "cx"], optimization_level=1)
    return raw_fm, fm_circ, fm_params


def encode_states(fm_circ, fm_params: list, X: np.ndarray, angle_scale: float) -> np.ndarray:
    """Encode scaled samples X into exact quantum statevectors |phi(angle_scale * x)>."""
    X_enc = np.asarray(X, dtype="float64") * float(angle_scale)
    states = np.empty((len(X_enc), 1 << fm_circ.num_qubits), dtype="complex128")
    for idx, row in enumerate(X_enc):
        bound = fm_circ.assign_parameters(dict(zip(fm_params, row)), inplace=False)
        states[idx] = Statevector.from_instruction(bound).data
    return states


class QSVCWrapper(BaseEstimator):
    """Quantum Support Vector Classifier using ZZFeatureMap fidelity kernel."""

    def __init__(self, C: float = 1.0, fm_reps: int = 2, angle_scale: float = 0.25,
                 entanglement: str = "linear", seed: int = 0):
        self.C = C
        self.fm_reps = fm_reps
        self.angle_scale = angle_scale
        self.entanglement = entanglement
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray, precomputed_states: np.ndarray | None = None):
        n_qubits = X.shape[1]
        raw_fm, fm_circ, fm_params = build_feature_map(n_qubits, self.fm_reps, self.entanglement)
        self._fm_circ = fm_circ
        self._fm_params = fm_params
        self.train_states_ = (
            precomputed_states
            if precomputed_states is not None
            else encode_states(fm_circ, fm_params, X, self.angle_scale)
        )

        K_train = np.abs(self.train_states_ @ self.train_states_.conj().T) ** 2

        if len(X) >= 5:
            ref_kernel = FidelityStatevectorKernel(feature_map=raw_fm)
            K_ref = ref_kernel.evaluate(np.asarray(X[:5], dtype="float64") * float(self.angle_scale))
            assert np.allclose(K_train[:5, :5], K_ref, atol=1e-9), (
                "Statevector fidelity kernel mismatch against FidelityStatevectorKernel"
            )

        self.svc_ = SVC(
            kernel="precomputed",
            C=self.C,
            class_weight="balanced",
            probability=True,
            random_state=self.seed,
        )
        self.svc_.fit(K_train, y)
        self.n_support_vectors_ = int(len(self.svc_.support_))
        self.classes_ = self.svc_.classes_
        return self

    def predict_proba(self, X: np.ndarray, precomputed_states: np.ndarray | None = None) -> np.ndarray:
        test_states = (
            precomputed_states
            if precomputed_states is not None
            else encode_states(self._fm_circ, self._fm_params, X, self.angle_scale)
        )
        K_test = np.abs(test_states @ self.train_states_.conj().T) ** 2
        return self.svc_.predict_proba(K_test)


class QSVDDWrapper(BaseEstimator):
    """Quantum One-Class SVDD / One-Class SVM in ZZFeatureMap fidelity space.
    Trained STRICTLY on legitimate (y == 0) transactions; never sees fraud labels during fit.
    """

    def __init__(self, nu: float = 0.05, fm_reps: int = 2, angle_scale: float = 0.25,
                 entanglement: str = "linear", seed: int = 0):
        self.nu = nu
        self.fm_reps = fm_reps
        self.angle_scale = angle_scale
        self.entanglement = entanglement
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray | None = None,
            precomputed_states: np.ndarray | None = None):
        X_arr = np.asarray(X, dtype="float64")
        legit_mask = (np.asarray(y) == 0) if y is not None else np.ones(len(X_arr), dtype=bool)
        X_legit = X_arr[legit_mask]

        n_qubits = X_legit.shape[1]
        _, fm_circ, fm_params = build_feature_map(n_qubits, self.fm_reps, self.entanglement)
        self._fm_circ = fm_circ
        self._fm_params = fm_params
        self.train_states_ = (
            precomputed_states[legit_mask]
            if precomputed_states is not None
            else encode_states(fm_circ, fm_params, X_legit, self.angle_scale)
        )

        K_legit = np.abs(self.train_states_ @ self.train_states_.conj().T) ** 2
        self.ocsvm_ = OneClassSVM(kernel="precomputed", nu=self.nu)
        self.ocsvm_.fit(K_legit)
        self.n_support_vectors_ = int(len(self.ocsvm_.support_))
        return self

    def score_samples(self, X: np.ndarray, precomputed_states: np.ndarray | None = None) -> np.ndarray:
        """Higher = more normal (consistent with sklearn IsolationForest/OneClassSVM)."""
        test_states = (
            precomputed_states
            if precomputed_states is not None
            else encode_states(self._fm_circ, self._fm_params, X, self.angle_scale)
        )
        K_test = np.abs(test_states @ self.train_states_.conj().T) ** 2
        return self.ocsvm_.decision_function(K_test)


class VQCWrapper(BaseEstimator):
    """Variational Quantum Classifier (ZZFeatureMap + RealAmplitudes + local_q0 or parity readout)."""

    def __init__(self, fm_reps: int = 1, ansatz_reps: int = 2, angle_scale: float = 0.25,
                 readout: str = "local_q0", maxiter: int = 120, n_starts: int = 1,
                 entanglement: str = "linear", seed: int = 0):
        self.fm_reps = fm_reps
        self.ansatz_reps = ansatz_reps
        self.angle_scale = angle_scale
        self.readout = readout
        self.maxiter = maxiter
        self.n_starts = n_starts
        self.entanglement = entanglement
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray, precomputed_states: np.ndarray | None = None):
        y_arr = np.asarray(y, dtype=int)
        n_qubits = X.shape[1]

        _, fm_circ, fm_params = build_feature_map(n_qubits, self.fm_reps, self.entanglement)
        raw_ansatz = RealAmplitudes(num_qubits=n_qubits, reps=self.ansatz_reps,
                                    entanglement=self.entanglement)
        ansatz_params = list(raw_ansatz.parameters)
        ansatz_circ = transpile(raw_ansatz, basis_gates=["ry", "cx"], optimization_level=1)

        self._fm_circ = fm_circ
        self._fm_params = fm_params
        self._ansatz_circ = ansatz_circ
        self._ansatz_params = ansatz_params

        phi_train = (
            precomputed_states
            if precomputed_states is not None
            else encode_states(fm_circ, fm_params, X, self.angle_scale)
        )
        if self.readout == "parity":
            mask = np.array([bin(b).count("1") % 2 == 1 for b in range(1 << n_qubits)], dtype=bool)
        elif self.readout == "local_q0":
            mask = np.array([(b & 1) == 1 for b in range(1 << n_qubits)], dtype=bool)
        else:
            raise ValueError(f"Unknown readout '{self.readout}'")
        self._readout_mask = mask

        pos = max(int((y_arr == 1).sum()), 1)
        neg = max(int((y_arr == 0).sum()), 1)
        w_pos = len(y_arr) / (2.0 * pos)
        w_neg = len(y_arr) / (2.0 * neg)
        sample_w = np.where(y_arr == 1, w_pos, w_neg)

        def loss_fn(theta: np.ndarray) -> float:
            bound_a = ansatz_circ.assign_parameters(dict(zip(ansatz_params, theta)), inplace=False)
            U_theta = Operator(bound_a).data
            probs = np.abs(phi_train @ U_theta.T) ** 2
            p1 = np.clip(probs[:, mask].sum(axis=1), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(sample_w * (y_arr * np.log(p1) + (1 - y_arr) * np.log(1.0 - p1))))

        rng = np.random.default_rng(self.seed)
        best_loss = float("inf")
        best_weights = None
        for _ in range(self.n_starts):
            init_theta = rng.uniform(-np.pi, np.pi, size=len(ansatz_params))
            opt = minimize(loss_fn, init_theta, method="COBYLA", options={"maxiter": self.maxiter})
            if float(opt.fun) < best_loss:
                best_loss = float(opt.fun)
                best_weights = np.asarray(opt.x, dtype="float64")

        self.weights_ = best_weights
        self.bound_ansatz_ = ansatz_circ.assign_parameters(
            dict(zip(ansatz_params, self.weights_)), inplace=False
        )
        self._u_best_ = Operator(self.bound_ansatz_).data
        self.classes_ = np.array([0, 1], dtype=int)

        direct_p = self.predict_proba(X[:3])[:, 1]
        batch_p = (np.abs(phi_train[:3] @ self._u_best_.T) ** 2)[:, mask].sum(axis=1)
        assert np.allclose(direct_p, batch_p, atol=1e-9), "VQC batch vs direct circuit mismatch"
        return self
    def _get_readout_mask(self) -> np.ndarray:
        if hasattr(self, "_readout_mask"):
            return self._readout_mask
        if hasattr(self, "_odd_mask"):
            self._readout_mask = self._odd_mask
            return self._readout_mask
        n_qubits = self._fm_circ.num_qubits
        mode = getattr(self, "readout", "parity")
        if mode == "local_q0":
            self._readout_mask = np.array([(b & 1) == 1 for b in range(1 << n_qubits)], dtype=bool)
        else:
            self._readout_mask = np.array([bin(b).count("1") % 2 == 1 for b in range(1 << n_qubits)], dtype=bool)
        return self._readout_mask

    def predict_proba(self, X: np.ndarray, precomputed_states: np.ndarray | None = None) -> np.ndarray:
        mask = self._get_readout_mask()
        if precomputed_states is not None:
            probs = np.abs(precomputed_states @ self._u_best_.T) ** 2
            p1 = np.clip(probs[:, mask].sum(axis=1), 0.0, 1.0)
            return np.column_stack([1.0 - p1, p1])

        X_enc = np.asarray(X, dtype="float64") * float(self.angle_scale)
        p1 = np.empty(len(X_enc), dtype="float64")
        for idx, row in enumerate(X_enc):
            bound_fm = self._fm_circ.assign_parameters(dict(zip(self._fm_params, row)), inplace=False)
            sv = Statevector.from_instruction(bound_fm).evolve(self.bound_ansatz_)
            probs = sv.probabilities()
            p1[idx] = float(probs[mask].sum())
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])
    
   