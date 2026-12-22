"""Leakage-free mRMR QUBO construction, exact solver, and Ising Hamiltonian conversion."""
import numpy as np
from qiskit.quantum_info import SparsePauliOp, Statevector
from sklearn.feature_selection import mutual_info_classif


def compute_feature_stats(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    seed: int = 42,
) -> dict:
    """Compute feature relevance (Mutual Information) and pairwise redundancy (|Pearson r|)
    strictly on the TRAINING split. Never pass validation or test data here."""
    mi = mutual_info_classif(X_train, y_train, random_state=seed)
    max_mi = float(np.max(mi))
    relevance = mi / max_mi if max_mi > 0.0 else np.zeros_like(mi)

    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.abs(np.corrcoef(X_train, rowvar=False))
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)

    return {
        "feature_names": list(feature_names),
        "raw_mi": mi.astype("float64"),
        "relevance": relevance.astype("float64"),
        "redundancy": corr.astype("float64"),
    }


def build_qubo(
    relevance: np.ndarray,
    redundancy: np.ndarray,
    k: int,
    alpha: float = 1.0,
    beta: float = 0.5,
    penalty: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Build upper-triangular QUBO matrix Q for mRMR feature selection with cardinality k.

    Objective:
        E(x) = -alpha * sum_i r_i x_i + beta * sum_{i<j} R_{ij} x_i x_j + lambda * (sum_i x_i - k)^2

    Mathematical penalty bound:
        Removing a feature from k to k-1 saves at most beta*(k-1) redundancy, and adding a
        feature from k to k+1 gains at most alpha relevance. Setting lambda > max(alpha, beta*(k-1))
        guarantees every global minimum satisfies sum(x) == k.
    """
    n = len(relevance)
    if not (1 <= k <= n):
        raise ValueError(f"Cardinality k={k} must satisfy 1 <= k <= n ({n}).")

    if penalty is None:
        penalty = 1.5 * max(alpha, beta * max(k - 1, 1)) + 0.5

    Q = np.zeros((n, n), dtype="float64")
    for i in range(n):
        Q[i, i] = -alpha * float(relevance[i]) + penalty * (1.0 - 2.0 * k)
        for j in range(i + 1, n):
            Q[i, j] = beta * float(redundancy[i, j]) + 2.0 * penalty

    constant_offset = float(penalty * (k ** 2))
    return Q, constant_offset, float(penalty)


def evaluate_qubo(Q: np.ndarray, x: np.ndarray, constant_offset: float = 0.0) -> float:
    """Evaluate E(x) = x^T Q x + constant_offset for binary vector x in {0, 1}^n."""
    x_vec = np.asarray(x, dtype="float64")
    return float(x_vec @ Q @ x_vec + constant_offset)


def exact_qubo_solve(
    Q: np.ndarray,
    constant_offset: float,
    k: int,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Exhaustive enumeration over all 2^n bitstrings (fast for n <= 18).
    Returns (best_feasible_x, best_feasible_energy, best_unconstrained_x, best_unconstrained_energy)."""
    n = Q.shape[0]
    if n > 20:
        raise ValueError(f"Exact brute-force enumeration disabled for n={n} > 20.")

    ints = np.arange(1 << n, dtype=np.uint32)
    bits = ((ints[:, None] >> np.arange(n, dtype=np.uint32)) & 1).astype("float64")
    energies = np.sum((bits @ Q) * bits, axis=1) + constant_offset

    best_unc_idx = int(np.argmin(energies))
    best_unc_x = bits[best_unc_idx].astype(int)
    best_unc_e = float(energies[best_unc_idx])

    feasible_mask = bits.sum(axis=1) == k
    feasible_indices = np.where(feasible_mask)[0]
    best_feas_local = int(np.argmin(energies[feasible_indices]))
    best_feas_idx = int(feasible_indices[best_feas_local])
    return (
        bits[best_feas_idx].astype(int),
        float(energies[best_feas_idx]),
        best_unc_x,
        best_unc_e,
    )


def qubo_to_ising(Q: np.ndarray, constant_offset: float = 0.0) -> tuple[SparsePauliOp, float]:
    """Convert upper-triangular QUBO matrix Q into Qiskit Ising SparsePauliOp + offset.

    Mapping: x_i = (1 - Z_i) / 2, where Qiskit places qubit 0 at the RIGHTMOST string index.
    """
    n = Q.shape[0]
    Q_off = Q + Q.T
    np.fill_diagonal(Q_off, 0.0)

    ising_offset = (
        constant_offset
        + 0.5 * float(np.trace(Q))
        + 0.25 * float(np.sum(np.triu(Q, k=1)))
    )

    terms: list[tuple[str, float]] = []
    for i in range(n):
        h_i = -0.5 * float(Q[i, i]) - 0.25 * float(np.sum(Q_off[i, :]))
        if abs(h_i) > 1e-12:
            label = "I" * (n - 1 - i) + "Z" + "I" * i
            terms.append((label, h_i))

    for i in range(n):
        for j in range(i + 1, n):
            j_ij = 0.25 * float(Q[i, j])
            if abs(j_ij) > 1e-12:
                label = "I" * (n - 1 - j) + "Z" + "I" * (j - i - 1) + "Z" + "I" * i
                terms.append((label, j_ij))

    if not terms:
        terms.append(("I" * n, 0.0))

    h_op = SparsePauliOp.from_list(terms).simplify()
    return h_op, float(ising_offset)


def _eval_ising_bitstring(h_op: SparsePauliOp, x: np.ndarray, ising_offset: float) -> float:
    """Direct O(n * n_terms) eigenvalue check for bitstring x in {0, 1}^n."""
    n = len(x)
    z = 1.0 - 2.0 * np.asarray(x, dtype="float64")
    total = ising_offset
    for pauli_str, coeff in h_op.to_list():
        val = 1.0
        for i in range(n):
            if pauli_str[n - 1 - i] == "Z":
                val *= z[i]
        total += float(np.real(coeff)) * val
    return float(total)


def verify_qubo_ising_equivalence(
    Q: np.ndarray,
    constant_offset: float,
    h_op: SparsePauliOp,
    ising_offset: float,
    seed: int = 42,
) -> None:
    """Assert that QUBO and Ising energies agree across test bitstrings (catches endianness bugs)."""
    n = Q.shape[0]
    rng = np.random.default_rng(seed)
    test_vectors = [np.zeros(n, dtype=int), np.ones(n, dtype=int)]
    for _ in range(6):
        test_vectors.append(rng.integers(0, 2, size=n))

    for x in test_vectors:
        e_qubo = evaluate_qubo(Q, x, constant_offset)
        e_ising = _eval_ising_bitstring(h_op, x, ising_offset)
        if n <= 12:
            label = "".join(str(int(b)) for b in x[::-1])
            sv_ev = float(np.real(Statevector.from_label(label).expectation_value(h_op))) + ising_offset
            assert abs(e_qubo - sv_ev) < 1e-8, f"Statevector mismatch: {e_qubo} vs {sv_ev}"
        assert abs(e_qubo - e_ising) < 1e-8, f"Ising mismatch: {e_qubo} vs {e_ising}"