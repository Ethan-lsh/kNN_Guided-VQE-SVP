import math
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

import config as cfg
from encoding import bits_per_coefficient, bitstring_to_values


def bitstring_energy_full(bitstring, basis, bound=None):
    if bound is None:
        bound = cfg.COEFF_BOUND
    rank = basis.shape[0]
    x, valid = bitstring_to_values(bitstring, rank, bound)

    if not valid:
        return cfg.INVALID_PENALTY, x, None, False, False

    is_zero = np.all(x == 0)

    if is_zero:
        return cfg.ZERO_PENALTY, x, np.zeros(basis.shape[1], dtype=np.int64), True, True

    v = x @ basis
    e = float(np.dot(v, v))

    return e, x, v, True, False

# 기존 List 타입에서 Numpy Array로 변경
# 메모리 사용량 최적화 및 계산 속도 향상 기대
def build_energy_table_full(basis, bound=None):
    if bound is None:
        bound = cfg.COEFF_BOUND
    rank = basis.shape[0]
    ambient_dim = basis.shape[1]
    n_qubits = rank * bits_per_coefficient(bound)
    n_states = 2 ** n_qubits

    bitstrings = [''] * n_states
    energies = np.empty(n_states, dtype=np.float64)
    valids = np.zeros(n_states, dtype=bool)
    is_zeros = np.zeros(n_states, dtype=bool)
    xs = np.zeros((n_states, rank), dtype=np.int64)
    vs = np.zeros((n_states, ambient_dim), dtype=np.int64)
    norms = np.full(n_states, np.nan, dtype=np.float64)

    fmt = f'0{n_qubits}b'
    for z in range(n_states):
        bs = format(z, fmt)
        e, x, v, valid, is_zero = bitstring_energy_full(bs, basis, bound)

        bitstrings[z] = bs
        energies[z] = e
        valids[z] = valid
        is_zeros[z] = is_zero
        xs[z] = x

        if v is not None:
            vs[z] = v
            if e < cfg.ZERO_PENALTY:
                norms[z] = math.sqrt(e)

    data = {
        "bitstring": bitstrings,
        "energy": energies,
        "valid": valids,
        "is_zero": is_zeros,
    }
    for i in range(rank):
        data[f"x{i}"] = xs[:, i]
    for j in range(ambient_dim):
        data[f"v{j}"] = vs[:, j]
    data["norm"] = norms

    return pd.DataFrame(data)


def exact_best_from_energy_df(energy_df):
    valid_nonzero = energy_df[(energy_df["valid"]) & (~energy_df["is_zero"])].copy()
    valid_nonzero = valid_nonzero.sort_values("energy").reset_index(drop=True)

    exact_energy = float(valid_nonzero.iloc[0]["energy"])
    exact_bitstrings = valid_nonzero[
        np.isclose(valid_nonzero["energy"], exact_energy, rtol=cfg.ENERGY_RTOL, atol=cfg.ENERGY_RTOL)
    ]["bitstring"].tolist()

    return exact_energy, exact_bitstrings, valid_nonzero


def prepare_basis_state(qc, bitstring):
    for q, bit in enumerate(bitstring[::-1]):
        if bit == "1":
            qc.x(q)


def num_parameters(n_qubits, reps=cfg.REPS):
    return 2 * n_qubits * (reps + 1)


def build_ansatz(theta, n_qubits, reps=cfg.REPS, initial_bitstring=None):
    qc = QuantumCircuit(n_qubits)

    if initial_bitstring is not None:
        if len(initial_bitstring) != n_qubits:
            raise ValueError("initial_bitstring length must match n_qubits.")

        prepare_basis_state(qc, initial_bitstring)

    p = 0

    for _ in range(reps):
        for q in range(n_qubits):
            qc.ry(theta[p], q)
            p += 1
            qc.rz(theta[p], q)
            p += 1

        for q in range(n_qubits - 1):
            qc.cx(q, q + 1)

        if n_qubits > 2:
            qc.cx(n_qubits - 1, 0)

    for q in range(n_qubits):
        qc.ry(theta[p], q)
        p += 1
        qc.rz(theta[p], q)
        p += 1

    return qc


def run_vqe_from_energy_df(
    energy_df,
    method_label,
    n_qubits,
    seed,
    initial_bitstring=None,
    reference_energy=None,
    reference_bitstrings=None,
):
    energy_lookup = {
        row["bitstring"]: float(row["energy"])
        for _, row in energy_df.iterrows()
    }

    valid_lookup = {
        row["bitstring"]: bool(row["valid"])
        for _, row in energy_df.iterrows()
    }

    zero_lookup = {
        row["bitstring"]: bool(row["is_zero"])
        for _, row in energy_df.iterrows()
    }

    if reference_energy is None or reference_bitstrings is None:
        reference_energy, reference_bitstrings, _ = exact_best_from_energy_df(energy_df)

    n_params = num_parameters(n_qubits, cfg.REPS)

    def prob_dist(theta):
        qc = build_ansatz(
            theta,
            n_qubits,
            cfg.REPS,
            initial_bitstring=initial_bitstring,
        )
        sv = Statevector.from_instruction(qc)
        return sv.probabilities_dict()

    def cvar_cost(probs):
        items = []

        for bs, p in probs.items():
            if valid_lookup[bs] and not zero_lookup[bs]:
                items.append((energy_lookup[bs], p))

        total_nonzero_prob = sum(p for _, p in items)

        if total_nonzero_prob <= 1e-15:
            return cfg.ZERO_PENALTY

        items.sort(key=lambda x: x[0])
        target = cfg.CVAR_ALPHA * total_nonzero_prob

        acc_p = 0.0
        acc_e = 0.0

        for e, p in items:
            take = min(p, target - acc_p)

            if take <= 0:
                break

            acc_p += take
            acc_e += take * e

            if acc_p >= target - 1e-15:
                break

        if acc_p <= 1e-15:
            return cfg.ZERO_PENALTY

        return float(acc_e / acc_p)

    def cost(theta):
        probs = prob_dist(theta)

        if cfg.USE_CVAR:
            return cvar_cost(probs)

        return float(sum(p * energy_lookup[bs] for bs, p in probs.items()))

    rng = np.random.default_rng(seed)
    theta0 = rng.uniform(0, 2 * np.pi, size=n_params)

    initial_cost = cost(theta0)
    history = []

    def callback(theta):
        history.append(cost(theta))

    t0 = time.perf_counter()

    result = minimize(
        cost,
        theta0,
        method=cfg.OPTIMIZER_METHOD,
        options={"maxiter": cfg.MAXITER, "rhobeg": 0.5},
        callback=callback,
    )

    elapsed = time.perf_counter() - t0

    final_probs = prob_dist(result.x)

    best_valid_bitstring = None
    best_valid_energy = np.inf
    best_valid_prob = 0.0

    for bs, prob in final_probs.items():
        if not valid_lookup[bs] or zero_lookup[bs]:
            continue

        e = energy_lookup[bs]

        if e < best_valid_energy:
            best_valid_energy = e
            best_valid_bitstring = bs
            best_valid_prob = prob

    exact_overlap = float(sum(final_probs.get(bs, 0.0) for bs in reference_bitstrings))

    row = {
        "method": method_label,
        "initial_bitstring": initial_bitstring if initial_bitstring is not None else "zero_state",
        "initial_cost": float(initial_cost),
        "final_cost": float(result.fun),
        "best_bitstring": best_valid_bitstring,
        "best_energy": float(best_valid_energy),
        "best_probability": float(best_valid_prob),
        "reference_energy": float(reference_energy),
        "approx_ratio": float(best_valid_energy / reference_energy),
        "exact_overlap": exact_overlap,
        "success_exact_energy": int(np.isclose(best_valid_energy, reference_energy, rtol=cfg.ENERGY_RTOL, atol=cfg.ENERGY_RTOL)),
        "iterations": len(history),
        "elapsed_sec": float(elapsed),
        "optimizer_success": bool(result.success),
        "optimizer_message": str(result.message),
    }

    return row, history, result
