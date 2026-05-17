import numpy as np
import pandas as pd

from fpylll import IntegerMatrix, LLL

import config as cfg


def generate_qary_basis(d, k=None, q=65537, seed=42, centered=False):
    rng = np.random.default_rng(seed)

    if k is None:
        k = d // 2

    if not (0 < k < d):
        raise ValueError("k must satisfy 0 < k < d.")

    top_left = np.eye(d - k, dtype=np.int64)
    bottom_left = np.zeros((k, d - k), dtype=np.int64)
    bottom_right = q * np.eye(k, dtype=np.int64)

    if centered:
        A_tilde = rng.integers(-q // 2, q // 2 + 1, size=(d - k, k), dtype=np.int64)
    else:
        A_tilde = rng.integers(0, q, size=(d - k, k), dtype=np.int64)

    return np.vstack([
        np.hstack([top_left, A_tilde]),
        np.hstack([bottom_left, bottom_right])
    ])


def pack_LLL(A):
    A = np.asarray(A, dtype=np.int64)
    M = IntegerMatrix.from_matrix(A.tolist())
    LLL.reduction(M)

    return np.array(
        [[M[i, j] for j in range(M.ncols)] for i in range(M.nrows)],
        dtype=np.int64
    )


def choose_qary_k(d, mode="half", fixed=None):
    if fixed is not None:
        k = fixed
    elif mode == "half":
        k = d // 2
    elif mode == "third":
        k = max(1, d // 3)
    else:
        raise ValueError("Unknown K_QARY_MODE.")

    return max(1, min(k, d - 1))


def make_and_save_raw_and_lll_basis(rank, seed):
    d = rank + cfg.D_MARGIN
    k = choose_qary_k(d, cfg.K_QARY_MODE, cfg.K_QARY_FIXED)

    raw_basis = generate_qary_basis(
        d=d,
        k=k,
        q=cfg.Q,
        seed=seed,
        centered=cfg.CENTERED_ATILDE,
    )

    lll_basis_full = pack_LLL(raw_basis)

    raw_subbasis = raw_basis[:rank, :]
    lll_subbasis = lll_basis_full[:rank, :]

    tag = f"rank{rank}_d{d}_k{k}_q{cfg.Q}_seed{seed}"

    raw_full_path = cfg.BASIS_DIR / f"raw_basis_full_{tag}.csv"
    raw_sub_path = cfg.BASIS_DIR / f"raw_basis_sub_{tag}.csv"
    lll_full_path = cfg.BASIS_DIR / f"lll_basis_full_{tag}.csv"
    lll_sub_path = cfg.BASIS_DIR / f"lll_basis_sub_{tag}.csv"

    pd.DataFrame(raw_basis).to_csv(raw_full_path, index=False, header=False)
    pd.DataFrame(raw_subbasis).to_csv(raw_sub_path, index=False, header=False)
    pd.DataFrame(lll_basis_full).to_csv(lll_full_path, index=False, header=False)
    pd.DataFrame(lll_subbasis).to_csv(lll_sub_path, index=False, header=False)

    info = {
        "tag": tag,
        "rank": rank,
        "ambient_dim": d,
        "k_qary": k,
        "raw_full_path": str(raw_full_path),
        "raw_sub_path": str(raw_sub_path),
        "lll_full_path": str(lll_full_path),
        "lll_sub_path": str(lll_sub_path),
    }

    return {
        "raw": raw_subbasis,
        "lll": lll_subbasis,
        "raw_full": raw_basis,
        "lll_full": lll_basis_full,
        "info": info,
    }
