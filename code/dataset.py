import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import config as cfg
from encoding import values_to_bitstring


def generate_candidate_pool(
    basis,
    n_samples=3000,
    coeff_min=-3,
    coeff_max=3,
    seed=42,
):
    rng = np.random.default_rng(seed)
    rank = basis.shape[0]
    dim = basis.shape[1]

    rows = []
    seen = set()
    max_unique = (coeff_max - coeff_min + 1) ** rank - 1

    while len(rows) < n_samples and len(seen) < max_unique:
        c = rng.integers(coeff_min, coeff_max + 1, size=rank, dtype=np.int64)

        if np.all(c == 0):
            continue

        key = tuple(c.tolist())

        if key in seen:
            continue

        seen.add(key)

        v = c @ basis
        norm = float(np.linalg.norm(v.astype(float)))

        row = {}

        for i in range(rank):
            row[f"c{i}"] = int(c[i])

        for j in range(dim):
            row[f"v{j}"] = int(v[j])

        row["norm"] = norm
        rows.append(row)

    return pd.DataFrame(rows)


def vector_columns(df):
    return sorted(
        [col for col in df.columns if col.startswith("v")],
        key=lambda x: int(x[1:])
    )


def train_knn_short_classifier(basis, seed, tag):
    knn_df = generate_candidate_pool(
        basis,
        n_samples=cfg.N_KNN_DATASET,
        coeff_min=cfg.DATASET_COEFF_MIN,
        coeff_max=cfg.DATASET_COEFF_MAX,
        seed=seed,
    )

    threshold = knn_df["norm"].quantile(cfg.SHORT_QUANTILE)
    knn_df["Outcome"] = (knn_df["norm"] <= threshold).astype(int)

    dataset_path = cfg.DATASET_DIR / f"knn_vector_dataset_{tag}.csv"
    knn_df.to_csv(dataset_path, index=False)

    v_cols = vector_columns(knn_df)

    X = knn_df[v_cols]
    y = knn_df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=cfg.TEST_SIZE,
        random_state=seed,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    knn = KNeighborsClassifier(
        n_neighbors=cfg.KNN_K,
        metric="euclidean",
    )

    knn.fit(X_train_s, y_train)

    y_pred = knn.predict(X_test_s)

    info = {
        "knn_accuracy": float(accuracy_score(y_test, y_pred)),
        "threshold": float(threshold),
        "label_0": int((knn_df["Outcome"] == 0).sum()),
        "label_1": int((knn_df["Outcome"] == 1).sum()),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
        "dataset_path": str(dataset_path),
    }

    return knn, scaler, knn_df, info


def score_pool_with_knn(pool_df, knn, scaler):
    v_cols = vector_columns(pool_df)
    X_s = scaler.transform(pool_df[v_cols])

    out = pool_df.copy()
    out["Pred"] = knn.predict(X_s)
    out["PredProbShort"] = knn.predict_proba(X_s)[:, 1]

    norm_scaled = out["norm"] / (out["norm"].max() + 1e-12)
    out["KNNScore"] = out["PredProbShort"] - cfg.KNN_SCORE_LAMBDA * norm_scaled

    return out


def select_top_m_knn_candidates(basis, knn, scaler, seed, tag, top_m=cfg.TOP_M):
    pool = generate_candidate_pool(
        basis,
        n_samples=cfg.WARM_POOL_SIZE,
        coeff_min=-cfg.COEFF_BOUND,
        coeff_max=cfg.COEFF_BOUND,
        seed=seed,
    )

    scored = score_pool_with_knn(pool, knn, scaler)

    scored_path = cfg.DATASET_DIR / f"topm_candidate_pool_scored_{tag}.csv"
    scored.to_csv(scored_path, index=False)

    short = scored[scored["Pred"] == 1].copy()

    if len(short) >= top_m:
        selected = short.sort_values(
            ["KNNScore", "PredProbShort", "norm"],
            ascending=[False, False, True],
        ).head(top_m).copy()
    elif len(short) > 0:
        rest = scored[scored["Pred"] == 0].copy()
        selected = pd.concat([
            short.sort_values(["KNNScore", "PredProbShort", "norm"], ascending=[False, False, True]),
            rest.sort_values(["KNNScore", "PredProbShort", "norm"], ascending=[False, False, True]),
        ]).head(top_m).copy()
    else:
        selected = scored.sort_values(
            ["KNNScore", "PredProbShort", "norm"],
            ascending=[False, False, True],
        ).head(top_m).copy()

    selected_path = cfg.DATASET_DIR / f"topm_selected_candidates_{tag}.csv"
    selected.to_csv(selected_path, index=False)

    candidates = []

    for idx, row in selected.reset_index(drop=True).iterrows():
        c = np.array([int(row[f"c{i}"]) for i in range(basis.shape[0])], dtype=np.int64)

        candidates.append({
            "topm_index": idx,
            "coeffs": c,
            "bitstring": values_to_bitstring(c, cfg.COEFF_BOUND),
            "norm": float(row["norm"]),
            "energy": float(row["norm"] ** 2),
            "pred": int(row["Pred"]),
            "prob_short": float(row["PredProbShort"]),
            "score": float(row["KNNScore"]),
        })

    info = {
        "scored_pool_path": str(scored_path),
        "selected_path": str(selected_path),
        "selected_df": selected,
    }

    return candidates, info
