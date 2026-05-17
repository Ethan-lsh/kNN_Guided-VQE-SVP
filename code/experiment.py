import json
import math
import pandas as pd
import matplotlib.pyplot as plt

import config as cfg
from encoding import bits_per_coefficient
from basis import make_and_save_raw_and_lll_basis
from dataset import train_knn_short_classifier, select_top_m_knn_candidates
from vqe import (
    build_energy_table_full,
    exact_best_from_energy_df,
    run_vqe_from_energy_df,
)


def apply_runtime_config(overrides=None):
    if overrides is None:
        return

    for key, value in overrides.items():
        if not hasattr(cfg, key):
            print(f"[warning] config has no attribute {key}; creating it anyway.")
        setattr(cfg, key, value)

    for d in [cfg.BASIS_DIR, cfg.DATASET_DIR, cfg.RESULTS_DIR, cfg.FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def run_single_setting(rank, trial, seed, basis_kind, basis_matrix, basis_info):
    setting_tag = (
        f"{basis_kind}_rank{rank}_trial{trial}_"
        f"bound{cfg.COEFF_BOUND}_topm{cfg.TOP_M}_seed{seed}"
    )

    n_qubits = rank * bits_per_coefficient(cfg.COEFF_BOUND)

    energy_df = build_energy_table_full(basis_matrix, cfg.COEFF_BOUND)
    exact_energy, exact_bitstrings, valid_nonzero = exact_best_from_energy_df(energy_df)

    energy_path = cfg.RESULTS_DIR / f"energy_table_{setting_tag}.csv"
    valid_nonzero_path = cfg.RESULTS_DIR / f"exact_valid_nonzero_sorted_{setting_tag}.csv"

    energy_df.to_csv(energy_path, index=False)
    valid_nonzero.to_csv(valid_nonzero_path, index=False)

    rows = []
    histories = {}
    topm_detail_rows = []

    zero_row, zero_hist, _ = run_vqe_from_energy_df(
        energy_df,
        method_label="Zero-state VQE",
        n_qubits=n_qubits,
        seed=seed + 100,
        initial_bitstring=None,
        reference_energy=exact_energy,
        reference_bitstrings=exact_bitstrings,
    )

    zero_row.update({
        "rank": rank,
        "trial": trial,
        "seed": seed,
        "basis_kind": basis_kind,
        "n_qubits": n_qubits,
        "exact_energy": exact_energy,
        "exact_norm": math.sqrt(exact_energy),
        "energy_table_path": str(energy_path),
    })

    rows.append(zero_row)
    histories["Zero-state VQE"] = zero_hist

    knn_model, scaler, knn_df, knn_info = train_knn_short_classifier(
        basis_matrix,
        seed=seed + 10,
        tag=setting_tag,
    )

    top_candidates, top_info = select_top_m_knn_candidates(
        basis_matrix,
        knn_model,
        scaler,
        seed=seed + 20,
        tag=setting_tag,
        top_m=cfg.TOP_M,
    )

    best_topm_row = None
    best_topm_hist = None

    for m, cand in enumerate(top_candidates):
        row_m, hist_m, _ = run_vqe_from_energy_df(
            energy_df,
            method_label=f"Top-M kNN candidate {m}",
            n_qubits=n_qubits,
            seed=seed + 300 + m,
            initial_bitstring=cand["bitstring"],
            reference_energy=exact_energy,
            reference_bitstrings=exact_bitstrings,
        )

        row_m.update({
            "rank": rank,
            "trial": trial,
            "seed": seed,
            "basis_kind": basis_kind,
            "n_qubits": n_qubits,
            "exact_energy": exact_energy,
            "exact_norm": math.sqrt(exact_energy),
            "topm_index": m,
            "candidate_energy": cand["energy"],
            "candidate_norm": cand["norm"],
            "candidate_prob_short": cand["prob_short"],
            "candidate_score": cand["score"],
            "candidate_bitstring": cand["bitstring"],
            "candidate_coeffs": " ".join(map(str, cand["coeffs"].tolist())),
            "knn_accuracy": knn_info["knn_accuracy"],
            "knn_threshold": knn_info["threshold"],
            "knn_dataset_path": knn_info["dataset_path"],
            "topm_selected_path": top_info["selected_path"],
            "energy_table_path": str(energy_path),
        })

        topm_detail_rows.append(row_m)

        if best_topm_row is None or row_m["best_energy"] < best_topm_row["best_energy"]:
            best_topm_row = row_m.copy()
            best_topm_hist = hist_m

    best_topm_row["method"] = "Top-M kNN warm-start VQE"
    rows.append(best_topm_row)
    histories["Top-M kNN warm-start VQE"] = best_topm_hist

    history_rows = []

    for method, hist in histories.items():
        for it, cost in enumerate(hist):
            history_rows.append({
                "rank": rank,
                "trial": trial,
                "seed": seed,
                "basis_kind": basis_kind,
                "method": method,
                "iteration": it,
                "cost": cost,
            })

    return rows, topm_detail_rows, history_rows


def run_rank_scaling_experiment(overrides=None):
    apply_runtime_config(overrides)

    all_rows = []
    all_topm_details = []
    all_histories = []
    all_basis_infos = []

    for rank in cfg.RANK_LIST:
        print("=" * 80)
        print("rank =", rank)

        for trial in range(cfg.N_TRIALS):
            seed = cfg.SEED_BASE + 1000 * rank + trial

            print(f"  trial {trial + 1}/{cfg.N_TRIALS}, seed={seed}")
            basis_pack = make_and_save_raw_and_lll_basis(rank, seed)
            basis_info = basis_pack["info"]
            all_basis_infos.append(basis_info)

            for basis_kind in ["raw", "lll"]:
                print(f"    basis_kind = {basis_kind}")

                rows, topm_details, histories = run_single_setting(
                    rank=rank,
                    trial=trial,
                    seed=seed,
                    basis_kind=basis_kind,
                    basis_matrix=basis_pack[basis_kind],
                    basis_info=basis_info,
                )

                all_rows.extend(rows)
                all_topm_details.extend(topm_details)
                all_histories.extend(histories)

                for row in rows:
                    print(
                        f"      {row['method']}: "
                        f"overlap={row['exact_overlap']:.6f}, "
                        f"success={row['success_exact_energy']}, "
                        f"iters={row['iterations']}, "
                        f"time={row['elapsed_sec']:.2f}s, "
                        f"ratio={row['approx_ratio']:.3f}"
                    )

    summary_df = pd.DataFrame(all_rows)
    topm_details_df = pd.DataFrame(all_topm_details)
    history_df = pd.DataFrame(all_histories)
    basis_info_df = pd.DataFrame(all_basis_infos)

    run_tag = (
        f"r{min(cfg.RANK_LIST)}to{max(cfg.RANK_LIST)}_"
        f"trials{cfg.N_TRIALS}_dataset{cfg.N_KNN_DATASET}_"
        f"dmargin{cfg.D_MARGIN}_topm{cfg.TOP_M}_bound{cfg.COEFF_BOUND}"
    )

    summary_path = cfg.RESULTS_DIR / f"rank_scaling_raw_lll_zero_topm_summary_{run_tag}.csv"
    topm_details_path = cfg.RESULTS_DIR / f"rank_scaling_raw_lll_topm_candidate_details_{run_tag}.csv"
    history_path = cfg.RESULTS_DIR / f"rank_scaling_raw_lll_histories_{run_tag}.csv"
    basis_info_path = cfg.RESULTS_DIR / f"rank_scaling_basis_file_index_{run_tag}.csv"

    summary_df.to_csv(summary_path, index=False)
    topm_details_df.to_csv(topm_details_path, index=False)
    history_df.to_csv(history_path, index=False)
    basis_info_df.to_csv(basis_info_path, index=False)

    plot_rank_scaling(summary_df, history_df, run_tag)

    run_info = {
        "run_tag": run_tag,
        "rank_list": cfg.RANK_LIST,
        "n_trials": cfg.N_TRIALS,
        "d_margin": cfg.D_MARGIN,
        "q": cfg.Q,
        "coeff_bound": cfg.COEFF_BOUND,
        "top_m": cfg.TOP_M,
        "n_knn_dataset": cfg.N_KNN_DATASET,
        "warm_pool_size": cfg.WARM_POOL_SIZE,
        "short_quantile": cfg.SHORT_QUANTILE,
        "knn_k": cfg.KNN_K,
        "seed_base": cfg.SEED_BASE,
        "reps": cfg.REPS,
        "maxiter": cfg.MAXITER,
        "optimizer_method": cfg.OPTIMIZER_METHOD,
        "use_cvar": cfg.USE_CVAR,
        "cvar_alpha": cfg.CVAR_ALPHA,
        "summary_path": str(summary_path),
        "topm_details_path": str(topm_details_path),
        "history_path": str(history_path),
        "basis_info_path": str(basis_info_path),
    }

    run_info_path = cfg.RESULTS_DIR / f"rank_scaling_run_info_{run_tag}.json"

    with open(run_info_path, "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2, ensure_ascii=False)

    return {
        "summary_df": summary_df,
        "topm_details_df": topm_details_df,
        "history_df": history_df,
        "basis_info_df": basis_info_df,
        "run_info": run_info,
    }


def plot_rank_scaling(summary_df, history_df, run_tag=""):
    plot_df = (
        summary_df
        .groupby(["rank", "basis_kind", "method"], as_index=False)
        .agg({
            "exact_overlap": "mean",
            "iterations": "mean",
            "elapsed_sec": "mean",
            "approx_ratio": "mean",
            "success_exact_energy": "mean",
            "best_energy": "mean",
        })
    )

    plot_df["label"] = plot_df["basis_kind"] + " / " + plot_df["method"]

    metrics = [
        "exact_overlap",
        "iterations",
        "elapsed_sec",
        "approx_ratio",
        "success_exact_energy",
        "best_energy",
    ]

    suffix = f"_{run_tag}" if run_tag else ""

    for metric in metrics:
        plt.figure(figsize=(9, 5))

        for label, g in plot_df.groupby("label"):
            g = g.sort_values("rank")
            plt.plot(g["rank"], g[metric], marker="o", label=label)

        plt.xlabel("Rank")
        plt.ylabel(metric)
        plt.title(f"{metric} vs Rank")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        out_path = cfg.FIGURES_DIR / f"rank_scaling_{metric}{suffix}.png"
        plt.savefig(out_path, dpi=200)
        plt.close()

    for (rank, basis_kind), g0 in history_df.groupby(["rank", "basis_kind"]):
        plt.figure(figsize=(9, 5))

        for method, g in g0.groupby("method"):
            g = g.sort_values("iteration")
            plt.plot(g["iteration"], g["cost"], marker="o", label=method)

        plt.xlabel("Iteration")
        plt.ylabel("Cost")
        plt.title(f"Cost History: rank={rank}, basis={basis_kind}")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        out_path = cfg.FIGURES_DIR / f"cost_history_rank{rank}_{basis_kind}{suffix}.png"
        plt.savefig(out_path, dpi=200)
        plt.close()


if __name__ == "__main__":
    out = run_rank_scaling_experiment()
    print(out["summary_df"])
    print()
    print("Saved summary:", out["run_info"]["summary_path"])
