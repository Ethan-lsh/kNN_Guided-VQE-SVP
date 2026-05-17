from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent
CODE_DIR = PROJECT_DIR / "code"

sys.path.insert(0, str(CODE_DIR))

from experiment import run_rank_scaling_experiment

if __name__ == "__main__":
    out = run_rank_scaling_experiment()
    print(out["summary_df"])
    print()
    print("Saved summary:", out["run_info"]["summary_path"])
