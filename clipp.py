import os, glob, traceback
import numpy as np
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

from fr_distance import run  # or your 'run' alias

def compute_one(fid: str,
                in_path: str,
                truth_dir: str,
                iters: int,
                n_init: int,
                seed: int,
                k_min: int,
                k_max: int,
                compute_silhouette: bool,
                device: str) -> dict:
    """
    Worker: run clustering on one file and return metrics.
    Always returns a dict, even on failure.
    """
    row = {"file": fid, "truth_smf": np.nan, "pred_smf": np.nan, "K": np.nan, "error": None}

    # --- predicted SMF ---
    try:
        df = pd.read_csv(in_path, sep="\t")
        outs = run(
            df,
            multiplicity_mode="fixed1",
            iters=iters,
            n_init=n_init,
            seed=seed,
            K_min=k_min,
            K_max=k_max,
            compute_silhouette=compute_silhouette,
            device=device,      # use 'cpu' for many workers
        )
        labels = pd.Series(outs.labels_kmeans, name="cluster_id")
        labels.to_csv(Path(in_path).with_suffix(".clusters.txt"), sep="\t", index=False)
        row["pred_smf"] = float((labels != labels.max()).sum()) / len(labels)
        row["K"] = int(outs.chosen_K)
    except Exception as e:
        row["error"] = f"cluster_fail: {e}"
        # optionally include a trimmed traceback:
        # row["error"] = "cluster_fail: " + traceback.format_exc(limit=1).strip()

    # --- truth SMF ---
    try:
        truth_path = Path(truth_dir) / fid / "truth.txt"
        truth = pd.read_csv(truth_path, sep="\t")
        row["truth_smf"] = float((truth["cluster_id"] != truth["cluster_id"].max()).sum()) / len(truth)
    except Exception as e:
        row["error"] = ("; " if row["error"] else "") + f"truth_fail: {e}"

    return row

def main():
    INPUT_DIR = "CliPPSim4K_PyClone_input"
    TRUTH_DIR = "CliPPSim4K"
    SAVE_CSV  = "CliPPSim4K_smf_summary.csv"

    KM_ITERS = 100
    N_INIT   = 5
    SEED     = 7
    K_MIN    = 1
    K_MAX    = 10
    DO_SIL   = True
    DEVICE   = "cpu"   # prefer CPU for multi-process; use 1 worker if 'cuda'

    tsv_paths = sorted(glob.glob(str(Path(INPUT_DIR) / "*.tsv")))
    file_ids  = [Path(p).stem for p in tsv_paths]
    if not tsv_paths:
        print(f"[ERROR] No TSV files in {INPUT_DIR}")
        return

    rows = []
    # (Optional) avoid thread oversubscription inside each worker:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        fut2fid = {}
        for fid, path in zip(file_ids, tsv_paths):
            fut = ex.submit(
                compute_one,
                fid, path, TRUTH_DIR,
                KM_ITERS, N_INIT, SEED,
                K_MIN, K_MAX,
                DO_SIL, DEVICE
            )
            fut2fid[fut] = fid

        for fut in tqdm(as_completed(fut2fid), total=len(fut2fid), desc="Processing"):
            fid = fut2fid[fut]
            try:
                rows.append(fut.result())
            except Exception as e:
                # absolute last resort: keep going and log the failure
                rows.append({"file": fid, "truth_smf": np.nan, "pred_smf": np.nan, "K": np.nan,
                             "error": f"worker_crash: {e}"})

    res_df = pd.DataFrame(rows).set_index("file").sort_index()
    print("\n=== SMF summary ===")
    print(res_df[["truth_smf", "pred_smf", "K"]])

    res_df.to_csv(SAVE_CSV, index=True)
    print(f"\n[INFO] Saved summary to {SAVE_CSV}")

if __name__ == "__main__":
    main()
