import argparse
import glob
import os
import numpy as np
import scipy.io as sio

# Hide the GPU from TensorFlow to bypass Apple Metal memory leak
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from cascade2p import cascade
from cascade2p.utils_discrete_spikes import infer_discrete_spikes

DEFAULT_BASE_DIR = (
    "/Users/nilesbabin/Documents/Research/lab work/Leow Lab/anesthesia/"
    "Anesthesia_CA1/Anesthesia/calcium_imaging_transition_state/concatenated"
)
DEFAULT_MODEL_DIR = "/Users/nilesbabin/Downloads/Cascade/Pretrained_models"


def discover_mice(base_dir):
    if not os.path.isdir(base_dir):
        return []
    mice = []
    for entry in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, entry)
        if os.path.isdir(full) and entry.isdigit():
            mice.append(entry)
    return mice


def run_cascade_extraction(
    base_dir,
    model_dir,
    mouse_ids,
    sessions,
    neuropil_factor=0.7,
    model_name="Global_EXC_30Hz_smoothing50ms",
    batch_size=50,
    run_discrete=False,
    force=False,
):
    cascade.download_model(model_name, model_folder=model_dir)

    for mouse_id in mouse_ids:
        print(f"\n================ MOUSE {mouse_id} ================")
        for drug in sessions:
            folder_pattern = f"*_GCaMP6f_{mouse_id}_{drug}"
            matched_folders = glob.glob(os.path.join(base_dir, mouse_id, folder_pattern))

            if not matched_folders:
                print(f"  -> [{drug}] Folder not found. Skipping...")
                continue

            suite2p_path = os.path.join(matched_folders[0], "suite2p", "plane0")
            save_path = os.path.join(suite2p_path, "cascade_spike_probabilities.mat")

            if os.path.isfile(save_path) and not force:
                print(f"  -> [{drug}] Cached output already exists ({save_path}). Skipping (use --force to recompute).")
                continue

            print(f"  -> [{drug}] Loading Suite2p traces...")
            try:
                F = np.load(os.path.join(suite2p_path, "F.npy"))
                Fneu = np.load(os.path.join(suite2p_path, "Fneu.npy"))
                iscell = np.load(os.path.join(suite2p_path, "iscell.npy"))
            except FileNotFoundError:
                print(f"  -> [{drug}] Suite2p files missing in {suite2p_path}")
                continue

            valid_cells = iscell[:, 0] == 1
            F_valid = F[valid_cells, :]
            F_clean = F_valid - (neuropil_factor * Fneu[valid_cells, :])

            # dF/F with 8th-percentile baseline
            baseline_raw = np.percentile(F_valid, 8, axis=1, keepdims=True)
            baseline_clean = np.percentile(F_clean, 8, axis=1, keepdims=True)
            dFF = (F_clean - baseline_clean) / (baseline_raw + 0.1)

            print(f"  -> [{drug}] Running CASCADE ({model_name}) on {dFF.shape[0]} neurons...")
            spike_prob_list = [
                cascade.predict(model_name, dFF[i : i + batch_size, :], model_folder=model_dir)
                for i in range(0, dFF.shape[0], batch_size)
            ]
            spike_prob = np.nan_to_num(np.vstack(spike_prob_list), nan=0.0)

            payload = {"spike_prob": spike_prob}
            if run_discrete:
                print(f"  -> [{drug}] Extracting discrete spikes...")
                discrete_approx, spike_times = infer_discrete_spikes(
                    spike_prob, model_name, model_folder=model_dir
                )
                payload["discrete_approximation"] = discrete_approx
                payload["spike_time_estimates"] = spike_times

            sio.savemat(save_path, payload)
            print(f"  -> [{drug}] Saved: {save_path}")

    print("\nCASCADE extraction complete.")


def main():
    parser = argparse.ArgumentParser(description="Run CASCADE spike probability extraction on Suite2p traces.")
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--mouse-id", nargs="+", default=["8235"], help="One or more mouse IDs.")
    parser.add_argument("--all-mice", action="store_true", help="Auto-discover and process all mice under --base-dir.")
    parser.add_argument("--sessions", nargs="+", default=["isoflurane", "MMF", "keta"])
    parser.add_argument("--neuropil-factor", type=float, default=0.7)
    parser.add_argument("--model-name", default="Global_EXC_30Hz_smoothing50ms")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--discrete", action="store_true", help="Also run CASCADE discrete spike inference.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing cascade_spike_probabilities.mat files.")
    args = parser.parse_args()

    mouse_ids = discover_mice(args.base_dir) if args.all_mice else args.mouse_id
    if not mouse_ids:
        raise SystemExit(f"No mouse directories found under {args.base_dir}")

    run_cascade_extraction(
        base_dir=args.base_dir,
        model_dir=args.model_dir,
        mouse_ids=mouse_ids,
        sessions=args.sessions,
        neuropil_factor=args.neuropil_factor,
        model_name=args.model_name,
        batch_size=args.batch_size,
        run_discrete=args.discrete,
        force=args.force,
    )


if __name__ == "__main__":
    main()