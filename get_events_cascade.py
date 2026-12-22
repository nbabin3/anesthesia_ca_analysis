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


def run_cascade_extraction(
    base_dir,
    model_dir,
    mouse_id,
    sessions,
    neuropil_factor=0.7,
    model_name="Global_EXC_30Hz_smoothing50ms",
    batch_size=50,
    run_discrete=False,
):
    cascade.download_model(model_name, model_folder=model_dir)

    for drug in sessions:
        print(f"\nLoading concatenated session: {drug}...")
        folder_pattern = f"*_GCaMP6f_{mouse_id}_{drug}"
        matched_folders = glob.glob(os.path.join(base_dir, mouse_id, folder_pattern))

        if not matched_folders:
            print(f"  -> Folder not found for {drug}. Skipping...")
            continue

        suite2p_path = os.path.join(matched_folders[0], "suite2p", "plane0")
        try:
            F = np.load(os.path.join(suite2p_path, "F.npy"))
            Fneu = np.load(os.path.join(suite2p_path, "Fneu.npy"))
            iscell = np.load(os.path.join(suite2p_path, "iscell.npy"))
        except FileNotFoundError:
            print(f"  -> Suite2p files missing in {suite2p_path}")
            continue

        valid_cells = iscell[:, 0] == 1
        F_valid = F[valid_cells, :]
        F_clean = F_valid - (neuropil_factor * Fneu[valid_cells, :])

        # dF/F with 8th-percentile baseline
        baseline_raw = np.percentile(F_valid, 8, axis=1, keepdims=True)
        baseline_clean = np.percentile(F_clean, 8, axis=1, keepdims=True)
        dFF = (F_clean - baseline_clean) / (baseline_raw + 0.1)

        print(f"  -> Running CASCADE ({model_name}) on {dFF.shape[0]} neurons...")
        spike_prob_list = [
            cascade.predict(model_name, dFF[i : i + batch_size, :], model_folder=model_dir)
            for i in range(0, dFF.shape[0], batch_size)
        ]
        spike_prob = np.nan_to_num(np.vstack(spike_prob_list), nan=0.0)

        payload = {"spike_prob": spike_prob}
        if run_discrete:
            print("  -> Extracting discrete spikes from probabilities...")
            discrete_approx, spike_times = infer_discrete_spikes(
                spike_prob, model_name, model_folder=model_dir
            )
            payload["discrete_approximation"] = discrete_approx
            payload["spike_time_estimates"] = spike_times

        save_path = os.path.join(suite2p_path, "cascade_spike_probabilities.mat")
        sio.savemat(save_path, payload)
        print(f"  -> Saved output to: {save_path}")

    print("\nCASCADE extraction complete.")


def main():
    parser = argparse.ArgumentParser(description="Run CASCADE spike probability extraction on Suite2p traces.")
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--mouse-id", default="8235")
    parser.add_argument("--sessions", nargs="+", default=["isoflurane", "MMF", "keta"])
    parser.add_argument("--neuropil-factor", type=float, default=0.7)
    parser.add_argument("--model-name", default="Global_EXC_30Hz_smoothing50ms")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--discrete", action="store_true", help="Also run CASCADE discrete spike inference.")
    args = parser.parse_args()

    run_cascade_extraction(
        base_dir=args.base_dir,
        model_dir=args.model_dir,
        mouse_id=args.mouse_id,
        sessions=args.sessions,
        neuropil_factor=args.neuropil_factor,
        model_name=args.model_name,
        batch_size=args.batch_size,
        run_discrete=args.discrete,
    )


if __name__ == "__main__":
    main()