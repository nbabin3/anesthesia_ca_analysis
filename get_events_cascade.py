import argparse
import glob
import os
import shutil
import subprocess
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
    return [
        entry
        for entry in sorted(os.listdir(base_dir))
        if os.path.isdir(os.path.join(base_dir, entry)) and entry.isdigit()
    ]


def find_datalad(custom_cmd=None):
    if custom_cmd:
        resolved = shutil.which(custom_cmd) or (custom_cmd if os.path.isfile(custom_cmd) else None)
        if resolved:
            return resolved
    found = shutil.which("datalad")
    if found:
        return found
    home = os.path.expanduser("~")
    candidates = [
        "/opt/homebrew/bin/datalad",
        "/usr/local/bin/datalad",
        os.path.join(home, ".local", "bin", "datalad"),
        os.path.join(home, "miniconda3", "bin", "datalad"),
        os.path.join(home, "anaconda3", "bin", "datalad"),
        os.path.join(home, "miniforge3", "bin", "datalad"),
        os.path.join(home, "mambaforge", "bin", "datalad"),
    ]
    for env_root in ("miniconda3", "anaconda3", "miniforge3", "mambaforge"):
        candidates.extend(glob.glob(os.path.join(home, env_root, "envs", "*", "bin", "datalad")))
    for cand in candidates:
        if os.path.isfile(cand):
            return cand
    return None


def ensure_datalad_files(paths, datalad_cmd=None):
    """Fetch any git-annex phantom symlinks (islink=True, exists=False) via `datalad get`."""
    phantoms = [p for p in paths if os.path.islink(p) and not os.path.exists(p)]
    if not phantoms:
        return True, []

    dl_bin = find_datalad(datalad_cmd)
    if not dl_bin:
        print(f"  -> [DataLad] Found {len(phantoms)} phantom file(s) but `datalad` was not found on PATH.")
        return False, []

    env = os.environ.copy()
    dl_dir = os.path.dirname(dl_bin)
    env["PATH"] = f"{dl_dir}:/opt/homebrew/bin:/usr/local/bin:" + env.get("PATH", "")

    print(f"  -> [DataLad] Fetching {len(phantoms)} phantom file(s)...")
    res = subprocess.run([dl_bin, "get", *phantoms], env=env, check=False)
    fetched = [p for p in phantoms if os.path.exists(p)]
    ok = (res.returncode == 0) and all(os.path.exists(p) for p in paths)
    return ok, fetched


def drop_datalad_files(paths, datalad_cmd=None):
    existing = [p for p in paths if os.path.exists(p)]
    if not existing:
        return
    dl_bin = find_datalad(datalad_cmd)
    if not dl_bin:
        return
    env = os.environ.copy()
    dl_dir = os.path.dirname(dl_bin)
    env["PATH"] = f"{dl_dir}:/opt/homebrew/bin:/usr/local/bin:" + env.get("PATH", "")
    print(f"  -> [DataLad] Dropping {len(existing)} fetched file(s)...")
    subprocess.run([dl_bin, "drop", *existing], env=env, check=False)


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
    auto_datalad=True,
    datalad_cmd=None,
    drop_after=False,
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

            # Fetch F, Fneu, iscell, and stat.npy (so MATLAB has stat.npy ready too)
            req_files = [
                os.path.join(suite2p_path, fn)
                for fn in ("F.npy", "Fneu.npy", "iscell.npy", "stat.npy")
            ]
            fetched = []
            if auto_datalad:
                _, fetched = ensure_datalad_files(req_files, datalad_cmd=datalad_cmd)

            print(f"  -> [{drug}] Loading Suite2p traces...")
            try:
                F = np.load(os.path.join(suite2p_path, "F.npy"))
                Fneu = np.load(os.path.join(suite2p_path, "Fneu.npy"))
                iscell = np.load(os.path.join(suite2p_path, "iscell.npy"))
            except FileNotFoundError:
                print(f"  -> [{drug}] Suite2p files missing (or unfetched DataLad phantom) in {suite2p_path}")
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

            if drop_after and fetched:
                drop_datalad_files(fetched, datalad_cmd=datalad_cmd)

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
    parser.add_argument("--no-datalad", action="store_true", help="Disable automatic `datalad get` for phantom symlinks.")
    parser.add_argument("--datalad-cmd", default=None, help="Optional explicit path to the `datalad` binary.")
    parser.add_argument("--drop-after", action="store_true", help="Run `datalad drop` on newly fetched .npy files after extraction.")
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
        auto_datalad=not args.no_datalad,
        datalad_cmd=args.datalad_cmd,
        drop_after=args.drop_after,
    )


if __name__ == "__main__":
    main()