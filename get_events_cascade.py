import os
import glob
import sys
import numpy as np
import scipy.io as sio

# Hide the GPU from TensorFlow to bypass the Metal memory leak
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from cascade2p import cascade
# Import the discrete spike inference module
from cascade2p.utils_discrete_spikes import infer_discrete_spikes

# -------------------------------------------------------------
# 1. Define Parameters & Paths
# -------------------------------------------------------------
base_dir = '/Users/nilesbabin/Documents/Research/lab work/Leow Lab/anesthesia/Anesthesia_CA1/Anesthesia/calcium_imaging_transition_state/concatenated'
model_dir = '/Users/nilesbabin/Downloads/Cascade/Pretrained_models'
mouse_id = '8237'
sessions = ['isoflurane', 'MMF', 'keta']

neuropil_factor = 0.7
frame_rate = 30 
model_name = 'Global_EXC_30Hz_smoothing50ms'

for drug in sessions:
    print(f'\nLoading concatenated session: {drug}...')
    
    # -------------------------------------------------------------
    # 2. Match Folder Pattern
    # -------------------------------------------------------------
    folder_pattern = f'*_GCaMP6f_{mouse_id}_{drug}'
    matched_folders = glob.glob(os.path.join(base_dir, mouse_id, folder_pattern))
    
    if not matched_folders:
        print(f'  -> Folder not found for {drug}. Skipping...')
        continue
        
    suite2p_path = os.path.join(matched_folders[0], 'suite2p', 'plane0')
    
    # -------------------------------------------------------------
    # 3. Load Data Natively
    # -------------------------------------------------------------
    try:
        F = np.load(os.path.join(suite2p_path, 'F.npy'))
        Fneu = np.load(os.path.join(suite2p_path, 'Fneu.npy'))
        iscell = np.load(os.path.join(suite2p_path, 'iscell.npy'))
    except FileNotFoundError:
        print(f'  -> Suite2p files missing in {suite2p_path}')
        continue
        
    valid_cells = iscell[:, 0] == 1
    F_valid = F[valid_cells, :]
    Fneu_valid = Fneu[valid_cells, :]
    
    F_clean = F_valid - (neuropil_factor * Fneu_valid)
    
    # -------------------------------------------------------------
    # 4. Delta F/F Calculation (Raw Baseline Fix)
    # -------------------------------------------------------------
    print('  -> Computing dF/F...')
    baseline_raw = np.percentile(F_valid, 8, axis=1, keepdims=True)
    baseline_clean = np.percentile(F_clean, 8, axis=1, keepdims=True)
    dFF = (F_clean - baseline_clean) / (baseline_raw + 0.1)
    
    # -------------------------------------------------------------
    # 5. CASCADE Probability Inference (Batched)
    # -------------------------------------------------------------
    print(f'  -> Running CASCADE continuous inference ({model_name})...')
    
    cascade.download_model(model_name, model_folder=model_dir)
    
    batch_size = 50
    num_neurons = dFF.shape[0]
    spike_prob_list = []
    
    for i in range(0, num_neurons, batch_size):
        end_idx = min(i + batch_size, num_neurons)
        print(f'      -> Processing neurons {i} to {end_idx-1} of {num_neurons}...')
        
        chunk = dFF[i:end_idx, :]
        prob_chunk = cascade.predict(model_name, chunk, model_folder=model_dir)
        spike_prob_list.append(prob_chunk)
        
    spike_prob = np.vstack(spike_prob_list)
    
    # Clean NaN edge-effects before passing to discrete extractor
    spike_prob = np.nan_to_num(spike_prob, nan=0.0)
    
    # # -------------------------------------------------------------
    # # 6. Discrete Spike Extraction
    # # -------------------------------------------------------------
    # print('  -> Extracting discrete spikes from probabilities...')
    
    # # Fill up probabilities with discrete spikes[cite: 7]
    # discrete_approximation, spike_time_estimates = infer_discrete_spikes(spike_prob, model_name, model_folder=model_dir)
    
    # -------------------------------------------------------------
    # 7. Export to MATLAB
    # -------------------------------------------------------------
    save_path = os.path.join(suite2p_path, 'cascade_spike_probabilities.mat')
    
    # Pack continuous and discrete outputs into the .mat dictionary[cite: 7]
    sio.savemat(save_path, {
        'spike_prob': spike_prob
        # 'discrete_approximation': discrete_approximation,
        # 'spike_time_estimates': spike_time_estimates 
    })
    
    print(f'  -> Saved output matrices to: {save_path}')

print('\nCascade full extraction complete.')