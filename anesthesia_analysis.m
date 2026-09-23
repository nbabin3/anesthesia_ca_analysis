% anesthesia_analysis_concatenated.m
% Master script for Ca2+ imaging network analysis (Transition State)

close all
clear

% TURN OFF LAMBDA, CHECK EPHYS, PLOT SIMULATED V EMPIRICAL FR

%% 1. Define Parameters & Paths
base_dir = '/Users/nilesbabin/Documents/Research/lab work/Leow Lab/anesthesia/Anesthesia_CA1/Anesthesia/calcium_imaging_transition_state/concatenated';
meta_path = '/Users/nilesbabin/Documents/Research/lab work/Leow Lab/anesthesia/Anesthesia_CA1/meta_data/meta_recordings_transition_state.csv';

mouse_id = '8235'; 
sessions = {'isoflurane', 'MMF', 'keta'}; 

neuropil_factor = 0.7; 
frame_rate = 30; 

run_ising_grid_search = false;  % toggle hyperparameter sweeps on/off
analyze_binned = true;          % toggle time-binned analysis
bin_size = 1/10;                % seconds/bin, to downscale to

results = struct();

results.params.bin_size = bin_size; % Save globally for plotting scripts
results.params.frame_rate = frame_rate;

% Read CSV table into memory exactly once
opts = detectImportOptions(meta_path);
opts.VariableNamingRule = 'preserve'; 
T_meta = readtable(meta_path, opts);

np = py.importlib.import_module('numpy');

%% 2. Process Data Per Session
for s = 1:length(sessions)
    drug = sessions{s};
    fprintf('\nLoading concatenated session: %s...\n', drug);
    
    folder_pattern = sprintf('*_GCaMP6f_%s_%s', mouse_id, drug);
    matched_folder = dir(fullfile(base_dir, mouse_id, folder_pattern));
    
    if isempty(matched_folder)
        warning('Folder not found for %s. Ensure directory names match.', drug);
        continue;
    end
    
    suite2p_path = fullfile(base_dir, mouse_id, matched_folder(1).name, 'suite2p', 'plane0');
    
    %% 2A. Load Data Natively
    [F_concat, Fneu_concat, iscell] = load_suite2p(suite2p_path);
    valid_cells = iscell(:, 1) == 1;
    
    stat_py_list = cell(np.load(fullfile(suite2p_path, 'stat.npy'), pyargs('allow_pickle', true)).tolist());
    stat_clean = cellfun(@(x) struct(x), stat_py_list(valid_cells));
    
    [F_clean_concat, F0, keep_mask] = preprocess_traces(F_concat(valid_cells, :), Fneu_concat(valid_cells, :), [], neuropil_factor, frame_rate);
    stat_clean = stat_clean(keep_mask);

    if isfile(fullfile(suite2p_path, 'cascade_spike_probabilities.mat'))
        trace_cascade_struct = load(fullfile(suite2p_path, 'cascade_spike_probabilities.mat'));
        F_cascade_concat = trace_cascade_struct.spike_prob(keep_mask, :);

        F_cascade_concat(isnan(F_cascade_concat)) = 0;
    end
    
    %% 2Ba. Extract Bounds, Slice, & Extract Contextual Events
    [frames_awake, frames_anesth, frames_recovery] = extract_session_frames(T_meta, mouse_id, drug);
    fprintf('  -> Normalizing and extracting context-specific events...\n');

    % High-Res Cascade-Extracted Traces
    F_c_awake       = F_cascade_concat(:, frames_awake(1):frames_awake(2));
    F_c_anesth      = F_cascade_concat(:, frames_anesth(1):frames_anesth(2));
    F_c_recovery    = F_cascade_concat(:, frames_recovery(1):frames_recovery(2));
    
    % High-Res Zero-Mean Events

    h = exp(-1);
    d = 10;
    p = exp(-1);

    % h = -1000;
    % d = 10;
    % p = 0.75;

    % ev_awake        = get_events(F_z_awake);
    % ev_anesth       = get_events(F_z_anesth);
    % ev_recovery     = get_events(F_z_recovery);


    % Calculate events using threshold on CASCADE spiking probabilities
    ev_awake    = get_events_scipy(F_c_awake, h, d, p);
    ev_anesth   = get_events_scipy(F_c_anesth, h, d, p);
    ev_recovery = get_events_scipy(F_c_recovery, h, d, p);

    % thresh = 4; % z-score
    % 
    % [aw_mask, quality_n_aw] = cascade_clean(F_c_awake, ev_awake, thresh);
    % [an_mask, quality_n_an] = cascade_clean(F_c_anesth, ev_anesth, thresh);
    % [rec_mask, quality_n_rec] = cascade_clean(F_c_recovery, ev_recovery, thresh);
    % 
    % mask = aw_mask .* an_mask .* rec_mask > 0;

    % ev_awake = infer_discrete_spikes_fast(F_c_awake, frame_rate, 0.050);
    % ev_anesth = infer_discrete_spikes_fast(F_c_anesth, frame_rate, 0.050);
    % ev_recovery = infer_discrete_spikes_fast(F_c_recovery, frame_rate, 0.050);

    % fprintf('    [Preprocess] Dropping %d more unreliable cell(s).\n', sum(~mask))

    % *********************************************************************
    
    % F_c_awake = F_c_awake(mask, :);
    % F_c_anesth = F_c_anesth(mask, :);
    % F_c_recovery = F_c_recovery(mask, :);
    % 
    % ev_awake = ev_awake(mask, :);
    % ev_anesth = ev_anesth(mask, :);
    % ev_recovery = ev_recovery(mask, :);
    % 
    % F_clean_concat = F_clean_concat(mask, :);

    % *********************************************************************
    
    F_z_concat = zscore(F_clean_concat, 0, 'all');
    % F_z_concat = zscore(F_clean_concat, 0, 2);

    N = size(F_clean_concat, 1);
    T = diff(frames_awake) + 1;
    
    % High-Res Raw Traces
    F_awake         = F_clean_concat(:, frames_awake(1):frames_awake(2));
    F_anesth        = F_clean_concat(:, frames_anesth(1):frames_anesth(2));
    F_recovery      = F_clean_concat(:, frames_recovery(1):frames_recovery(2));

    % F_awake         = F_awake - median(F_awake, 2);
    % F_anesth        = F_anesth - median(F_anesth, 2);
    % F_recovery      = F_recovery - median(F_recovery, 2);
    
    % High-Res Z-Scored Traces
    F_z_awake       = F_z_concat(:, frames_awake(1):frames_awake(2));
    F_z_anesth      = F_z_concat(:, frames_anesth(1):frames_anesth(2));
    F_z_recovery    = F_z_concat(:, frames_recovery(1):frames_recovery(2));

    F_z_awake       = F_z_awake - median(F_z_awake, 2);
    F_z_anesth      = F_z_anesth - median(F_z_anesth, 2);
    F_z_recovery    = F_z_recovery - median(F_z_recovery, 2);

    % --------------------------------------------------------
    % --------------------------------------------------------
    % -----------  EXTRACT ONLY THE SIG. NEURONS  ------------

    % e = ev_awake_;
    % z = zscore(sum(e, 1));
    % e0 = e(:, z > 1.96);
    % e0(:, sum(e0, 1)==0) = [];
    % ee00 = e0 * e0';
    % sig_n = zscore(sum(ee00)) > 1.96;
    % 
    % ev_awake = ev_awake_(sig_n, :);
    % ev_anesth = ev_anesth_(sig_n, :);
    % ev_recovery = ev_recovery_(sig_n, :);

    % --------------------------------------------------------
    % --------------------------------------------------------



    % [ev_awake, C_sm_aw, C_dn_aw]    = get_events_oasis(F_awake, frame_rate);
    % [ev_anesth, C_sm_an, C_dn_an]   = get_events_oasis(F_anesth, frame_rate);
    % [ev_recovery, C_sm_rec, C_dn_rec] = get_events_oasis(F_recovery, frame_rate);

    %% 2Bb. Re-Bin Data to Lower Resolution
    fprintf('  -> Re-binning data to %d-second bins...\n', bin_size);
    % Rebin traces using 'mean'
    F_aw_bin    = rebin_data(F_awake, frame_rate, bin_size, 'mean');
    F_an_bin    = rebin_data(F_anesth, frame_rate, bin_size, 'mean');
    F_rec_bin   = rebin_data(F_recovery, frame_rate, bin_size, 'mean');
    
    F_z_aw_bin  = rebin_data(F_z_awake, frame_rate, bin_size, 'mean');
    F_z_an_bin  = rebin_data(F_z_anesth, frame_rate, bin_size, 'mean');
    F_z_rec_bin = rebin_data(F_z_recovery, frame_rate, bin_size, 'mean');
    
    % Rebin events using 'binary' (Counts if any spikes within each bin)
    ev_aw_bin   = rebin_data(ev_awake, frame_rate, bin_size, 'binary');
    ev_an_bin   = rebin_data(ev_anesth, frame_rate, bin_size, 'binary');
    ev_rec_bin  = rebin_data(ev_recovery, frame_rate, bin_size, 'binary');

    %% 2C. Skewness Validation
    if analyze_binned
        skew_awake = skewness(F_aw_bin, 0, 2);
        skew_anesth = skewness(F_an_bin, 0, 2);
        skew_recovery = skewness(F_rec_bin, 0, 2);
    else
        skew_awake = skewness(F_awake, 0, 2);
        skew_anesth = skewness(F_anesth, 0, 2);
        skew_recovery = skewness(F_recovery, 0, 2);
    end
    
    %% 2D. Network Analytics 
    fprintf('  -> Computing Coactivity & Network Hierarchies...\n');
    % Fisher-Z Pairwise Neuronal Trace Correlations
    [~, Z_awake] = analyze_coactivity(F_aw_bin);
    [~, Z_anesth] = analyze_coactivity(F_an_bin);
    [~, Z_recovery] = analyze_coactivity(F_rec_bin);
    
    % Split-Half Validation
    mid_aw = floor(size(F_aw_bin, 2) / 2);
    mid_an = floor(size(F_an_bin, 2) / 2);
    mid_rec = floor(size(F_rec_bin, 2) / 2);

    F_aw_bin_1 = F_aw_bin(:, 1:mid_aw);
    F_aw_bin_2 = F_aw_bin(:, mid_aw+1:end);
    F_an_bin_1 = F_an_bin(:, 1:mid_an);
    F_an_bin_2 = F_an_bin(:, mid_an+1:end);
    F_rec_bin_1 = F_rec_bin(:, 1:mid_rec);
    F_rec_bin_2 = F_rec_bin(:, mid_rec+1:end);
    
    [~, Z_aw_1]  = analyze_coactivity(F_aw_bin_1);
    [~, Z_aw_2]  = analyze_coactivity(F_aw_bin_2);
    [~, Z_an_1]  = analyze_coactivity(F_an_bin_1);
    [~, Z_an_2]  = analyze_coactivity(F_an_bin_2);
    [~, Z_rec_1] = analyze_coactivity(F_rec_bin_1);
    [~, Z_rec_2] = analyze_coactivity(F_rec_bin_2);

    FR_aw_1 = sum(F_aw_bin_1, 2) * frame_rate / T;
    FR_aw_2 = sum(F_aw_bin_2, 2) * frame_rate / T;
    FR_an_1 = sum(F_an_bin_1, 2) * frame_rate / T;
    FR_an_2 = sum(F_an_bin_2, 2) * frame_rate / T;
    FR_rec_1 = sum(F_rec_bin_1, 2) * frame_rate / T;
    FR_rec_2 = sum(F_rec_bin_2, 2) * frame_rate / T;
    
    %% 2E. Firing Rates & Sorting (Using Binned)
    % Rate in Hz = (Sum of events) / (Total Time in Seconds)
    
    if analyze_binned
        time_aw = size(ev_aw_bin, 2) * bin_size;
        time_an = size(ev_an_bin, 2) * bin_size;
        time_rec = size(ev_rec_bin, 2) * bin_size;
    
        rate_awake = sum(ev_aw_bin, 2) / time_aw;
        rate_anesth = sum(ev_an_bin, 2) / time_an;
        rate_recovery = sum(ev_rec_bin, 2) / time_rec;
    else
        time_aw = size(ev_awake, 2) / frame_rate;
        time_an = size(ev_anesth, 2) / frame_rate;
        time_rec = size(ev_recovery, 2) / frame_rate;
    
        rate_awake = sum(ev_awake, 2) / time_aw;
        rate_anesth = sum(ev_anesth, 2) / time_an;
        rate_recovery = sum(ev_recovery, 2) / time_rec;
    end
    
    [~, sort_rates] = sort(rate_awake, 'descend');
    
    % [~, peak_times_awake] = max(F_z_aw_bin(sig_n, :), [], 2);
    [~, peak_times_awake] = max(F_z_aw_bin, [], 2);
    % [~, peak_times_awake] = max(F_z_awake, [], 2);
    [~, sort_peak_time] = sort(peak_times_awake, 'ascend');
    
    %% 2F. Avalanche Analytics (Capek et al. 2023)
    fprintf('  -> Extracting neuronal avalanches (Data-Driven Thresholding)...\n');
    if analyze_binned
        [sizes_aw, dur_aw, theta_aw]   = analyze_avalanches(ev_aw_bin);
        [sizes_an, dur_an, theta_an]   = analyze_avalanches(ev_an_bin);
        [sizes_rec, dur_rec, theta_rec] = analyze_avalanches(ev_rec_bin);
    else
        [sizes_aw, dur_aw, theta_aw]   = analyze_avalanches(ev_awake);
        [sizes_an, dur_an, theta_an]   = analyze_avalanches(ev_anesth);
        [sizes_rec, dur_rec, theta_rec] = analyze_avalanches(ev_recovery);
    end
    
    %% 2G. Energy Landscape: Constrained Ising Model 
    ising_decay = 100;
    num_ising_samples = 10000;
    
    fprintf('\n--- AWAKE MODEL (%s) ---\n', drug);
    fprintf('   SOLVING ISING MODEL...\n');
    if analyze_binned
        [J_aw, spatial_W, params_aw, h_aw, fc_aw, S_sim_aw, ~, R_ee_mm_aw, ee_aw, ss_aw, mm_aw] = analyze_ising_model(ev_aw_bin, stat_clean, ising_decay, run_ising_grid_search);
        fprintf('   ISING MODEL SOLVED (Lambda=%.3f, Beta=%.1f)...\nSIMULATING MODEL NOW...\n', params_aw.lambda, params_aw.beta);
        % [S_sim_aw, ~, fc_aw] = simulate_ising_mcmc(J_aw, h_aw, params_aw.beta, S_aw_emp, num_ising_samples);
        fprintf('   SIMULATION FINISHED: f_c = %.3f...\n', fc_aw);
        
        fprintf('\n--- DEEP SLEEP MODEL (%s) ---\n', drug);
        fprintf('   SOLVING ISING MODEL...\n');
        [J_an, ~, params_an, h_an, fc_an, S_sim_an, ~, R_ee_mm_an, ee_an, ss_an, mm_an] = analyze_ising_model(ev_an_bin, stat_clean, ising_decay, run_ising_grid_search);
        fprintf('   ISING MODEL SOLVED (Lambda=%.3f, Beta=%.1f)...\nSIMULATING MODEL NOW...\n', params_an.lambda, params_an.beta);
        % [S_sim_an, ~, fc_an] = simulate_ising_mcmc(J_an, h_an, params_an.beta, S_an_emp, num_ising_samples);
        fprintf('   SIMULATION FINISHED: f_c = %.3f...\n', fc_an);
        
        fprintf('\n--- RECOVERY MODEL (%s) ---\n', drug);
        fprintf('   SOLVING ISING MODEL...\n');
        [J_rec, ~, params_rec, h_rec, fc_rec, S_sim_rec, ~, R_ee_mm_rec, ee_rec, ss_rec, mm_rec] = analyze_ising_model(ev_rec_bin, stat_clean, ising_decay, run_ising_grid_search);
        fprintf('   ISING MODEL SOLVED (Lambda=%.3f, Beta=%.1f)...\nSIMULATING MODEL NOW...\n', params_rec.lambda, params_rec.beta);
        % [S_sim_rec, ~, fc_rec] = simulate_ising_mcmc(J_rec, h_rec, params_rec.beta, S_rec_emp, num_ising_samples);
        fprintf('   SIMULATION FINISHED: f_c = %.3f...\n', fc_rec);
    else
        [J_aw, spatial_W, params_aw, h_aw, fc_aw, S_sim_aw, ~, R_ee_mm_aw, ee_aw, ss_aw, mm_aw] = analyze_ising_model(ev_awake, stat_clean, ising_decay, run_ising_grid_search);
        fprintf('   ISING MODEL SOLVED (Lambda=%.3f, Beta=%.1f)...\nSIMULATING MODEL NOW...\n', params_aw.lambda, params_aw.beta);
        % [S_sim_aw, ~, fc_aw] = simulate_ising_mcmc(J_aw, h_aw, params_aw.beta, S_aw_emp, num_ising_samples);
        fprintf('   SIMULATION FINISHED: f_c = %.3f...\n', fc_aw);
        
        fprintf('\n--- DEEP SLEEP MODEL (%s) ---\n', drug);
        fprintf('   SOLVING ISING MODEL...\n');
        [J_an, ~, params_an, h_an, fc_an, S_sim_an, ~, R_ee_mm_an, ee_an, ss_an, mm_an] = analyze_ising_model(ev_anesth, stat_clean, ising_decay, run_ising_grid_search);
        fprintf('   ISING MODEL SOLVED (Lambda=%.3f, Beta=%.1f)...\nSIMULATING MODEL NOW...\n', params_an.lambda, params_an.beta);
        % [S_sim_an, ~, fc_an] = simulate_ising_mcmc(J_an, h_an, params_an.beta, S_an_emp, num_ising_samples);
        fprintf('   SIMULATION FINISHED: f_c = %.3f...\n', fc_an);
        
        fprintf('\n--- RECOVERY MODEL (%s) ---\n', drug);
        fprintf('   SOLVING ISING MODEL...\n');
        [J_rec, ~, params_rec, h_rec, fc_rec, S_sim_rec, ~, R_ee_mm_rec, ee_rec, ss_rec, mm_rec] = analyze_ising_model(ev_recovery, stat_clean, ising_decay, run_ising_grid_search);
        fprintf('   ISING MODEL SOLVED (Lambda=%.3f, Beta=%.1f)...\nSIMULATING MODEL NOW...\n', params_rec.lambda, params_rec.beta);
        % [S_sim_rec, ~, fc_rec] = simulate_ising_mcmc(J_rec, h_rec, params_rec.beta, S_rec_emp, num_ising_samples);
        fprintf('   SIMULATION FINISHED: f_c = %.3f...\n', fc_rec);
    end


    % -----------------------------------------------------------------
    % Calculate Simulated Firing Rates for Plotting
    % -----------------------------------------------------------------
    % Convert the Ising model's {-1, 1} output back to {0, 1}
    sim_bin_aw  = (S_sim_aw + 1) / 2;
    sim_bin_an  = (S_sim_an + 1) / 2;
    sim_bin_rec = (S_sim_rec + 1) / 2;

    if analyze_binned
        sim_aw_rate = mean(sim_bin_aw, 2) / bin_size;
        sim_an_rate = mean(sim_bin_an, 2) / bin_size;
        sim_rec_rate = mean(sim_bin_rec, 2) / bin_size;
    else
        sim_aw_rate = mean(sim_bin_aw, 2) * frame_rate;
        sim_an_rate = mean(sim_bin_an, 2) * frame_rate;
        sim_rec_rate = mean(sim_bin_rec, 2) * frame_rate;
    end
    
    %% 2H. Latent State Inference (Restricted Boltzmann Machine)
    num_hidden_units = 10; 
    rbm_iters = 500;
    num_rbm_samples = 10000;
    
    fprintf('\n--- EXTRACTING & VALIDATING LATENT STATES (RBM) ---\n');
    if analyze_binned
        % --- AWAKE ---
        fprintf('\n   AWAKE (%s):\n', drug);
        [W_aw, a_aw, b_aw, H_aw] = analyze_rbm(ev_aw_bin, num_hidden_units, rbm_iters);
        [v_sim_aw, fc_rbm_aw, mae_J_aw, mae_rate_aw] = simulate_rbm_mcmc(W_aw, a_aw, b_aw, ev_aw_bin, num_rbm_samples);
        
        % --- DEEP SLEEP ---
        fprintf('\n   DEEP SLEEP (%s):\n', drug);
        [W_an, a_an, b_an, H_an] = analyze_rbm(ev_an_bin, num_hidden_units, rbm_iters);
        [v_sim_an, fc_rbm_an, mae_J_an, mae_rate_an] = simulate_rbm_mcmc(W_an, a_an, b_an, ev_an_bin, num_rbm_samples);
        
        % --- RECOVERY ---
        fprintf('\n   RECOVERY (%s):\n', drug);
        [W_rec, a_rec, b_rec, H_rec] = analyze_rbm(ev_rec_bin, num_hidden_units, rbm_iters);
        [v_sim_rec, fc_rbm_rec, mae_J_rec, mae_rate_rec] = simulate_rbm_mcmc(W_rec, a_rec, b_rec, ev_rec_bin, num_rbm_samples);
    else
        % --- AWAKE ---
        fprintf('\n   AWAKE (%s):\n', drug);
        [W_aw, a_aw, b_aw, H_aw] = analyze_rbm(ev_awake, num_hidden_units, rbm_iters);
        [v_sim_aw, fc_rbm_aw, mae_J_aw, mae_rate_aw] = simulate_rbm_mcmc(W_aw, a_aw, b_aw, ev_awake, num_rbm_samples);
        
        % --- DEEP SLEEP ---
        fprintf('\n   DEEP SLEEP (%s):\n', drug);
        [W_an, a_an, b_an, H_an] = analyze_rbm(ev_anesth, num_hidden_units, rbm_iters);
        [v_sim_an, fc_rbm_an, mae_J_an, mae_rate_an] = simulate_rbm_mcmc(W_an, a_an, b_an, ev_anesth, num_rbm_samples);
        
        % --- RECOVERY ---
        fprintf('\n   RECOVERY (%s):\n', drug);
        [W_rec, a_rec, b_rec, H_rec] = analyze_rbm(ev_recovery, num_hidden_units, rbm_iters);
        [v_sim_rec, fc_rbm_rec, mae_J_rec, mae_rate_rec] = simulate_rbm_mcmc(W_rec, a_rec, b_rec, ev_recovery, num_rbm_samples);
    end

    %% 2I. Thermodynamic Analysis
    fprintf('\n--- CALCULATING THERMODYNAMICS (%s, EMPIRICAL) ---\n', drug);
    
    if analyze_binned
        % Calculate for Awake
        [E_aw, C_aw, pdf_E_aw, bins_aw, bins_edges_aw] = analyze_thermodynamics(ev_aw_bin, J_aw, h_aw);
        % [E_aw, C_aw, pdf_E_aw, bins_aw, bins_edges_aw] = analyze_thermodynamics(S_sim_aw, J_aw, h_aw);
        
        % Calculate for Isoflurane
        [E_an, C_an, pdf_E_an, bins_an, bins_edges_an] = analyze_thermodynamics(ev_an_bin, J_an, h_an);
        % [E_an, C_an, pdf_E_an, bins_an, bins_edges_an] = analyze_thermodynamics(S_sim_an, J_an, h_an);
        
        % Calculate for Recovery
        [E_rec, C_rec, pdf_E_rec, bins_rec, bins_edges_rec] = analyze_thermodynamics(ev_rec_bin, J_rec, h_rec);
        % [E_rec, C_rec, pdf_E_rec, bins_rec, bins_edges_rec] = analyze_thermodynamics(S_sim_rec, J_rec, h_rec);
    else
        % Calculate for Awake
        [E_aw, C_aw, pdf_E_aw, bins_aw, bins_edges_aw] = analyze_thermodynamics(ev_awake, J_aw, h_aw);
        % [E_aw, C_aw, pdf_E_aw, bins_aw, bins_edges_aw] = analyze_thermodynamics(S_sim_aw, J_aw, h_aw);
        
        % Calculate for Isoflurane
        [E_an, C_an, pdf_E_an, bins_an, bins_edges_an] = analyze_thermodynamics(ev_anesth, J_an, h_an);
        % [E_an, C_an, pdf_E_an, bins_an, bins_edges_an] = analyze_thermodynamics(S_sim_an, J_an, h_an);
        
        % Calculate for Recovery
        [E_rec, C_rec, pdf_E_rec, bins_rec, bins_edges_rec] = analyze_thermodynamics(ev_recovery, J_rec, h_rec);
        % [E_rec, C_rec, pdf_E_rec, bins_rec, bins_edges_rec] = analyze_thermodynamics(S_sim_rec, J_rec, h_rec);
    end

    fprintf('   Specific Heat (%s) -> Awake: %.3f | Anesth: %.3f | Rec: %.3f\n', drug, C_aw, C_an, C_rec);


    %% 2J. Directed Connectivity: Dynamical Differential Covariance (Chen et al, 2022)
    fprintf('\n--- COMPUTING DIRECTED CONNECTIVITY (DDC) ---\n');
    
    % The 2022 paper notes the ReLU threshold can be optimized, often 
    % set between the 5th and 95th percentile of the z-scored data.
    % We will use 0 as a baseline for z-scored data (retaining above-average activity).
    relu_thresh = 0; 
    tau = 0.4;
    
   if analyze_binned
        % W(i, j) indicates the directed connection strength from neuron j to neuron i.
        fprintf('   Solving DDC for Awake...\n');
        [W_ddc_aw, F_sim_aw, R2_ddc_aw, MSE_ddc_aw]  = analyze_ddc(F_aw_bin, frame_rate, relu_thresh, tau);
        
        fprintf('   Solving DDC for Deep Sleep...\n');
        [W_ddc_an, F_sim_an, R2_ddc_an, MSE_ddc_an]  = analyze_ddc(F_an_bin, frame_rate, relu_thresh, tau);
        
        fprintf('   Solving DDC for Recovery...\n');
        [W_ddc_rec, F_sim_rec, R2_ddc_rec, MSE_ddc_rec] = analyze_ddc(F_rec_bin, frame_rate, relu_thresh, tau);
    else
         % W(i, j) indicates the directed connection strength from neuron j to neuron i.
        fprintf('   Solving DDC for Awake...\n');
        [W_ddc_aw, F_sim_aw, R2_ddc_aw, MSE_ddc_aw]  = analyze_ddc(F_awake, frame_rate, relu_thresh, tau);
        
        fprintf('   Solving DDC for Deep Sleep...\n');
        [W_ddc_an, F_sim_an, R2_ddc_an, MSE_ddc_an]  = analyze_ddc(F_anesth, frame_rate, relu_thresh, tau);
        
        fprintf('   Solving DDC for Recovery...\n');
        [W_ddc_rec, F_sim_rec, R2_ddc_rec, MSE_ddc_rec] = analyze_ddc(F_recovery, frame_rate, relu_thresh, tau);
    end
    
    %% 2K. Minimax Entropy Tree Model (Lynn et al., 2025)
    % Solves exact J and h arrays without requiring iterative MCMC simulation[cite: 23].
    
    fprintf('\n--- SOLVING EXACT TREE-BASED ISING MODELS (%s) ---\n', drug);
    
    fprintf('   Solving Awake Tree...\n');
    [J_tree_aw, h_tree_aw, tree_aw, I_aw, F_sim_tree_aw, fc_tree_aw]        = analyze_tree_ising(ev_aw_bin);
    
    fprintf('   Solving Deep Sleep Tree...\n');
    [J_tree_an, h_tree_an, tree_an, I_an, F_sim_tree_an, fc_tree_an]        = analyze_tree_ising(ev_an_bin);
    
    fprintf('   Solving Recovery Tree...\n');
    [J_tree_rec, h_tree_rec, tree_rec, I_rec, F_sim_tree_rec, fc_tree_rec]  = analyze_tree_ising(ev_rec_bin);


    %% 2L. Hierarchical Network Clustering
    % Hierarchical clustering of awake functional connectivity matrix, either:
    %       - Z_awake:  Fisher-Z trace correlation, OR
    %       - J_aw:     Ising event spin-correlation, OR
    %       - W_ddc_aw: Dynamical differential covariance 

    % [~, sort_network] = sort_network_hierarchy(Z_awake);
    [~, sort_network] = sort_network_hierarchy(J_aw);
    % [~, sort_network] = sort_network_hierarchy(W_ddc_aw);
    
    %% 2M. Save Results to Data Storage
    
    results.(drug).stat_clean                   = stat_clean;
    results.(drug).N                            = N;
    results.(drug).T                            = T;
    
    % 1. Save High-Res (Original) Data safely aside
    results.(drug).highres.F_clean_concat       = F_clean_concat;

    results.(drug).highres.F_awake              = F_awake;
    results.(drug).highres.F_anesth             = F_anesth;
    results.(drug).highres.F_recovery           = F_recovery;

    results.(drug).highres.F_z_awake            = F_z_awake;
    results.(drug).highres.F_z_anesth           = F_z_anesth;
    results.(drug).highres.F_z_recovery         = F_z_recovery;

    results.(drug).highres.F_c_awake            = F_c_awake;
    results.(drug).highres.F_c_anesth           = F_c_anesth;
    results.(drug).highres.F_c_recovery         = F_c_recovery;

    results.(drug).highres.events_awake         = ev_awake;
    results.(drug).highres.events_anesth        = ev_anesth;
    results.(drug).highres.events_recovery      = ev_recovery;
    
    % 2. Save Binned Data as the Primary Pipeline Fields
    results.(drug).F0 = F0;

    results.(drug).F_awake                      = F_aw_bin;
    results.(drug).F_anesth                     = F_an_bin;
    results.(drug).F_recovery                   = F_rec_bin;
    results.(drug).F_z_awake                    = F_z_aw_bin;
    results.(drug).F_z_anesth                   = F_z_an_bin;
    results.(drug).F_z_recovery                 = F_z_rec_bin;

    % ***  ONLY IF USING OASIS ***
    % results.(drug).oasis.C_sm_aw = C_sm_aw;
    % results.(drug).oasis.C_dn_aw = C_dn_aw;
    % results.(drug).oasis.C_sm_an = C_sm_an;
    % results.(drug).oasis.C_dn_an = C_dn_an;
    % results.(drug).oasis.C_sm_rec = C_sm_rec;
    % results.(drug).oasis.C_dn_rec = C_dn_rec;
    
    % Metrics
    results.(drug).metrics.awake_skew           = skew_awake;
    results.(drug).metrics.anesth_skew          = skew_anesth;
    results.(drug).metrics.rec_skew             = skew_recovery;
    
    % Coactivity 
    results.(drug).Z_awake                      = Z_awake;
    results.(drug).Z_anesth                     = Z_anesth;
    results.(drug).Z_recovery                   = Z_recovery;
    
    results.(drug).splithalf.Z_aw_1             = Z_aw_1;
    results.(drug).splithalf.Z_aw_2             = Z_aw_2;
    results.(drug).splithalf.Z_an_1             = Z_an_1;
    results.(drug).splithalf.Z_an_2             = Z_an_2;
    results.(drug).splithalf.Z_rec_1            = Z_rec_1;
    results.(drug).splithalf.Z_rec_2            = Z_rec_2;

    results.(drug).splithalf.FR_aw_1            = FR_aw_1;
    results.(drug).splithalf.FR_aw_2            = FR_aw_2;
    results.(drug).splithalf.FR_an_1            = FR_an_1;
    results.(drug).splithalf.FR_an_2            = FR_an_2;
    results.(drug).splithalf.FR_rec_1           = FR_rec_1;
    results.(drug).splithalf.FR_rec_2           = FR_rec_2;
    
    % Events & Rates
    results.(drug).events.awake                 = ev_aw_bin;
    results.(drug).events.anesth                = ev_an_bin;
    results.(drug).events.recovery              = ev_rec_bin;
    
    results.(drug).rates.awake                  = rate_awake;
    results.(drug).rates.anesth                 = rate_anesth;
    results.(drug).rates.recovery               = rate_recovery;
    
    % Avalanches
    results.(drug).avalanches.awake.sizes       = sizes_aw;
    results.(drug).avalanches.awake.durations   = dur_aw;
    results.(drug).avalanches.awake.theta       = theta_aw;
    
    results.(drug).avalanches.anesth.sizes      = sizes_an;
    results.(drug).avalanches.anesth.durations  = dur_an;
    results.(drug).avalanches.anesth.theta      = theta_an;
    
    results.(drug).avalanches.recovery.sizes    = sizes_rec;
    results.(drug).avalanches.recovery.durations= dur_rec;
    results.(drug).avalanches.recovery.theta    = theta_rec;
    
    % Ising Model (Functional Coupling J Matrices & Parameters)
    results.(drug).ising.spatial_prior          = spatial_W;
    
    results.(drug).ising.awake.J                = J_aw;
    results.(drug).ising.awake.params           = params_aw;
    results.(drug).ising.awake.S_sim            = S_sim_aw;
    results.(drug).ising.awake.fc               = fc_aw;
    
    results.(drug).ising.anesth.J               = J_an;
    results.(drug).ising.anesth.params          = params_an;
    results.(drug).ising.anesth.S_sim           = S_sim_an;
    results.(drug).ising.anesth.fc              = fc_an;
    
    results.(drug).ising.recovery.J             = J_rec;
    results.(drug).ising.recovery.params        = params_rec;
    results.(drug).ising.recovery.S_sim         = S_sim_rec;
    results.(drug).ising.recovery.fc            = fc_rec;

    % Calculate simulated event rate (Hz) using the 30 Hz frame rate
    results.(drug).ising.rates.sim_awake        = sim_aw_rate;
    results.(drug).ising.rates.sim_anesth       = sim_an_rate;
    results.(drug).ising.rates.sim_recovery     = sim_rec_rate;

    % Restricted Boltzman Machine Model (Weights Matrices & Simulation Results)
    % RBM: Awake Storage
    results.(drug).rbm.awake.W                  = W_aw;
    results.(drug).rbm.awake.a                  = a_aw; 
    results.(drug).rbm.awake.b                  = b_aw; 
    results.(drug).rbm.awake.H_probs            = H_aw;
    results.(drug).rbm.awake.v_sim              = v_sim_aw;
    results.(drug).rbm.awake.fc                 = fc_rbm_aw;
    results.(drug).rbm.awake.mae_J              = mae_J_aw;
    results.(drug).rbm.awake.mae_rate           = mae_rate_aw;
    
    % RBM: Anesthesia Storage
    results.(drug).rbm.anesth.W                 = W_an;
    results.(drug).rbm.anesth.a                 = a_an;
    results.(drug).rbm.anesth.b                 = b_an;
    results.(drug).rbm.anesth.H_probs           = H_an;
    results.(drug).rbm.anesth.v_sim             = v_sim_an;
    results.(drug).rbm.anesth.fc                = fc_rbm_an;
    results.(drug).rbm.anesth.mae_J             = mae_J_an;
    results.(drug).rbm.anesth.mae_rate          = mae_rate_an;
    
    % RBM: Recovery Storage
    results.(drug).rbm.recovery.W               = W_rec;
    results.(drug).rbm.recovery.a               = a_rec;
    results.(drug).rbm.recovery.b               = b_rec;
    results.(drug).rbm.recovery.H_probs         = H_rec;
    results.(drug).rbm.recovery.v_sim           = v_sim_rec;
    results.(drug).rbm.recovery.fc              = fc_rbm_rec;
    results.(drug).rbm.recovery.mae_J           = mae_J_rec;
    results.(drug).rbm.recovery.mae_rate        = mae_rate_rec;

    % Thermodynamics
    results.(drug).thermo.awake.E               = E_aw;
    results.(drug).thermo.awake.C               = C_aw;
    results.(drug).thermo.awake.pdf_E           = pdf_E_aw;
    results.(drug).thermo.awake.bins            = bins_aw;
    results.(drug).thermo.awake.edges           = bins_edges_aw;
    
    results.(drug).thermo.anesth.E              = E_an;
    results.(drug).thermo.anesth.C              = C_an;
    results.(drug).thermo.anesth.pdf_E          = pdf_E_an;
    results.(drug).thermo.anesth.bins           = bins_an;
    results.(drug).thermo.awake.edges           = bins_edges_an;
    
    results.(drug).thermo.recovery.E            = E_rec;
    results.(drug).thermo.recovery.C            = C_rec;
    results.(drug).thermo.recovery.pdf_E        = pdf_E_rec;
    results.(drug).thermo.recovery.bins         = bins_rec;
    results.(drug).thermo.awake.edges           = bins_edges_rec;

    % Dynamic Differential Covariance Model
    results.(drug).ddc.awake.W                  = W_ddc_aw;
    results.(drug).ddc.awake.F_sim              = F_sim_aw;
    results.(drug).ddc.awake.R2                 = R2_ddc_aw;
    results.(drug).ddc.awake.MSE                = MSE_ddc_aw;

    results.(drug).ddc.anesth.W                 = W_ddc_an;
    results.(drug).ddc.anesth.F_sim             = F_sim_an;
    results.(drug).ddc.anesth.R2                = R2_ddc_an;
    results.(drug).ddc.anesth.MSE               = MSE_ddc_an;
    
    results.(drug).ddc.recovery.W               = W_ddc_rec;
    results.(drug).ddc.recovery.F_sim           = F_sim_rec;
    results.(drug).ddc.recovery.R2              = R2_ddc_rec;
    results.(drug).ddc.recovery.MSE             = MSE_ddc_rec;

    % Tree-Ising Model
    results.(drug).ising_tree.awake.J           = J_tree_aw;
    results.(drug).ising_tree.awake.h           = h_tree_aw;
    results.(drug).ising_tree.awake.tree        = tree_aw;
    results.(drug).ising_tree.awake.MI          = I_aw;
    results.(drug).ising_tree.awake.F_sim       = F_sim_tree_aw;
    results.(drug).ising_tree.awake.fc          = fc_tree_aw;
    
    results.(drug).ising_tree.anesth.J          = J_tree_an;
    results.(drug).ising_tree.anesth.h          = h_tree_an;
    results.(drug).ising_tree.anesth.tree       = tree_an;
    results.(drug).ising_tree.anesth.MI         = I_an;
    results.(drug).ising_tree.anesth.F_sim      = F_sim_tree_an;
    results.(drug).ising_tree.anesth.fc         = fc_tree_an;
    
    results.(drug).ising_tree.recovery.J        = J_tree_rec;
    results.(drug).ising_tree.recovery.h        = h_tree_rec;
    results.(drug).ising_tree.recovery.tree     = tree_rec;
    results.(drug).ising_tree.recovery.MI       = I_rec;
    results.(drug).ising_tree.recovery.F_sim    = F_sim_tree_rec;
    results.(drug).ising_tree.recovery.fc       = fc_tree_rec;

    % Model Validation
    results.(drug).validation.awake.ee          = ee_aw;
    results.(drug).validation.anesth.ee         = ee_an;
    results.(drug).validation.recovery.ee       = ee_rec;

    results.(drug).validation.awake.ss          = ss_aw;
    results.(drug).validation.anesth.ss         = ss_an;
    results.(drug).validation.recovery.ss       = ss_rec;

    results.(drug).validation.awake.mm          = mm_aw;
    results.(drug).validation.anesth.mm         = mm_an;
    results.(drug).validation.recovery.mm       = mm_rec;

    results.(drug).validation.awake.R_ee_mm     = R_ee_mm_aw;
    results.(drug).validation.anesth.R_ee_mm    = R_ee_mm_an;
    results.(drug).validation.recovery.R_ee_mm  = R_ee_mm_rec;
    
    % Sorting Indices
    results.(drug).sort_idx.network             = sort_network;
    results.(drug).sort_idx.rates               = sort_rates;
    results.(drug).sort_idx.peak_time           = sort_peak_time;
end

%% 3. Validation Metrics
fprintf('\nRendering validation metrics...\n');
% plot_signal_skewness(results, sessions);

%% 4. Within-Day State Transitions & Controls
fprintf('Rendering within-day state scatter plots and hierarchies...\n');

% plot_splithalf_scatter(results, sessions);
plot_within_day_hierarchy(results, sessions);
plot_sorted_traces(results, sessions);
plot_firing_rates(results, sessions);
plot_spike_rasters(results, sessions);


fprintf('Rendering avalanche scaling...\n');
plot_avalanche_scaling(results, sessions);

% Energy landscape + specific heat capacity comparisons
fprintf('Rendering thermodynamic energy landscapes...\n')
plot_thermodynamics(results, sessions);

% Extract variables for Isoflurane Awake Day
traces = results.keta.highres.F_awake;
% traces = results.keta.highres.F_c_awake;
events = results.keta.highres.events_awake;
% traces = results.keta.F_awake;
% events = results.keta.events.awake;
sort_idx = results.keta.sort_idx.peak_time;

% Stacked trace/event visualization
fprintf('Rendering stacked traces and events...\n')
plot_trace_event_stack(traces, events, sort_idx);

% RBM hidden layer weights heatmap
% plot_rbm_results(results, sessions);

% Print Ising model fit and optimal hyperparameters to log
print_summary(results, sessions);


fprintf('Analysis complete.\n');