% anesthesia_analysis.m
% Master pipeline for Ca2+ imaging network analysis (Formozov et al., 2022 Transition State).

close all;
clear;

%% 1. Configuration
cfg.base_dir        = '/Users/nilesbabin/Documents/Research/lab work/Leow Lab/anesthesia/Anesthesia_CA1/Anesthesia/calcium_imaging_transition_state/concatenated';
cfg.meta_path       = '/Users/nilesbabin/Documents/Research/lab work/Leow Lab/anesthesia/Anesthesia_CA1/meta_data/meta_recordings_transition_state.csv';
cfg.mouse_id        = '8235';
cfg.sessions        = {'isoflurane', 'MMF', 'keta'};

cfg.neuropil_factor = 0.7;
cfg.frame_rate      = 30;       % Raw acquisition FPS (Hz)
cfg.analyze_binned  = true;     % Run models on time-binned data
cfg.bin_size        = 1 / 10;   % Seconds per bin (10 Hz when binned)

% Event extraction: 'cascade_peaks' | 'cascade_discrete' | 'zscore_peaks' | 'oasis'
cfg.event_method    = 'cascade_peaks';
cfg.event_opts      = struct('height', exp(-1), 'distance', 10, 'prominence', exp(-1), ...
                             'frame_rate', cfg.frame_rate, 'smoothing', 0.050);

% Analytical model parameters & toggles
cfg.run_ising             = true;
cfg.run_ising_grid_search = false;   % Also sweep spatial prior lambda_sp alongside L2 CV
cfg.ising_decay           = 100;
cfg.num_ising_samples     = 10000;

cfg.run_rbm               = true;
cfg.num_hidden_units      = 10;
cfg.rbm_epochs            = 200;     % Centered mini-batch PCD-5 epochs
cfg.num_rbm_samples       = 10000;

cfg.run_ddc               = true;
cfg.ddc_relu_thresh       = 0;       % Applied on per-neuron zero-median z-scored traces
cfg.ddc_tau               = 0.4;

cfg.run_tree_ising        = true;
cfg.hierarchy_source      = 'ising'; % 'ising' | 'coactivity' | 'ddc' | 'tree'

% Optional plots & persistence
cfg.plot_diagnostics      = false;   % Skewness, split-half, state scatter, RBM weights
cfg.save_results          = true;

eff_fps = cfg.frame_rate;
if cfg.analyze_binned
    eff_fps = 1 / cfg.bin_size;
end

results = struct();
results.params = struct('bin_size', cfg.bin_size, 'frame_rate', cfg.frame_rate, ...
                        'eff_fps', eff_fps, 'cfg', cfg);

opts = detectImportOptions(cfg.meta_path);
opts.VariableNamingRule = 'preserve';
T_meta = readtable(cfg.meta_path, opts);

states      = {'awake', 'anesth', 'recovery'};
short_names = {'aw', 'an', 'rec'};
skew_names  = {'awake_skew', 'anesth_skew', 'rec_skew'};

%% 2. Process Each Drug Session
for s = 1:numel(cfg.sessions)
    drug = cfg.sessions{s};
    fprintf('\nLoading concatenated session: %s...\n', drug);

    matched = dir(fullfile(cfg.base_dir, cfg.mouse_id, sprintf('*_GCaMP6f_%s_%s', cfg.mouse_id, drug)));
    if isempty(matched)
        warning('Folder not found for %s. Skipping.', drug);
        continue;
    end
    suite2p_path = fullfile(cfg.base_dir, cfg.mouse_id, matched(1).name, 'suite2p', 'plane0');

    % 2A. Load & preprocess Suite2p traces + ROI metadata
    [F_clean_concat, F0, keep_mask, stat_clean] = preprocess_traces(suite2p_path, cfg.neuropil_factor);

    cascade_file = fullfile(suite2p_path, 'cascade_spike_probabilities.mat');
    has_cascade  = isfile(cascade_file);
    if has_cascade
        tmp = load(cascade_file, 'spike_prob');
        F_cascade_concat = tmp.spike_prob(keep_mask, :);
        F_cascade_concat(isnan(F_cascade_concat)) = 0;
    elseif startsWith(cfg.event_method, 'cascade')
        error('Missing %s required for event_method="%s". Run get_events_cascade.py first.', ...
            cascade_file, cfg.event_method);
    end

    % 2B. Extract state bounds and slice high-resolution traces
    [b_aw, b_an, b_rec] = extract_session_frames(T_meta, cfg.mouse_id, drug);
    bounds = {b_aw, b_an, b_rec};

    F_z_concat = zscore(F_clean_concat, 0, 'all');
    N = size(F_clean_concat, 1);

    res = struct();
    res.stat_clean = stat_clean;
    res.N          = N;
    res.T          = diff(b_aw) + 1;
    res.F0         = F0;
    res.highres.F_clean_concat = F_clean_concat;

    % 2C. Per-state slicing, event extraction, rebinning, and network modeling
    for st = 1:3
        sname = states{st};
        sh    = short_names{st};
        idx   = bounds{st}(1):bounds{st}(2);

        F_hr   = F_clean_concat(:, idx);
        F_z_hr = F_z_concat(:, idx);
        F_z_hr = F_z_hr - median(F_z_hr, 2);

        res.highres.(['F_' sname])   = F_hr;
        res.highres.(['F_z_' sname]) = F_z_hr;

        if has_cascade
            F_c_hr = F_cascade_concat(:, idx);
            res.highres.(['F_c_' sname]) = F_c_hr;
        end

        % Event extraction
        switch lower(cfg.event_method)
            case {'cascade_peaks', 'cascade_discrete'}
                ev_hr = extract_events(F_c_hr, cfg.event_method, cfg.event_opts);
            case 'zscore_peaks'
                ev_hr = extract_events(F_z_hr, 'zscore_peaks', cfg.event_opts);
            case 'oasis'
                [ev_hr, oasis_aux] = extract_events(F_hr, 'oasis', cfg.event_opts);
                res.oasis.(sname) = oasis_aux;
        end
        res.highres.(['events_' sname]) = ev_hr;

        % Rebin data
        F_bin   = rebin_data(F_hr,   cfg.frame_rate, cfg.bin_size, 'mean');
        F_z_bin = rebin_data(F_z_hr, cfg.frame_rate, cfg.bin_size, 'mean');
        ev_bin  = rebin_data(ev_hr,  cfg.frame_rate, cfg.bin_size, 'binary');

        res.(['F_' sname])   = F_bin;
        res.(['F_z_' sname]) = F_z_bin;
        res.events.(sname)   = ev_bin;

        % Select active resolution (binned vs high-res)
        if cfg.analyze_binned
            F_use  = F_bin;
            ev_use = ev_bin;
        else
            F_use  = F_hr;
            ev_use = ev_hr;
        end
        dur_sec = size(ev_use, 2) / eff_fps;

        % Skewness & Firing Rates
        res.metrics.(skew_names{st}) = skewness(F_use, 0, 2);
        res.rates.(sname)            = sum(ev_use, 2) / dur_sec;

        % Coactivity & Split-Half Validation
        [~, Z_mat] = analyze_coactivity(F_bin);
        res.(['Z_' sname]) = Z_mat;

        mid_f = floor(size(F_bin, 2) / 2);
        [~, res.splithalf.(['Z_' sh '_1'])] = analyze_coactivity(F_bin(:, 1:mid_f));
        [~, res.splithalf.(['Z_' sh '_2'])] = analyze_coactivity(F_bin(:, mid_f+1:end));

        mid_e = floor(size(ev_use, 2) / 2);
        res.splithalf.(['FR_' sh '_1']) = sum(ev_use(:, 1:mid_e), 2) / (mid_e / eff_fps);
        res.splithalf.(['FR_' sh '_2']) = sum(ev_use(:, mid_e+1:end), 2) / ((size(ev_use, 2) - mid_e) / eff_fps);

        % Avalanches + Criticality Metrics (Capek et al., 2023 + MR Branching Ratio)
        [av_sz, av_dur, av_frames, av_theta, av_stats] = analyze_avalanches(ev_use);
        res.avalanches.(sname) = struct('sizes', av_sz, 'durations', av_dur, ...
                                        'frames', av_frames, 'theta', av_theta, 'stats', av_stats);

        % Pairwise Ising Model (L2-Regularized Symmetric PLM) + Thermodynamics
        if cfg.run_ising
            fprintf('\n--- %s ISING MODEL (PLM, %s) ---\n', upper(sname), drug);
            [J, W_sp, ising_p, h, fc, S_sim, R_ss, R_mm, ee, ss, mm, is_met] = analyze_ising_model( ...
                ev_use, stat_clean, cfg.ising_decay, cfg.run_ising_grid_search, cfg.num_ising_samples);

            if st == 1, res.ising.spatial_prior = W_sp; end
            res.ising.(sname) = struct('J', J, 'h', h, 'params', ising_p, 'S_sim', S_sim, ...
                                       'fc', fc, 'fc_cov', is_met.fc_cov, 'js_pk', is_met.js_pk);
            res.ising.rates.(['sim_' sname]) = mean((S_sim + 1) / 2, 2) * eff_fps;
            res.validation.(sname) = struct('ee', ee, 'ss', ss, 'mm', mm, ...
                                            'R_ee_ss', R_ss, 'R_ee_mm', R_mm, ...
                                            'fc_cov', is_met.fc_cov, 'js_pk', is_met.js_pk);

            [E_ts, C_val, pdf_E, bins_E, edges_E, th_ext] = analyze_thermodynamics(2 * ev_use - 1, J, h, ising_p.beta, 'ising');
            res.thermo.(sname) = struct('E', E_ts, 'C', C_val, 'C_indep', th_ext.C_indep, ...
                                        'delta_C', th_ext.delta_C, ...
                                        'pdf_E', pdf_E, 'bins', bins_E, 'edges', edges_E);
        end

        % Restricted Boltzmann Machine (Centered Mini-Batch PCD-5)
        if cfg.run_rbm
            fprintf('\n--- %s RBM (%s) ---\n', upper(sname), drug);
            [W_rbm, a_rbm, b_rbm, H_rbm, rbm_sim] = analyze_rbm( ...
                ev_use, cfg.num_hidden_units, cfg.rbm_epochs, 0.02, cfg.num_rbm_samples);
            res.rbm.(sname) = struct('W', W_rbm, 'a', a_rbm, 'b', b_rbm, 'H_probs', H_rbm, ...
                                     'v_sim', rbm_sim.v_sim, 'fc', rbm_sim.fc, ...
                                     'fc_cov', rbm_sim.fc_cov, 'js_pk', rbm_sim.js_pk, ...
                                     'mae_J', rbm_sim.mae_J, 'mae_rate', rbm_sim.mae_rate);
        end

        % Directed Connectivity (Z-Scored, Savitzky-Golay, Ridge-CV DDC)
        if cfg.run_ddc
            fprintf('\n--- %s DDC (%s) ---\n', upper(sname), drug);
            [W_ddc, F_sim, R2_ddc, MSE_ddc, gamma_ddc] = analyze_ddc( ...
                F_use, eff_fps, cfg.ddc_relu_thresh, cfg.ddc_tau, true);
            res.ddc.(sname) = struct('W', W_ddc, 'F_sim', F_sim, 'R2', R2_ddc, ...
                                     'MSE', MSE_ddc, 'gamma', gamma_ddc);
        end

        % Exact Minimax Entropy Tree-Ising (Lynn et al., 2025) + Exact BP C(T) Sweep
        if cfg.run_tree_ising
            fprintf('\n--- %s TREE-ISING (%s) ---\n', upper(sname), drug);
            [J_tr, h_tr, adj_tr, MI_tr, F_sim_tr, fc_tr, tr_met, tr_edges] = analyze_tree_ising( ...
                ev_use, cfg.num_ising_samples);
            res.ising_tree.(sname) = struct('J', J_tr, 'h', h_tr, 'tree', adj_tr, 'edges', tr_edges, ...
                                            'MI', MI_tr, 'F_sim', F_sim_tr, 'fc', fc_tr, ...
                                            'fc_cov', tr_met.fc_cov, 'js_pk', tr_met.js_pk);

            [Et, Ct, pdft, binst, edgest, tr_th] = analyze_thermodynamics( ...
                ev_use, J_tr, h_tr, 1.0, 'ising_01', tr_edges);
            res.thermo_tree.(sname) = struct('E', Et, 'C', Ct, 'C_indep', tr_th.C_indep, ...
                                             'delta_C', tr_th.delta_C, 'pdf_E', pdft, ...
                                             'bins', binst, 'edges', edgest, ...
                                             'T_grid', tr_th.T_grid, 'C_curve', tr_th.C_curve, ...
                                             'T_star', tr_th.T_star, 'C_exact_T1', tr_th.C_exact_T1);
        end
    end

    % 2D. Sorting Indices (anchored to Awake state)
    [~, sort_rates] = sort(res.rates.awake, 'descend');
    [~, peak_times] = max(res.F_z_awake, [], 2);
    [~, sort_peak]  = sort(peak_times, 'ascend');

    hier_src = lower(cfg.hierarchy_source);
    if strcmp(hier_src, 'ising') && cfg.run_ising
        M_hier = res.ising.awake.J;
    elseif strcmp(hier_src, 'ddc') && cfg.run_ddc
        M_hier = res.ddc.awake.W;
    elseif strcmp(hier_src, 'tree') && cfg.run_tree_ising
        M_hier = res.ising_tree.awake.J;
    else
        hier_src = 'coactivity';
        M_hier = res.Z_awake;
    end
    [~, sort_net] = sort_network_hierarchy(M_hier);

    res.sort_idx = struct('network', sort_net, 'rates', sort_rates, 'peak_time', sort_peak);
    results.(drug) = res;
end

%% 3. Persist Results
if cfg.save_results
    mouse_dir = fullfile(cfg.base_dir, cfg.mouse_id);
    if isfolder(mouse_dir)
        out_file = fullfile(mouse_dir, sprintf('results_mouse_%s.mat', cfg.mouse_id));
        fprintf('\nSaving results to %s...\n', out_file);
        save(out_file, 'results', '-v7.3');
    end
end

%% 4. Visualization & Summary
active = plot_utils.active_sessions(results, cfg.sessions);
if ~isempty(active)
    fprintf('\nRendering visualizations...\n');
    plot_within_day_hierarchy(results, active, hier_src);
    plot_activity_heatmaps(results, active, 'both');
    plot_firing_rates(results, active);
    plot_avalanches(results, active);
    if cfg.run_ising || cfg.run_tree_ising
        plot_thermodynamics(results, active);
    end

    stack_drug = active{end};
    plot_trace_event_stack(results.(stack_drug).highres.F_awake, ...
                           results.(stack_drug).highres.events_awake, ...
                           results.(stack_drug).sort_idx.peak_time);

    if cfg.plot_diagnostics
        plot_signal_skewness(results, active);
        plot_coactivity_scatter(results, active, 'splithalf');
        plot_coactivity_scatter(results, active, 'state');
        if cfg.run_rbm, plot_rbm_results(results, active); end
    end

    print_summary(results, active);
end

fprintf('\nAnalysis complete.\n');