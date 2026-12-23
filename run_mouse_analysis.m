function [results, meta, from_cache] = run_mouse_analysis(mouse_id, T_meta, cfg, dirs, param_hash, cfg_sig)
% RUN_MOUSE_ANALYSIS - Runs (or loads from parameter-matched cache) the full
% multi-drug, multi-state analytical pipeline for a single mouse.
% Automatically fetches DataLad phantom files if enabled, and never caches
% empty-session runs.

    mouse_id = char(string(mouse_id));
    cache_path = cache_utils.mouse_cache_path(dirs, mouse_id, param_hash);

    [hit, payload] = cache_utils.load_if_cached(cache_path, param_hash, cfg.force_recompute);
    if hit
        fprintf('\n[CACHE HIT] Mouse %s (hash %s) loaded from:\n  %s\n', mouse_id, param_hash, cache_path);
        results    = payload.results;
        meta       = payload.meta;
        from_cache = true;
        return;
    end

    from_cache = false;
    fprintf('\n################################################################################\n');
    fprintf(' RUNNING ANALYSIS FOR MOUSE %s (param hash: %s)\n', mouse_id, param_hash);
    fprintf('################################################################################\n');

    eff_fps = cfg.frame_rate;
    if cfg.analyze_binned
        eff_fps = 1 / cfg.bin_size;
    end
    av_fps = min(cfg.frame_rate, 1 / cfg.avalanche_bin_size);

    dl_opts = struct('auto_get', true, 'cmd', '');
    if isfield(cfg, 'auto_datalad_get'), dl_opts.auto_get = logical(cfg.auto_datalad_get); end
    if isfield(cfg, 'datalad_cmd'),      dl_opts.cmd      = cfg.datalad_cmd; end
    drop_after = isfield(cfg, 'datalad_drop_after') && logical(cfg.datalad_drop_after);

    results = struct();
    results.params = struct('mouse_id', mouse_id, 'bin_size', cfg.bin_size, ...
                            'avalanche_bin_size', cfg.avalanche_bin_size, ...
                            'frame_rate', cfg.frame_rate, 'eff_fps', eff_fps, ...
                            'av_fps', av_fps, 'param_hash', param_hash, 'cfg', cfg);

    states      = {'awake', 'anesth', 'recovery'};
    short_names = {'aw', 'an', 'rec'};
    skew_names  = {'awake_skew', 'anesth_skew', 'rec_skew'};
    sessions_found = {};
    fetched_for_mouse = {};

    for s = 1:numel(cfg.sessions)
        drug = cfg.sessions{s};
        fprintf('\nLoading concatenated session: Mouse %s | %s...\n', mouse_id, drug);

        matched = dir(fullfile(cfg.base_dir, mouse_id, sprintf('*_GCaMP6f_%s_%s', mouse_id, drug)));
        if isempty(matched)
            warning('Mouse %s: Folder not found for %s. Skipping.', mouse_id, drug);
            continue;
        end
        suite2p_path = fullfile(cfg.base_dir, mouse_id, matched(1).name, 'suite2p', 'plane0');

        % Check CASCADE file BEFORE triggering heavy Suite2p downloads if CASCADE is required
        cascade_file = fullfile(suite2p_path, 'cascade_spike_probabilities.mat');
        has_cascade  = isfile(cascade_file);
        if ~has_cascade && startsWith(lower(cfg.event_method), 'cascade')
            warning('Mouse %s (%s): Missing %s. Run `python3 get_events_cascade.py --all-mice` first. Skipping session.', ...
                mouse_id, drug, cascade_file);
            continue;
        end

        % 1. Load & preprocess Suite2p traces + ROI metadata (auto-fetching DataLad phantoms)
        try
            [F_clean_concat, F0, keep_mask, stat_clean, fetched_s] = ...
                preprocess_traces(suite2p_path, cfg.neuropil_factor, dl_opts);
            fetched_for_mouse = [fetched_for_mouse, fetched_s]; %#ok<AGROW>
        catch ME
            warning('Mouse %s (%s): %s Skipping session.', mouse_id, drug, ME.message);
            continue;
        end

        if has_cascade
            tmp = load(cascade_file, 'spike_prob');
            F_cascade_concat = tmp.spike_prob(keep_mask, :);
            F_cascade_concat(isnan(F_cascade_concat)) = 0;
        end

        % 2. Extract state bounds
        try
            [b_aw, b_an, b_rec] = extract_session_frames(T_meta, mouse_id, drug);
        catch ME
            warning('Mouse %s (%s): %s Skipping session.', mouse_id, drug, ME.message);
            continue;
        end
        bounds = {b_aw, b_an, b_rec};

        F_z_concat = zscore(F_clean_concat, 0, 'all');
        N = size(F_clean_concat, 1);

        res = struct();
        res.stat_clean = stat_clean;
        res.N          = N;
        res.T          = diff(b_aw) + 1;
        res.F0         = F0;

        % 3. Per-state slicing, event extraction, rebinning, and network modeling
        for st = 1:3
            sname = states{st};
            sh    = short_names{st};
            idx   = bounds{st}(1):bounds{st}(2);

            F_hr   = F_clean_concat(:, idx);
            F_z_hr = F_z_concat(:, idx);
            F_z_hr = F_z_hr - median(F_z_hr, 2);

            res.highres.(['F_' sname])   = F_hr;
            res.highres.(['F_z_' sname]) = F_z_hr;

            F_c_hr = [];
            if has_cascade
                F_c_hr = F_cascade_concat(:, idx);
                res.highres.(['F_c_' sname]) = F_c_hr;
            end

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

            F_bin   = rebin_data(F_hr,   cfg.frame_rate, cfg.bin_size, 'mean');
            F_z_bin = rebin_data(F_z_hr, cfg.frame_rate, cfg.bin_size, 'mean');
            ev_bin  = rebin_data(ev_hr,  cfg.frame_rate, cfg.bin_size, 'binary');

            res.(['F_' sname])   = F_bin;
            res.(['F_z_' sname]) = F_z_bin;
            res.events.(sname)   = ev_bin;

            if cfg.analyze_binned
                F_use  = F_bin;
                ev_use = ev_bin;
            else
                F_use  = F_hr;
                ev_use = ev_hr;
            end
            dur_sec = size(ev_use, 2) / eff_fps;

            res.metrics.(skew_names{st}) = skewness(F_use, 0, 2);
            res.rates.(sname)            = sum(ev_use, 2) / dur_sec;

            [~, Z_mat] = analyze_coactivity(F_bin);
            res.(['Z_' sname]) = Z_mat;

            mid_f = floor(size(F_bin, 2) / 2);
            [~, res.splithalf.(['Z_' sh '_1'])] = analyze_coactivity(F_bin(:, 1:mid_f));
            [~, res.splithalf.(['Z_' sh '_2'])] = analyze_coactivity(F_bin(:, mid_f+1:end));

            mid_e = floor(size(ev_use, 2) / 2);
            res.splithalf.(['FR_' sh '_1']) = sum(ev_use(:, 1:mid_e), 2) / (mid_e / eff_fps);
            res.splithalf.(['FR_' sh '_2']) = sum(ev_use(:, mid_e+1:end), 2) / ((size(ev_use, 2) - mid_e) / eff_fps);

            % Avalanches + Criticality Metrics (fine temporal resolution)
            if cfg.avalanche_bin_size <= (1 / cfg.frame_rate) + 1e-9
                ev_av = ev_hr;
                pop_cont = [];
                if ~isempty(F_c_hr), pop_cont = sum(F_c_hr, 1); end
            else
                ev_av = rebin_data(ev_hr, cfg.frame_rate, cfg.avalanche_bin_size, 'binary');
                pop_cont = [];
                if ~isempty(F_c_hr)
                    pop_cont = sum(rebin_data(F_c_hr, cfg.frame_rate, cfg.avalanche_bin_size, 'sum'), 1);
                end
            end
            [av_sz, av_dur, av_frames, av_theta, av_stats] = analyze_avalanches(ev_av, av_fps, pop_cont);
            res.avalanches.(sname) = struct('sizes', av_sz, 'durations', av_dur, ...
                                            'frames', av_frames, 'theta', av_theta, 'stats', av_stats);

            % Tree-Anchored Top-K MI Pairwise Ising Model + Thermodynamics
            if cfg.run_ising
                fprintf('\n--- %s ISING MODEL (TREE-ANCHORED PLM, Mouse %s | %s) ---\n', upper(sname), mouse_id, drug);
                [J, W_sp, ising_p, h, fc, S_sim, R_ss, R_mm, ee, ss, mm, is_met] = analyze_ising_model( ...
                    ev_use, stat_clean, cfg.ising_decay, cfg.run_ising_grid_search, cfg.num_ising_samples);

                if st == 1, res.ising.spatial_prior = W_sp; end
                res.ising.(sname) = struct('J', J, 'h', h, 'params', ising_p, 'S_sim', S_sim, ...
                                           'fc', fc, 'fc_cov', is_met.fc_cov, 'js_pk', is_met.js_pk);
                res.ising.rates.(['sim_' sname]) = mean((S_sim + 1) / 2, 2) * eff_fps;
                res.validation.(sname) = struct('ee', ee, 'ss', ss, 'mm', mm, ...
                                                'R_ee_ss', R_ss, 'R_ee_mm', R_mm, ...
                                                'fc_cov', is_met.fc_cov, 'js_pk', is_met.js_pk);

                [E_ts, C_val, pdf_E, bins_E, edges_E, th_ext] = analyze_thermodynamics( ...
                    2 * ev_use - 1, J, h, ising_p.beta, 'ising');
                res.thermo.(sname) = struct('E', E_ts, 'C', C_val, 'C_indep', th_ext.C_indep, ...
                                            'delta_C', th_ext.delta_C, ...
                                            'pdf_E', pdf_E, 'bins', bins_E, 'edges', edges_E);
            end

            % Calibrated SVD-Init Adam PCD-5 RBM + Exact RBM Thermodynamics
            if cfg.run_rbm
                fprintf('\n--- %s RBM (Mouse %s | %s) ---\n', upper(sname), mouse_id, drug);
                [W_rbm, a_rbm, b_rbm, H_rbm, rbm_sim] = analyze_rbm( ...
                    ev_use, cfg.num_hidden_units, cfg.rbm_epochs, 0.01, cfg.num_rbm_samples);
                res.rbm.(sname) = struct('W', W_rbm, 'a', a_rbm, 'b', b_rbm, 'H_probs', H_rbm, ...
                                         'v_sim', rbm_sim.v_sim, 'fc', rbm_sim.fc, ...
                                         'fc_cov', rbm_sim.fc_cov, 'js_pk', rbm_sim.js_pk, ...
                                         'mae_J', rbm_sim.mae_J, 'mae_rate', rbm_sim.mae_rate);

                [Er, Cr, pdfr, binsr, edgesr, r_th] = analyze_thermodynamics( ...
                    ev_use, W_rbm, a_rbm, b_rbm, 'rbm');
                res.thermo_rbm.(sname) = struct('E', Er, 'C', Cr, 'C_indep', r_th.C_indep, ...
                                                'delta_C', r_th.delta_C, ...
                                                'pdf_E', pdfr, 'bins', binsr, 'edges', edgesr);
            end

            % Directed Effective Connectivity (30 Hz CASCADE Lag-VAR by default)
            if cfg.run_ddc
                fprintf('\n--- %s DIRECTED CONNECTIVITY (Mouse %s | %s) ---\n', upper(sname), mouse_id, drug);
                if strcmpi(cfg.ddc_mode, 'lagged_var') && ~isempty(F_c_hr)
                    ddc_in  = F_c_hr;
                    ddc_fps = cfg.frame_rate;
                elseif strcmpi(cfg.ddc_mode, 'lagged_var')
                    ddc_in  = F_hr;
                    ddc_fps = cfg.frame_rate;
                else
                    ddc_in  = F_use;
                    ddc_fps = eff_fps;
                end
                [W_dir, F_sim, R2_dir, MSE_dir, dir_p] = analyze_ddc( ...
                    ddc_in, ddc_fps, cfg.ddc_relu_thresh, cfg.ddc_tau, cfg.ddc_mode);
                res.ddc.(sname) = struct('W', W_dir, 'F_sim', F_sim, 'R2', R2_dir, ...
                                         'MSE', MSE_dir, 'params', dir_p);
            end

            % Exact Minimax Entropy Tree-Ising + Exact BP C(T) Sweep
            if cfg.run_tree_ising
                fprintf('\n--- %s TREE-ISING (Mouse %s | %s) ---\n', upper(sname), mouse_id, drug);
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
                                                 'C_indep_curve', tr_th.C_indep_curve, ...
                                                 'T_star', tr_th.T_star, 'T_star_excess', tr_th.T_star_excess, ...
                                                 'C_exact_T1', tr_th.C_exact_T1);
            end
        end

        % 4. Sorting Indices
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
            M_hier = res.Z_awake;
        end
        [~, sort_net] = sort_network_hierarchy(M_hier);

        res.sort_idx = struct('network', sort_net, 'rates', sort_rates, 'peak_time', sort_peak);
        results.(drug) = res;
        sessions_found{end + 1} = drug; %#ok<AGROW>
    end

    meta = struct('mouse_id', mouse_id, 'param_hash', param_hash, ...
                  'pipeline_version', cache_utils.PIPELINE_VERSION, ...
                  'timestamp', datestr(now, 'yyyy-mm-dd HH:MM:SS'), ...
                  'sessions_found', {sessions_found}, ...
                  'cfg_signature', cfg_sig);

    % Never save empty-session caches (prevents caching incomplete mice like 8238 before CASCADE)
    if cfg.save_results
        if ~isempty(sessions_found)
            fprintf('\nSaving Mouse %s results (%d session(s)) to cache: %s\n', ...
                mouse_id, numel(sessions_found), cache_path);
            cache_utils.save_with_meta(cache_path, struct('results', results), meta);
        else
            warning('Mouse %s: No valid sessions processed; NOT writing empty cache file.', mouse_id);
        end
    end

    % Optionally reclaim disk space for newly fetched DataLad files
    if drop_after && ~isempty(fetched_for_mouse)
        cache_utils.drop_datalad_files(fetched_for_mouse, dl_opts.cmd);
    end
end
