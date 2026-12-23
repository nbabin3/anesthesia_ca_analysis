function snn = tune_cohort_snn(cohort_results, cohort, cfg, dirs, param_hash, cfg_sig)
% TUNE_COHORT_SNN - Builds and tunes a hybrid Sparse + Low-Rank LIF Spiking
% Neural Network (SNN) blending:
%   Level 1 (Full-Cohort Pooled Prior): Learns shared biophysical parameters
%       theta_cohort(drug, state) = (g_rec, g_lat, tau_lat, sigma_noise) across
%       the cohort and extracts drug-specific Awake -> Anesthesia perturbation
%       deltas (Delta g_rec, Delta g_lat, Delta I_tonic).
%   Level 2 (Individualized Empirical-Bayes Fine-Tuning): Instantiates each
%       mouse's own sparse recurrent microcircuit (PLM + Tree + Directed W) and
%       low-rank RBM assembly projection, then fine-tunes theta^(m) with
%       Empirical-Bayes shrinkage toward theta_cohort plus closed-loop per-neuron
%       excitability calibration to match individual firing rates.

    snn_cache_path = fullfile(dirs.snn, sprintf('snn_%s.mat', param_hash));
    [hit, payload] = cache_utils.load_if_cached(snn_cache_path, param_hash, cfg.force_recompute);
    if hit
        fprintf('\n[CACHE HIT] Tuned SNN bundle (hash %s) loaded from:\n  %s\n', param_hash, snn_cache_path);
        snn = payload.snn;
        return;
    end

    fprintf('\n================================================================================\n');
    fprintf(' TUNING HYBRID COHORT + INDIVIDUALIZED LIF SNN (N = %d mice)\n', cohort.n_mice);
    fprintf('================================================================================\n');

    mouse_ids = cohort.mouse_ids;
    sessions  = cohort.sessions;
    states    = {'awake', 'anesth', 'recovery'};
    bin_size  = cfg.bin_size;

    % Shrinkage weight toward cohort prior grows naturally with cohort size (0 for single mouse)
    n_mice = cohort.n_mice;
    eb_weight = 0.0;
    if n_mice >= 2
        eb_weight = min(0.20, 0.05 * (n_mice - 1));
    end

    % 1. Pre-build individualized microcircuit scaffolds (W_sparse, W_lat, target events)
    scaffolds = struct();
    for m = 1:numel(mouse_ids)
        mid  = char(string(mouse_ids{m}));
        mkey = ['m_' regexprep(mid, '[^a-zA-Z0-9]', '_')];
        if ~isfield(cohort_results, mkey), continue; end
        mres = cohort_results.(mkey);

        for s = 1:numel(sessions)
            drug = sessions{s};
            if ~isfield(mres, drug), continue; end
            dres = mres.(drug);

            for st = 1:3
                k = states{st};
                scaffolds.(mkey).(drug).(k) = build_mouse_scaffold(dres, k, bin_size);
            end
        end
    end

    % 2. Level 1: Tune Full-Cohort Pooled Biophysical Priors per (drug, state)
    cohort_prior = struct();
    g_rec_grid   = [0.0, 0.35, 0.75, 1.25];
    g_lat_grid   = [0.0, 0.35, 0.75, 1.25];
    tau_lat_grid = [0.10, 0.25];
    sigma_base   = 0.35;

    for s = 1:numel(sessions)
        drug = sessions{s};
        for st = 1:3
            k = states{st};

            % Collect mice that have this (drug, state)
            avail_mkeys = {};
            for m = 1:numel(mouse_ids)
                mkey = ['m_' regexprep(char(string(mouse_ids{m})), '[^a-zA-Z0-9]', '_')];
                if isfield(scaffolds, mkey) && isfield(scaffolds.(mkey), drug) && ...
                        isfield(scaffolds.(mkey).(drug), k)
                    avail_mkeys{end + 1} = mkey; %#ok<AGROW>
                end
            end
            if isempty(avail_mkeys), continue; end

            % Use up to 4 mice for fast cohort-level grid search
            eval_mkeys = avail_mkeys(1:min(4, numel(avail_mkeys)));

            best_loss = Inf;
            best_p = struct('g_rec', 0.35, 'g_lat', 0.35, 'tau_lat', 0.15, 'sigma_noise', sigma_base);

            fprintf('  [Cohort Prior] Tuning %s - %s across %d mouse(s)...\n', upper(drug), upper(k), numel(eval_mkeys));

            for gr = g_rec_grid
                for gl = g_lat_grid
                    if gr == 0 && gl == 0, continue; end
                    for tl = tau_lat_grid
                        p_cand = struct('g_rec', gr, 'g_lat', gl, 'tau_lat', tl, ...
                                        'sigma_noise', sigma_base, 'burn_in_sec', 2.0);
                        losses = zeros(1, numel(eval_mkeys));
                        for em = 1:numel(eval_mkeys)
                            sc = scaffolds.(eval_mkeys{em}).(drug).(k);
                            [losses(em), ~] = eval_snn_candidate(sc, p_cand, 60.0, bin_size, 3);
                        end
                        mean_loss = mean(losses, 'omitnan');
                        if mean_loss < best_loss
                            best_loss = mean_loss;
                            best_p    = p_cand;
                        end
                    end
                end
            end

            cohort_prior.(drug).(k) = struct('params', best_p, 'loss', best_loss, 'n_mice', numel(avail_mkeys));
            fprintf('    -> Cohort Prior (%s/%s): g_rec=%.2f, g_lat=%.2f, tau_lat=%.2fs (loss=%.3f)\n', ...
                upper(drug), k, best_p.g_rec, best_p.g_lat, best_p.tau_lat, best_loss);
        end
    end

    % 3. Level 2: Individualized Per-Mouse Empirical-Bayes Fine-Tuning & Full Validation
    snn_mice = struct();
    rows = [];

    for m = 1:numel(mouse_ids)
        mid  = char(string(mouse_ids{m}));
        mkey = ['m_' regexprep(mid, '[^a-zA-Z0-9]', '_')];
        if ~isfield(scaffolds, mkey), continue; end

        for s = 1:numel(sessions)
            drug = sessions{s};
            if ~isfield(scaffolds.(mkey), drug), continue; end

            for st = 1:3
                k = states{st};
                if ~isfield(scaffolds.(mkey).(drug), k), continue; end

                sc      = scaffolds.(mkey).(drug).(k);
                p_prior = cohort_prior.(drug).(k).params;

                % Evaluate Cohort-Prior-Only baseline on full empirical duration
                dur_full = size(sc.events_emp, 2) * bin_size;
                p_prior_eval = p_prior;
                p_prior_eval.burn_in_sec = 5.0;
                [I_prior, ~] = calibrate_snn_rates(sc, p_prior_eval, 6, 100.0);
                ev_prior = simulate_snn(sc.W_sparse, sc.W_lat, I_prior, p_prior_eval, dur_full, bin_size);
                met_prior = evaluate_binary_model(ev_prior, sc.events_emp);

                % Local Empirical-Bayes coordinate refinement around cohort prior
                p_ind = p_prior;
                [best_obj, ~] = eval_snn_eb(sc, p_ind, p_prior, eb_weight, 80.0, bin_size);

                step_specs = {'g_rec', 0.20, 0.0, 2.0; ...
                              'g_lat', 0.20, 0.0, 2.0; ...
                              'sigma_noise', 0.10, 0.15, 0.80};

                for pass = 1:2
                    scale_f = 1.0 / pass;
                    for sp = 1:size(step_specs, 1)
                        fname = step_specs{sp, 1};
                        delta = step_specs{sp, 2} * scale_f;
                        lo    = step_specs{sp, 3};
                        hi    = step_specs{sp, 4};

                        for sgn = [-1, 1]
                            p_try = p_ind;
                            p_try.(fname) = min(max(p_ind.(fname) + sgn * delta, lo), hi);
                            if abs(p_try.(fname) - p_ind.(fname)) < 1e-6, continue; end
                            [obj_try, ~] = eval_snn_eb(sc, p_try, p_prior, eb_weight, 80.0, bin_size);
                            if obj_try < best_obj
                                best_obj = obj_try;
                                p_ind    = p_try;
                            end
                        end
                    end
                end

                % Final full-duration calibrated simulation for individualized SNN
                p_ind.burn_in_sec = 5.0;
                [I_ind, ~] = calibrate_snn_rates(sc, p_ind, 7, 100.0);
                [ev_sim, spikes_fine] = simulate_snn(sc.W_sparse, sc.W_lat, I_ind, p_ind, dur_full, bin_size);

                met_ind = evaluate_binary_model(ev_sim, sc.events_emp);
                [~, ~, ~, ~, av_sim] = analyze_avalanches(ev_sim, 1 / bin_size);

                % Evaluate SNN spikes under empirical Tree-Ising thermodynamics if available
                C_snn_tree = NaN;
                if ~isempty(sc.J_tree)
                    [~, C_snn_tree] = analyze_thermodynamics(ev_sim, sc.J_tree, sc.h_tree, 1.0, 'ising_01');
                end

                snn_mice.(mkey).(drug).(k) = struct( ...
                    'params_prior', p_prior, 'params_indiv', p_ind, ...
                    'I_base', I_ind, 'I_base_median', median(I_ind), ...
                    'W_sparse', sc.W_sparse, 'W_lat', sc.W_lat, ...
                    'ev_sim', ev_sim, ...
                    'metrics_prior', met_prior, 'metrics', met_ind, ...
                    'sigma_sim', av_sim.branching_sigma, 'sigma_emp', sc.sigma_emp, ...
                    'C_snn_tree', C_snn_tree, 'C_emp_tree', sc.C_emp_tree, ...
                    'sim_rates_hz', mean(ev_sim, 2) / bin_size, ...
                    'emp_rates_hz', mean(sc.events_emp, 2) / bin_size, ...
                    'mean_fine_hz', mean(sum(spikes_fine, 2) / dur_full));

                fprintf('  [SNN Mouse %s | %-10s | %-8s] Prior fc_cov=%.3f -> Blended fc_cov=%.3f | JS=%.4f | RateErr=%.3f | g_rec=%.2f g_lat=%.2f\n', ...
                    mid, upper(drug), k, met_prior.fc_cov, met_ind.fc_cov, met_ind.js_pk, met_ind.mae_rate, ...
                    p_ind.g_rec, p_ind.g_lat);

                r = struct('mouse_id', string(mid), 'drug', string(drug), 'state', string(k), ...
                           'g_rec_prior', p_prior.g_rec, 'g_lat_prior', p_prior.g_lat, ...
                           'g_rec', p_ind.g_rec, 'g_lat', p_ind.g_lat, ...
                           'tau_lat', p_ind.tau_lat, 'sigma_noise', p_ind.sigma_noise, ...
                           'I_base_med', median(I_ind), ...
                           'prior_fc_cov', met_prior.fc_cov, 'snn_fc', met_ind.fc, ...
                           'snn_fc_cov', met_ind.fc_cov, 'snn_js_pk', met_ind.js_pk, ...
                           'snn_rate_err', met_ind.mae_rate, ...
                           'sigma_sim', av_sim.branching_sigma, 'sigma_emp', sc.sigma_emp, ...
                           'C_snn_tree', C_snn_tree, 'C_emp_tree', sc.C_emp_tree);
                if isempty(rows), rows = r; else, rows(end + 1) = r; end %#ok<AGROW>
            end
        end
    end

    T_snn = table();
    if ~isempty(rows)
        T_snn = struct2table(rows, 'AsArray', true);
        T_snn.mouse_id = categorical(T_snn.mouse_id);
        T_snn.drug     = categorical(T_snn.drug, sessions);
        T_snn.state    = categorical(T_snn.state, states);
    end

    % 4. Summarize Cohort Mechanistic Drug Perturbation Profiles (Awake -> Anesthesia)
    drug_deltas = struct();
    if ~isempty(T_snn)
        for s = 1:numel(sessions)
            drug = sessions{s};
            aw = T_snn(T_snn.drug == string(drug) & T_snn.state == "awake", :);
            an = T_snn(T_snn.drug == string(drug) & T_snn.state == "anesth", :);
            if ~isempty(aw) && ~isempty(an)
                drug_deltas.(drug) = struct( ...
                    'd_g_rec',   mean(an.g_rec, 'omitnan')      - mean(aw.g_rec, 'omitnan'), ...
                    'd_g_lat',   mean(an.g_lat, 'omitnan')      - mean(aw.g_lat, 'omitnan'), ...
                    'd_I_tonic', mean(an.I_base_med, 'omitnan') - mean(aw.I_base_med, 'omitnan'), ...
                    'd_noise',   mean(an.sigma_noise, 'omitnan')- mean(aw.sigma_noise, 'omitnan'));
            end
        end
    end

    snn = struct('cohort_prior', cohort_prior, 'mice', snn_mice, ...
                 'table', T_snn, 'drug_deltas', drug_deltas, ...
                 'eb_weight', eb_weight, 'param_hash', param_hash);

    if cfg.save_results
        csv_path = fullfile(dirs.snn, sprintf('snn_summary_%s.csv', param_hash));
        if ~isempty(T_snn), writetable(T_snn, csv_path); end
        meta = struct('param_hash', param_hash, 'n_mice', n_mice, 'eb_weight', eb_weight, ...
                      'timestamp', datestr(now, 'yyyy-mm-dd HH:MM:SS'), 'cfg_signature', cfg_sig);
        cache_utils.save_with_meta(snn_cache_path, struct('snn', snn), meta);
        fprintf('\nSaved tuned SNN bundle:  %s\nSaved SNN summary CSV:   %s\n', snn_cache_path, csv_path);
    end
end

% -------------------------------------------------------------------------
% Build Individualized Sparse Recurrent + Low-Rank Assembly Scaffold
% -------------------------------------------------------------------------
function sc = build_mouse_scaffold(dres, state_key, bin_size)
    ev = double(dres.events.(state_key) > 0);
    N  = size(ev, 1);

    % 1. Hybrid sparse recurrent matrix: PLM J + Tree J + Directed W_dir (off-diag)
    W_rec = zeros(N, N);
    if isfield(dres, 'ising') && isfield(dres.ising, state_key)
        J_plm = dres.ising.(state_key).J;
        J_plm(1:N+1:end) = 0;
        if max(abs(J_plm(:))) > 0
            W_rec = W_rec + 0.55 * (J_plm / max(abs(J_plm(:))));
        end
    end
    if isfield(dres, 'ising_tree') && isfield(dres.ising_tree, state_key)
        J_tr = dres.ising_tree.(state_key).J;
        J_tr(1:N+1:end) = 0;
        if max(abs(J_tr(:))) > 0
            W_rec = W_rec + 0.30 * (J_tr / max(abs(J_tr(:))));
        end
    end
    if isfield(dres, 'ddc') && isfield(dres.ddc, state_key)
        W_dir = dres.ddc.(state_key).W;
        W_dir(1:N+1:end) = 0;
        if max(abs(W_dir(:))) > 0 && isfield(dres.ddc.(state_key), 'params') && ...
                dres.ddc.(state_key).params.R2_gain > 0
            % Keep top 5% directed entries to preserve sparsity
            thr = prctile(abs(W_dir(W_dir ~= 0)), 95);
            W_dir(abs(W_dir) < thr) = 0;
            W_rec = W_rec + 0.15 * (W_dir / max(abs(W_dir(:))));
        end
    end

    W_rec(1:N+1:end) = 0;
    W_rec(abs(W_rec) < 1e-4) = 0;
    rho = estimate_spectral_radius(W_rec);
    if rho > 1e-6
        W_rec = W_rec / rho; % Unit spectral radius so g_rec is dimensionless
    end

    % 2. Low-rank assembly projection from RBM weights W (columns weighted by latent std)
    W_lat = zeros(N, 0);
    if isfield(dres, 'rbm') && isfield(dres.rbm, state_key)
        W_rbm = dres.rbm.(state_key).W;
        H_std = std(dres.rbm.(state_key).H_probs, 0, 2);
        col_norms = sqrt(sum(W_rbm.^2, 1));
        keep_h = col_norms > 1e-4;
        if any(keep_h)
            W_lat = W_rbm(:, keep_h) ./ col_norms(keep_h);
            w_scale = H_std(keep_h)' / max(mean(H_std(keep_h)), 1e-4);
            W_lat = W_lat .* w_scale * sqrt(N / 50); % Scale invariance across population sizes
        end
    end

    % Analytical initial baseline current from empirical firing rates
    p_emp = mean(ev, 2);
    I_init = 0.45 + 0.18 * log((p_emp + 1e-3) ./ (1 - p_emp + 1e-3));
    I_init = max(min(I_init, 1.3), -0.8);

    sigma_emp = NaN;
    if isfield(dres, 'avalanches') && isfield(dres.avalanches, state_key) && ...
            isfield(dres.avalanches.(state_key), 'stats')
        sigma_emp = dres.avalanches.(state_key).stats.branching_sigma;
    end

    J_tree = []; h_tree = []; C_emp_tree = NaN;
    if isfield(dres, 'ising_tree') && isfield(dres.ising_tree, state_key)
        J_tree = dres.ising_tree.(state_key).J;
        h_tree = dres.ising_tree.(state_key).h;
    end
    if isfield(dres, 'thermo_tree') && isfield(dres.thermo_tree, state_key)
        C_emp_tree = dres.thermo_tree.(state_key).C;
    end

    sc = struct('events_emp', ev, 'p_emp', p_emp, 'W_sparse', sparse(W_rec), ...
                'W_lat', W_lat, 'I_init', I_init, 'bin_size', bin_size, ...
                'sigma_emp', sigma_emp, 'J_tree', J_tree, 'h_tree', h_tree, ...
                'C_emp_tree', C_emp_tree);
end

function [I_cal, ev_last] = calibrate_snn_rates(sc, params, n_iters, cal_dur)
    % Symmetric closed-loop homeostatic calibration (no sparse zero-count overshoot)
    if nargin < 4 || isempty(cal_dur), cal_dur = 45.0; end

    I_cal  = sc.I_init;
    p_emp  = sc.p_emp;
    silent = (p_emp <= 0);
    I_cal(silent) = -1.2;

    p_fast = params;
    p_fast.burn_in_sec = 2.0;

    sqrt_emp      = sqrt(p_emp);
    sqrt_emp_mean = sqrt(mean(p_emp));

    for it = 1:n_iters
        ev_last  = simulate_snn(sc.W_sparse, sc.W_lat, I_cal, p_fast, cal_dur, sc.bin_size);
        p_sim    = mean(ev_last, 2);

        % Bounded symmetric per-neuron sqrt-rate correction + global mean-rate nudge
        step     = 0.90 / (1 + 0.25 * (it - 1));
        delta_i  = max(min(step * (sqrt_emp - sqrt(p_sim)), 0.22), -0.22);
        g_shift  = max(min(0.45 * (sqrt_emp_mean - sqrt(mean(p_sim))), 0.10), -0.10);

        I_cal = max(min(I_cal + delta_i + g_shift, 1.8), -1.5);
        I_cal(silent) = -1.2;
    end
end

function [loss, met] = eval_snn_candidate(sc, params, sim_dur, bin_size, cal_iters)
    [I_cal, ~] = calibrate_snn_rates(sc, params, cal_iters, 45.0);
    ev_sim = simulate_snn(sc.W_sparse, sc.W_lat, I_cal, params, sim_dur, bin_size);
    met    = evaluate_binary_model(ev_sim, sc.events_emp);

    % Multi-objective loss: connected covariance + synchrony P(K) + rate error
    loss = (1 - met.fc_cov) + 4.0 * met.js_pk + 0.8 * met.mae_rate;
end

function [obj, met] = eval_snn_eb(sc, p_cand, p_prior, eb_weight, sim_dur, bin_size)
    [loss_data, met] = eval_snn_candidate(sc, p_cand, sim_dur, bin_size, 4);
    pen = ((p_cand.g_rec - p_prior.g_rec) / 0.5)^2 ...
        + ((p_cand.g_lat - p_prior.g_lat) / 0.5)^2 ...
        + ((p_cand.sigma_noise - p_prior.sigma_noise) / 0.25)^2;
    obj = loss_data + eb_weight * pen;
end

function rho = estimate_spectral_radius(W)
    N = size(W, 1);
    if N == 0 || nnz(W) == 0
        rho = 0; return;
    end
    v = ones(N, 1) / sqrt(N);
    rho = 0;
    for it = 1:20
        w = W * v;
        nrm = norm(w);
        if nrm < 1e-12, rho = 0; return; end
        v = w / nrm;
        rho = nrm;
    end
end
