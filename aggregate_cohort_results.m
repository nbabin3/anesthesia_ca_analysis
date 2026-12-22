function cohort = aggregate_cohort_results(cohort_results, mouse_ids, sessions, dirs, param_hash, cfg_sig, save_flag)
% AGGREGATE_COHORT_RESULTS - Pools per-mouse analytical outputs into a tidy
% cohort table, computes drug x state summary statistics and pooled C(T) curves,
% fits linear mixed-effects models (when N_mice >= 2), and saves CSV + MAT outputs.

    if nargin < 7 || isempty(save_flag), save_flag = true; end

    states = {'awake', 'anesth', 'recovery'};
    rows   = [];

    for m = 1:numel(mouse_ids)
        mid   = char(string(mouse_ids{m}));
        mkey  = ['m_' regexprep(mid, '[^a-zA-Z0-9]', '_')];
        if ~isfield(cohort_results, mkey), continue; end
        mres = cohort_results.(mkey);

        for s = 1:numel(sessions)
            drug = sessions{s};
            if ~isfield(mres, drug), continue; end
            dres = mres.(drug);

            for st = 1:3
                k = states{st};
                r = struct();
                r.mouse_id    = string(mid);
                r.drug        = string(drug);
                r.state       = string(k);
                r.N           = dres.N;
                r.mean_rate_hz = mean(dres.rates.(k), 'omitnan');
                r.N_act       = sum(sum(dres.events.(k) > 0, 2) >= 3);
                r.active_frac = r.N_act / max(dres.N, 1);

                % Ising (Top-K PLM)
                r.ising_fc           = get_nested(dres, {'ising', k, 'fc'});
                r.ising_fc_cov       = get_nested(dres, {'ising', k, 'fc_cov'});
                r.ising_js_pk        = get_nested(dres, {'ising', k, 'js_pk'});
                r.ising_top_K        = get_nested(dres, {'ising', k, 'params', 'top_K'});
                r.ising_edge_density = get_nested(dres, {'ising', k, 'params', 'edge_density'});
                r.fc_indep           = get_nested(dres, {'validation', k, 'R_ee_mm'});

                % Tree-Ising
                r.tree_fc     = get_nested(dres, {'ising_tree', k, 'fc'});
                r.tree_fc_cov = get_nested(dres, {'ising_tree', k, 'fc_cov'});
                r.tree_js_pk  = get_nested(dres, {'ising_tree', k, 'js_pk'});

                % RBM
                r.rbm_fc       = get_nested(dres, {'rbm', k, 'fc'});
                r.rbm_fc_cov   = get_nested(dres, {'rbm', k, 'fc_cov'});
                r.rbm_js_pk    = get_nested(dres, {'rbm', k, 'js_pk'});
                r.rbm_rate_err = get_nested(dres, {'rbm', k, 'mae_rate'});

                % Thermodynamics (PLM, Tree, RBM)
                r.plm_C           = get_nested(dres, {'thermo', k, 'C'});
                r.plm_C_indep     = get_nested(dres, {'thermo', k, 'C_indep'});
                r.plm_dC          = get_nested(dres, {'thermo', k, 'delta_C'});
                r.tree_C_emp      = get_nested(dres, {'thermo_tree', k, 'C'});
                r.tree_C_exact_T1 = get_nested(dres, {'thermo_tree', k, 'C_exact_T1'});
                r.tree_dC         = get_nested(dres, {'thermo_tree', k, 'delta_C'});
                r.T_star          = get_nested(dres, {'thermo_tree', k, 'T_star'});
                r.T_star_ex       = get_nested(dres, {'thermo_tree', k, 'T_star_excess'});
                r.rbm_C           = get_nested(dres, {'thermo_rbm', k, 'C'});
                r.rbm_dC          = get_nested(dres, {'thermo_rbm', k, 'delta_C'});

                % Directed Connectivity (Lag-VAR / DDC)
                r.dir_R2      = get_nested(dres, {'ddc', k, 'R2'});
                r.dir_R2_self = get_nested(dres, {'ddc', k, 'params', 'R2_self'});
                r.dir_R2_gain = get_nested(dres, {'ddc', k, 'params', 'R2_gain'});
                r.dir_MSE     = get_nested(dres, {'ddc', k, 'MSE'});

                % Avalanches & Criticality
                r.av_count       = get_nested(dres, {'avalanches', k, 'stats', 'count'});
                r.av_theta       = get_nested(dres, {'avalanches', k, 'theta'});
                r.chi            = get_nested(dres, {'avalanches', k, 'stats', 'chi'});
                r.tau            = get_nested(dres, {'avalanches', k, 'stats', 'tau'});
                r.alpha          = get_nested(dres, {'avalanches', k, 'stats', 'alpha'});
                r.DCC            = get_nested(dres, {'avalanches', k, 'stats', 'DCC'});
                r.sigma          = get_nested(dres, {'avalanches', k, 'stats', 'branching_sigma'});
                r.tau_mr_ms      = get_nested(dres, {'avalanches', k, 'stats', 'tau_mr_ms'});
                r.sigma_cont     = get_nested(dres, {'avalanches', k, 'stats', 'branching_sigma_cont'});
                r.tau_mr_cont_ms = get_nested(dres, {'avalanches', k, 'stats', 'tau_mr_cont_ms'});

                if isempty(rows)
                    rows = r;
                else
                    rows(end + 1) = r; %#ok<AGROW>
                end
            end
        end
    end

    if isempty(rows)
        warning('aggregate_cohort_results: No valid session rows found.');
        cohort = struct('table', table(), 'pooled_CT', struct(), 'lme', struct());
        return;
    end

    T_cohort = struct2table(rows, 'AsArray', true);
    T_cohort.mouse_id = categorical(T_cohort.mouse_id);
    T_cohort.drug     = categorical(T_cohort.drug, sessions);
    T_cohort.state    = categorical(T_cohort.state, states, 'Ordinal', false);

    % Pool Tree C(T) curves across mice per (drug, state)
    pooled_CT = struct();
    for s = 1:numel(sessions)
        drug = sessions{s};
        for st = 1:3
            k = states{st};
            C_stack = [];
            Ci_stack = [];
            T_grid = [];
            for m = 1:numel(mouse_ids)
                mkey = ['m_' regexprep(char(string(mouse_ids{m})), '[^a-zA-Z0-9]', '_')];
                if isfield(cohort_results, mkey) && isfield(cohort_results.(mkey), drug) && ...
                        isfield(cohort_results.(mkey).(drug), 'thermo_tree') && ...
                        isfield(cohort_results.(mkey).(drug).thermo_tree, k)
                    tt = cohort_results.(mkey).(drug).thermo_tree.(k);
                    if ~isempty(tt.C_curve)
                        T_grid   = tt.T_grid;
                        C_stack  = [C_stack; tt.C_curve(:)' ]; %#ok<AGROW>
                        Ci_stack = [Ci_stack; tt.C_indep_curve(:)']; %#ok<AGROW>
                    end
                end
            end
            if ~isempty(C_stack)
                n_m = size(C_stack, 1);
                pooled_CT.(drug).(k) = struct( ...
                    'T_grid', T_grid, 'n_mice', n_m, ...
                    'C_mean', mean(C_stack, 1, 'omitnan'), ...
                    'C_sem',  std(C_stack, 0, 1, 'omitnan') / sqrt(max(n_m, 1)), ...
                    'Ci_mean', mean(Ci_stack, 1, 'omitnan'), ...
                    'Ci_sem',  std(Ci_stack, 0, 1, 'omitnan') / sqrt(max(n_m, 1)));
            end
        end
    end

    % Fit Linear Mixed-Effects models across cohort if >= 2 mice and fitlme available
    lme_stats = struct();
    n_unique_mice = numel(unique(T_cohort.mouse_id));
    key_metrics = {'active_frac', 'ising_fc_cov', 'tree_fc_cov', 'rbm_fc_cov', ...
                   'plm_dC', 'tree_dC', 'rbm_dC', 'T_star', 'dir_R2_gain', 'sigma', 'tau_mr_ms', 'DCC'};

    if n_unique_mice >= 2 && exist('fitlme', 'file')
        fprintf('\n--- Cohort Linear Mixed-Effects Models (N = %d mice) ---\n', n_unique_mice);
        for k = 1:numel(key_metrics)
            mname = key_metrics{k};
            sub = T_cohort(isfinite(T_cohort.(mname)), :);
            if height(sub) < 6 || numel(unique(sub.mouse_id)) < 2
                continue;
            end
            try
                formula = sprintf('%s ~ state * drug + (1 | mouse_id)', mname);
                mdl = fitlme(sub, formula);
                aov = anova(mdl);
                lme_stats.(mname) = struct('formula', formula, 'anova', aov, ...
                                           'R2_adj', mdl.Rsquared.Adjusted);
                p_st  = aov.pValue(strcmp(aov.Term, 'state'));
                p_int = aov.pValue(strcmp(aov.Term, 'drug:state') | strcmp(aov.Term, 'state:drug'));
                if isempty(p_st),  p_st  = NaN; end
                if isempty(p_int), p_int = NaN; end
                fprintf('  %-14s | state p = %.4g | state*drug p = %.4g | R^2_adj = %.3f\n', ...
                    mname, p_st(1), p_int(1), mdl.Rsquared.Adjusted);
            catch ME
                warning('LME failed for %s: %s', mname, ME.message);
            end
        end
    else
        fprintf('\n[Cohort] Single mouse (or fitlme unavailable); skipping LME inference.\n');
    end

    cohort = struct('table', T_cohort, 'pooled_CT', pooled_CT, 'lme', lme_stats, ...
                    'mouse_ids', {mouse_ids}, 'sessions', {sessions}, ...
                    'param_hash', param_hash, 'n_mice', n_unique_mice);

    if save_flag && ~isempty(dirs)
        csv_path = fullfile(dirs.cohort, sprintf('cohort_summary_%s.csv', param_hash));
        mat_path = fullfile(dirs.cohort, sprintf('cohort_%s.mat', param_hash));
        writetable(T_cohort, csv_path);
        meta = struct('param_hash', param_hash, 'n_mice', n_unique_mice, ...
                      'mouse_ids', {mouse_ids}, 'sessions', {sessions}, ...
                      'timestamp', datestr(now, 'yyyy-mm-dd HH:MM:SS'), ...
                      'cfg_signature', cfg_sig);
        cache_utils.save_with_meta(mat_path, struct('cohort', cohort), meta);
        fprintf('\nSaved cohort summary table: %s\nSaved cohort bundle:        %s\n', csv_path, mat_path);
    end
end

function val = get_nested(s, path_cells)
    val = NaN;
    cur = s;
    for k = 1:numel(path_cells)
        if isstruct(cur) && isfield(cur, path_cells{k})
            cur = cur.(path_cells{k});
        else
            return;
        end
    end
    if isnumeric(cur) && isscalar(cur)
        val = double(cur);
    end
end
