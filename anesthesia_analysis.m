% anesthesia_analysis.m
% Master pipeline for Ca2+ imaging network, criticality, thermodynamics, and
% hybrid cohort+individualized LIF SNN analysis (Formozov et al., 2022).
%
% Supports both single-mouse and full multi-mouse cohort execution with
% SHA-256 parameter-fingerprinted caching so identical runs are never repeated.

close all;
clear;

%% 1. Configuration
cfg.base_dir        = '/Users/nilesbabin/Documents/Research/lab work/Leow Lab/anesthesia/Anesthesia_CA1/Anesthesia/calcium_imaging_transition_state/concatenated';
cfg.meta_path       = '/Users/nilesbabin/Documents/Research/lab work/Leow Lab/anesthesia/Anesthesia_CA1/meta_data/meta_recordings_transition_state.csv';
cfg.output_dir      = fullfile(cfg.base_dir, 'analysis_outputs');

% Execution Mode:
%   'single' -> runs cfg.mouse_ids{1} and renders detailed single-mouse figures
%   'cohort' -> runs cfg.mouse_ids (or auto-discovers ALL mice on disk if empty)
cfg.mode            = 'cohort';   % 'single' | 'cohort'
cfg.mouse_ids       = {};         % e.g. {'8235'} for single/subset, or {} for auto-discover all
cfg.sessions        = {'isoflurane', 'MMF', 'keta'};

% Cache, Persistence & Automatic DataLad Phantom-File Controls
cfg.save_results       = true;
cfg.force_recompute    = false;   % Set true to ignore matching parameter-hash cache
cfg.auto_datalad_get   = true;    % Auto-fetch git-annex phantom symlinks via `datalad get`
cfg.datalad_cmd        = '';      % Optional explicit path to `datalad` (auto-detected if empty)
cfg.datalad_drop_after = false;   % Set true to `datalad drop` newly fetched files after caching

% Preprocessing & Temporal Resolution
cfg.neuropil_factor    = 0.7;
cfg.frame_rate         = 30;      % Raw acquisition FPS (Hz)
cfg.analyze_binned     = true;    % Run Ising/RBM/Tree on time-binned events
cfg.bin_size           = 1 / 10;  % Seconds per bin for network models (10 Hz)
cfg.avalanche_bin_size = 1 / 30;  % Native 33 ms resolution for avalanches & branching

% Event Extraction: 'cascade_peaks' | 'cascade_discrete' | 'zscore_peaks' | 'oasis'
cfg.event_method    = 'cascade_peaks';
cfg.event_opts      = struct('height', exp(-1), 'distance', 3, 'prominence', exp(-1), ...
                             'frame_rate', cfg.frame_rate, 'smoothing', 0.050);

% Analytical Models
cfg.run_ising             = true;
cfg.run_ising_grid_search = false;
cfg.ising_decay           = 100;
cfg.num_ising_samples     = 10000;

cfg.run_rbm               = true;
cfg.num_hidden_units      = 10;
cfg.rbm_epochs            = 150;
cfg.num_rbm_samples       = 10000;

cfg.run_ddc               = true;
cfg.ddc_mode              = 'lagged_var'; % 'lagged_var' (30Hz causal Ridge VAR) | 'ddc'
cfg.ddc_relu_thresh       = 0;
cfg.ddc_tau               = 0.4;

cfg.run_tree_ising        = true;
cfg.hierarchy_source      = 'ising';      % 'ising' | 'coactivity' | 'ddc' | 'tree'

% Hybrid Cohort-Prior + Individualized LIF Spiking Neural Network
cfg.run_snn               = true;

% Plotting Controls
cfg.plot_individual_mice  = strcmpi(cfg.mode, 'single');
cfg.plot_diagnostics      = false;        % Skewness, split-half, state scatter, RBM weights

%% 2. Initialize Output Directories, Parameter Hash & Mouse List
dirs = cache_utils.ensure_output_dirs(cfg.output_dir);
[param_hash, cfg_sig] = cache_utils.fingerprint_cfg(cfg);

if cfg.auto_datalad_get
    cache_utils.ensure_datalad_files(cfg.meta_path, cfg.datalad_cmd);
end

opts = detectImportOptions(cfg.meta_path);
opts.VariableNamingRule = 'preserve';
T_meta = readtable(cfg.meta_path, opts);

if strcmpi(cfg.mode, 'single')
    if isempty(cfg.mouse_ids)
        discovered = cache_utils.discover_mice(T_meta, cfg.base_dir);
        if isempty(discovered)
            error('No mouse folders found under %s matching metadata CSV.', cfg.base_dir);
        end
        target_mice = discovered(1);
    else
        target_mice = cellstr(string(cfg.mouse_ids(1)));
    end
else
    if isempty(cfg.mouse_ids)
        target_mice = cache_utils.discover_mice(T_meta, cfg.base_dir);
        if isempty(target_mice)
            error('No mouse folders found under %s matching metadata CSV.', cfg.base_dir);
        end
    else
        target_mice = cellstr(string(cfg.mouse_ids));
    end
end

fprintf('\n================================================================================\n');
fprintf(' ANESTHESIA CA1 ANALYSIS PIPELINE (v%s | Mode: %s | Hash: %s)\n', ...
    cache_utils.PIPELINE_VERSION, upper(cfg.mode), param_hash);
fprintf(' Target Mice (%d): %s\n', numel(target_mice), strjoin(target_mice, ', '));
fprintf(' Output Root:      %s\n', dirs.root);
fprintf('================================================================================\n');

%% 3. Per-Mouse Analysis Loop (with Automatic Parameter-Matched Caching)
cohort_results = struct();
cache_hits = 0;

for m = 1:numel(target_mice)
    mid  = target_mice{m};
    mkey = ['m_' regexprep(mid, '[^a-zA-Z0-9]', '_')];

    [m_res, ~, from_cache] = run_mouse_analysis(mid, T_meta, cfg, dirs, param_hash, cfg_sig);
    cohort_results.(mkey) = m_res;
    if from_cache, cache_hits = cache_hits + 1; end

    % Print per-mouse summary
    active_s = plot_utils.active_sessions(m_res, cfg.sessions);
    if ~isempty(active_s)
        fprintf('\n>>> SUMMARY: MOUSE %s <<<', mid);
        print_summary(m_res, active_s);
    end
end

fprintf('\nCompleted %d mouse(s) (%d loaded from cache, %d newly computed).\n', ...
    numel(target_mice), cache_hits, numel(target_mice) - cache_hits);

% Expose `results` directly in workspace for single-mouse convenience
first_key = ['m_' regexprep(target_mice{1}, '[^a-zA-Z0-9]', '_')];
results   = cohort_results.(first_key);

%% 4. Multi-Mouse Cohort Aggregation & LME Statistics
cohort = aggregate_cohort_results(cohort_results, target_mice, cfg.sessions, ...
                                  dirs, param_hash, cfg_sig, cfg.save_results);

%% 5. Hybrid Cohort-Pooled + Individualized LIF Spiking Neural Network (SNN)
snn = struct();
if cfg.run_snn && ~isempty(cohort.table) && height(cohort.table) > 0
    snn = tune_cohort_snn(cohort_results, cohort, cfg, dirs, param_hash, cfg_sig);
end

%% 6. Visualizations
fprintf('\nRendering visualizations...\n');

if cfg.plot_individual_mice
    for m = 1:numel(target_mice)
        mid   = target_mice{m};
        mkey  = ['m_' regexprep(mid, '[^a-zA-Z0-9]', '_')];
        m_res = cohort_results.(mkey);
        active = plot_utils.active_sessions(m_res, cfg.sessions);
        if isempty(active), continue; end

        hier_src = lower(cfg.hierarchy_source);
        if (strcmp(hier_src, 'ising') && ~cfg.run_ising) || ...
           (strcmp(hier_src, 'ddc')   && ~cfg.run_ddc)   || ...
           (strcmp(hier_src, 'tree')  && ~cfg.run_tree_ising)
            hier_src = 'coactivity';
        end

        plot_within_day_hierarchy(m_res, active, hier_src);
        plot_activity_heatmaps(m_res, active, 'both');
        plot_firing_rates(m_res, active);
        plot_avalanches(m_res, active);
        if cfg.run_ising || cfg.run_tree_ising
            plot_thermodynamics(m_res, active);
        end

        stack_drug = active{end};
        plot_trace_event_stack(m_res.(stack_drug).highres.F_awake, ...
                               m_res.(stack_drug).highres.events_awake, ...
                               m_res.(stack_drug).sort_idx.peak_time);

        if cfg.plot_diagnostics
            plot_signal_skewness(m_res, active);
            plot_coactivity_scatter(m_res, active, 'splithalf');
            plot_coactivity_scatter(m_res, active, 'state');
            if cfg.run_rbm, plot_rbm_results(m_res, active); end
        end
    end
end

if numel(target_mice) > 1 || strcmpi(cfg.mode, 'cohort')
    plot_cohort_summary(cohort);
end

if cfg.run_snn && isfield(snn, 'table') && ~isempty(snn.table)
    plot_snn_results(snn, cohort);
end

fprintf('\nPipeline complete.\n');