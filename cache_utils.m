classdef cache_utils
% CACHE_UTILS - Deterministic parameter fingerprinting, systematic result
% caching, multi-mouse discovery, and automatic DataLad phantom-file fetching.

    properties (Constant)
        PIPELINE_VERSION = '3.1';
    end

    methods (Static)
        function [param_hash, cfg_sig] = fingerprint_cfg(cfg)
            % Hash ONLY analysis-affecting parameters (excludes display/path/datalad flags)
            cfg_sig = struct();
            cfg_sig.pipeline_version   = cache_utils.PIPELINE_VERSION;
            cfg_sig.sessions           = sort(cellstr(cfg.sessions));
            cfg_sig.neuropil_factor    = cfg.neuropil_factor;
            cfg_sig.frame_rate         = cfg.frame_rate;
            cfg_sig.analyze_binned     = logical(cfg.analyze_binned);
            cfg_sig.bin_size           = cfg.bin_size;
            cfg_sig.avalanche_bin_size = cfg.avalanche_bin_size;
            cfg_sig.event_method       = lower(char(cfg.event_method));
            cfg_sig.event_opts         = cache_utils.sort_struct(cfg.event_opts);

            cfg_sig.run_ising             = logical(cfg.run_ising);
            cfg_sig.run_ising_grid_search = logical(cfg.run_ising_grid_search);
            cfg_sig.ising_decay           = cfg.ising_decay;
            cfg_sig.num_ising_samples     = cfg.num_ising_samples;

            cfg_sig.run_rbm               = logical(cfg.run_rbm);
            cfg_sig.num_hidden_units      = cfg.num_hidden_units;
            cfg_sig.rbm_epochs            = cfg.rbm_epochs;
            cfg_sig.num_rbm_samples       = cfg.num_rbm_samples;

            cfg_sig.run_ddc               = logical(cfg.run_ddc);
            cfg_sig.ddc_mode              = lower(char(cfg.ddc_mode));
            cfg_sig.ddc_relu_thresh       = cfg.ddc_relu_thresh;
            cfg_sig.ddc_tau               = cfg.ddc_tau;

            cfg_sig.run_tree_ising        = logical(cfg.run_tree_ising);
            cfg_sig.hierarchy_source      = lower(char(cfg.hierarchy_source));

            json_str   = jsonencode(cache_utils.sort_struct(cfg_sig));
            param_hash = cache_utils.sha256_short(json_str, 12);
        end

        function dirs = ensure_output_dirs(output_root)
            dirs.root   = output_root;
            dirs.mice   = fullfile(output_root, 'mice');
            dirs.cohort = fullfile(output_root, 'cohort');
            dirs.snn    = fullfile(output_root, 'snn');
            fns = fieldnames(dirs);
            for k = 1:numel(fns)
                if ~isfolder(dirs.(fns{k}))
                    mkdir(dirs.(fns{k}));
                end
            end
        end

        function p = mouse_cache_path(dirs, mouse_id, param_hash)
            p = fullfile(dirs.mice, sprintf('mouse_%s_%s.mat', char(mouse_id), param_hash));
        end

        function [hit, payload] = load_if_cached(mat_path, expected_hash, force_recompute)
            hit = false;
            payload = struct();
            if force_recompute || ~isfile(mat_path)
                return;
            end
            try
                loaded = load(mat_path);
                if isfield(loaded, 'meta') && isfield(loaded.meta, 'param_hash') && ...
                        strcmp(loaded.meta.param_hash, expected_hash)
                    % Guard against empty-session caches (e.g., mouse missing CASCADE files)
                    if isfield(loaded.meta, 'sessions_found') && isempty(loaded.meta.sessions_found)
                        return;
                    end
                    hit = true;
                    payload = loaded;
                end
            catch ME
                warning('cache_utils: Failed to read cache %s (%s). Recomputing.', mat_path, ME.message);
            end
        end

        function save_with_meta(mat_path, data_struct, meta)
            save(mat_path, '-struct', 'data_struct', '-v7.3');
            save(mat_path, 'meta', '-append');

            [folder, stem] = fileparts(mat_path);
            json_path = fullfile(folder, [stem '_meta.json']);
            fid = fopen(json_path, 'w');
            if fid ~= -1
                cleanup = onCleanup(@() fclose(fid));
                try
                    json_txt = jsonencode(meta, 'PrettyPrint', true);
                catch
                    json_txt = jsonencode(meta);
                end
                fprintf(fid, '%s\n', json_txt);
            end
        end

        function mouse_ids = discover_mice(T_meta, base_dir)
            if isnumeric(T_meta.Mouse)
                raw_ids = unique(T_meta.Mouse);
                raw_ids = raw_ids(isfinite(raw_ids));
                all_ids = arrayfun(@(m) sprintf('%d', m), raw_ids, 'UniformOutput', false);
            else
                all_ids = cellstr(unique(string(T_meta.Mouse)));
                all_ids = all_ids(~cellfun(@isempty, all_ids));
            end
            keep = cellfun(@(id) isfolder(fullfile(base_dir, id)), all_ids);
            mouse_ids = sort(all_ids(keep));
        end

        % -----------------------------------------------------------------
        % DataLad / git-annex Phantom-File Helpers
        % -----------------------------------------------------------------
        function dl_bin = find_datalad(custom_cmd)
            % Locate datalad binary even when GUI MATLAB does not inherit Homebrew/Conda PATH
            dl_bin = '';
            if nargin >= 1 && ~isempty(custom_cmd)
                cand = char(string(custom_cmd));
                if isfile(cand)
                    dl_bin = cand; return;
                end
                [st, out] = system(sprintf('command -v "%s"', cand));
                if st == 0 && ~isempty(strtrim(out))
                    dl_bin = strtrim(out); return;
                end
            end

            [st, out] = system('command -v datalad');
            if st == 0 && ~isempty(strtrim(out))
                dl_bin = strtrim(out); return;
            end

            home_dir = char(java.lang.System.getProperty('user.home'));
            candidates = { ...
                '/opt/homebrew/bin/datalad', ...
                '/usr/local/bin/datalad', ...
                fullfile(home_dir, '.local', 'bin', 'datalad'), ...
                fullfile(home_dir, 'miniconda3', 'bin', 'datalad'), ...
                fullfile(home_dir, 'anaconda3', 'bin', 'datalad'), ...
                fullfile(home_dir, 'miniforge3', 'bin', 'datalad'), ...
                fullfile(home_dir, 'mambaforge', 'bin', 'datalad')};

            % Also probe conda/mamba environments (e.g. ~/miniconda3/envs/*/bin/datalad)
            env_roots = {fullfile(home_dir, 'miniconda3', 'envs'), ...
                         fullfile(home_dir, 'anaconda3', 'envs'), ...
                         fullfile(home_dir, 'miniforge3', 'envs'), ...
                         fullfile(home_dir, 'mambaforge', 'envs')};
            for r = 1:numel(env_roots)
                if isfolder(env_roots{r})
                    hits = dir(fullfile(env_roots{r}, '*', 'bin', 'datalad'));
                    for h = 1:numel(hits)
                        candidates{end + 1} = fullfile(hits(h).folder, hits(h).name); %#ok<AGROW>
                    end
                end
            end

            for k = 1:numel(candidates)
                if isfile(candidates{k})
                    dl_bin = candidates{k};
                    return;
                end
            end
        end

        function tf = is_phantom_symlink(filepath)
            % True when filepath is a git-annex dangling symlink awaiting `datalad get`
            tf = false;
            if isfile(filepath)
                return;
            end
            try
                jpath = java.nio.file.Paths.get(char(filepath), javaArray('java.lang.String', 0));
                tf = java.nio.file.Files.isSymbolicLink(jpath);
            catch
                tf = false;
            end
        end

        function [ok, fetched_files] = ensure_datalad_files(file_list, custom_cmd)
            % Automatically runs `datalad get` on any phantom symlinks in file_list.
            if ischar(file_list) || isstring(file_list)
                file_list = {char(file_list)};
            end
            if nargin < 2, custom_cmd = ''; end

            fetched_files = {};
            to_fetch = {};
            for k = 1:numel(file_list)
                p = char(file_list{k});
                if cache_utils.is_phantom_symlink(p)
                    to_fetch{end + 1} = p; %#ok<AGROW>
                end
            end

            if isempty(to_fetch)
                ok = all(cellfun(@isfile, file_list));
                return;
            end

            dl_bin = cache_utils.find_datalad(custom_cmd);
            if isempty(dl_bin)
                warning('cache_utils: Found %d DataLad phantom file(s) but could not locate `datalad`. Set cfg.datalad_cmd.', numel(to_fetch));
                ok = false;
                return;
            end

            [dl_dir, ~] = fileparts(dl_bin);
            quoted = cellfun(@(p) sprintf('"%s"', p), to_fetch, 'UniformOutput', false);
            env_path = sprintf('PATH="%s:/opt/homebrew/bin:/usr/local/bin:$PATH"', dl_dir);
            cmd = sprintf('%s "%s" get %s', env_path, dl_bin, strjoin(quoted, ' '));

            fprintf('    [DataLad] Fetching %d phantom file(s)...\n', numel(to_fetch));
            [st, out] = system(cmd);
            if st ~= 0
                warning('cache_utils: `datalad get` failed (status %d):\n%s', st, strtrim(out));
            end

            fetched_files = to_fetch(cellfun(@isfile, to_fetch));
            ok = all(cellfun(@isfile, file_list));
        end

        function drop_datalad_files(file_list, custom_cmd)
            if isempty(file_list), return; end
            if ischar(file_list) || isstring(file_list), file_list = {char(file_list)}; end
            if nargin < 2, custom_cmd = ''; end

            dl_bin = cache_utils.find_datalad(custom_cmd);
            if isempty(dl_bin), return; end

            existing = file_list(cellfun(@isfile, file_list));
            if isempty(existing), return; end

            [dl_dir, ~] = fileparts(dl_bin);
            quoted = cellfun(@(p) sprintf('"%s"', p), existing, 'UniformOutput', false);
            cmd = sprintf('PATH="%s:/opt/homebrew/bin:/usr/local/bin:$PATH" "%s" drop %s', ...
                dl_dir, dl_bin, strjoin(quoted, ' '));
            fprintf('    [DataLad] Dropping %d fetched file(s) to reclaim disk space...\n', numel(existing));
            [st, out] = system(cmd);
            if st ~= 0
                warning('cache_utils: `datalad drop` failed:\n%s', strtrim(out));
            end
        end

        function s_out = sort_struct(s_in)
            if ~isstruct(s_in), s_out = s_in; return; end
            fns = sort(fieldnames(s_in));
            s_out = struct();
            for k = 1:numel(fns)
                v = s_in.(fns{k});
                if isstruct(v) && isscalar(v)
                    v = cache_utils.sort_struct(v);
                end
                s_out.(fns{k}) = v;
            end
        end

        function hex_short = sha256_short(str_in, n_chars)
            if nargin < 2, n_chars = 12; end
            md = java.security.MessageDigest.getInstance('SHA-256');
            bytes = md.digest(uint8(char(str_in)));
            hex_full = lower(reshape(dec2hex(typecast(bytes, 'uint8'), 2)', 1, []));
            hex_short = hex_full(1:min(n_chars, numel(hex_full)));
        end
    end
end
