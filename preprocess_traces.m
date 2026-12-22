function [F_clean, F0, keep_mask, stat_clean] = preprocess_traces(F_or_dir, Fneu, iscell, neuropil_factor)
% PREPROCESS_TRACES - Loads (optional), filters, and neuropil-corrects Suite2p traces.
%
% Usage:
%   [F_clean, F0, keep_mask, stat_clean] = preprocess_traces(suite2p_dir, neuropil_factor)
%   [F_clean, F0, keep_mask]             = preprocess_traces(F, Fneu, iscell, neuropil_factor)

    stat_clean = [];
    if ischar(F_or_dir) || isstring(F_or_dir)
        suite2p_dir = char(F_or_dir);
        if nargin < 2 || isempty(Fneu), neuropil_factor = 0.7; else, neuropil_factor = Fneu; end

        req_files = {'F.npy', 'Fneu.npy', 'iscell.npy'};
        for k = 1:numel(req_files)
            if ~isfile(fullfile(suite2p_dir, req_files{k}))
                error('Required Suite2p file missing: %s', fullfile(suite2p_dir, req_files{k}));
            end
        end

        F = readNPY(fullfile(suite2p_dir, 'F.npy'));
        Fneu = readNPY(fullfile(suite2p_dir, 'Fneu.npy'));
        iscell = readNPY(fullfile(suite2p_dir, 'iscell.npy'));

        if nargout >= 4
            stat_path = fullfile(suite2p_dir, 'stat.npy');
            if ~isfile(stat_path)
                error('Required Suite2p file missing: %s', stat_path);
            end
            np = py.importlib.import_module('numpy');
            stat_py_list = cell(np.load(stat_path, pyargs('allow_pickle', true)).tolist());
        end
    else
        F = F_or_dir;
        if nargin < 3, iscell = []; end
        if nargin < 4 || isempty(neuropil_factor), neuropil_factor = 0.7; end
        stat_py_list = [];
    end

    % 1. Initial ROI validity filter
    if ~isempty(iscell) && size(iscell, 1) == size(F, 1)
        valid_cells = iscell(:, 1) == 1;
    else
        valid_cells = true(size(F, 1), 1);
    end

    F_valid = F(valid_cells, :);
    Fneu_valid = Fneu(valid_cells, :);

    % 2. Drop flatline / silent ROIs
    active_cells = std(F_valid, 0, 2) > 1e-6;
    if any(~active_cells)
        fprintf('    [Preprocess] Dropping %d totally silent cell(s).\n', sum(~active_cells));
    end

    F_valid = F_valid(active_cells, :);
    Fneu_valid = Fneu_valid(active_cells, :);

    % keep_mask is relative to valid_cells (matching CASCADE spike_prob indexing)
    keep_mask = active_cells;

    if ~isempty(stat_py_list)
        stat_valid = cellfun(@(x) struct(x), stat_py_list(valid_cells));
        stat_clean = stat_valid(keep_mask);
    end

    % 3. Neuropil subtraction
    F_clean = F_valid - (neuropil_factor * Fneu_valid);
    F0 = mean(F_clean, 2);
end