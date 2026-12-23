function [F_clean, F0, keep_mask, stat_clean, fetched_files] = preprocess_traces(F_or_dir, Fneu, iscell, neuropil_factor)
% PREPROCESS_TRACES - Loads (optional, with automatic DataLad phantom-file
% fetching), filters, and neuropil-corrects Suite2p traces.
%
% Usage:
%   [F_clean, F0, keep_mask, stat_clean, fetched] = preprocess_traces(suite2p_dir, neuropil_factor [, datalad_opts])
%   [F_clean, F0, keep_mask]                      = preprocess_traces(F, Fneu, iscell, neuropil_factor)
%
% datalad_opts (optional 3rd arg when 1st arg is suite2p_dir):
%   struct with .auto_get (true) and .cmd ('')

    stat_clean    = [];
    fetched_files = {};

    if ischar(F_or_dir) || isstring(F_or_dir)
        suite2p_dir = char(F_or_dir);
        if nargin < 2 || isempty(Fneu), neuropil_factor = 0.7; else, neuropil_factor = Fneu; end

        auto_dl = true;
        dl_cmd  = '';
        if nargin >= 3 && isstruct(iscell)
            if isfield(iscell, 'auto_get'), auto_dl = logical(iscell.auto_get); end
            if isfield(iscell, 'cmd'),      dl_cmd  = iscell.cmd; end
        end

        req_names = {'F.npy', 'Fneu.npy', 'iscell.npy'};
        if nargout >= 4
            req_names{end + 1} = 'stat.npy';
        end
        req_paths = cellfun(@(fn) fullfile(suite2p_dir, fn), req_names, 'UniformOutput', false);

        if auto_dl
            [~, fetched_files] = cache_utils.ensure_datalad_files(req_paths, dl_cmd);
        end

        for k = 1:numel(req_paths)
            if ~isfile(req_paths{k})
                error('Required Suite2p file missing (or unfetched DataLad phantom): %s', req_paths{k});
            end
        end

        F      = readNPY(fullfile(suite2p_dir, 'F.npy'));
        Fneu   = readNPY(fullfile(suite2p_dir, 'Fneu.npy'));
        iscell = readNPY(fullfile(suite2p_dir, 'iscell.npy'));

        if nargout >= 4
            np = py.importlib.import_module('numpy');
            stat_py_list = cell(np.load(fullfile(suite2p_dir, 'stat.npy'), pyargs('allow_pickle', true)).tolist());
        else
            stat_py_list = [];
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

    F_valid    = F(valid_cells, :);
    Fneu_valid = Fneu(valid_cells, :);

    % 2. Drop flatline / silent ROIs
    active_cells = std(F_valid, 0, 2) > 1e-6;
    if any(~active_cells)
        fprintf('    [Preprocess] Dropping %d totally silent cell(s).\n', sum(~active_cells));
    end

    F_valid    = F_valid(active_cells, :);
    Fneu_valid = Fneu_valid(active_cells, :);
    keep_mask  = active_cells; % Indexed relative to iscell(:,1)==1 (matches CASCADE spike_prob)

    if ~isempty(stat_py_list)
        stat_valid = cellfun(@(x) struct(x), stat_py_list(valid_cells));
        stat_clean = stat_valid(keep_mask);
    end

    % 3. Neuropil subtraction
    F_clean = F_valid - (neuropil_factor * Fneu_valid);
    F0      = mean(F_clean, 2);
end