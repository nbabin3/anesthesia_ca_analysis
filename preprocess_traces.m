% preprocess_traces.m
function [F_clean, F0, keep_mask] = preprocess_traces(F, Fneu, iscell, neuropil_factor, frame_rate)
    % PREPROCESS_TRACES - Cleans, normalizes, and filters Suite2p traces
    
    if nargin < 4 || isempty(neuropil_factor)
        neuropil_factor = 0.7; 
    end
    
    if nargin < 5 || isempty(frame_rate)
        frame_rate = 30; 
    end

    % 1. Initial cell filter (if iscell is provided)
    if ~isempty(iscell) && size(iscell, 1) == size(F, 1)
        keep_mask = iscell(:, 1) == 1;
    else
        keep_mask = true(size(F, 1), 1);
    end
    
    F = F(keep_mask, :);
    Fneu = Fneu(keep_mask, :);
    
    % 2. Remove totally silent cells (flatlines)
    % Check the standard deviation. A value near 0 means the cell is completely dead.
    trace_std = std(F, 0, 2);
    active_cells = trace_std > 1e-6; 
    
    if sum(~active_cells) > 0
        fprintf('    [Preprocess] Dropping %d totally silent cell(s).\n', sum(~active_cells));
        
        F = F(active_cells, :);
        Fneu = Fneu(active_cells, :);
        
        % Safely update the keep_mask to report back to the master script
        idx_true = find(keep_mask);
        keep_mask(idx_true(~active_cells)) = false;
        
        if isempty(iscell)
            keep_mask = active_cells;
        end
    end

    % 3. Neuropil Subtraction
    F_corr = F - (neuropil_factor * Fneu);
    F0 = mean(F_corr, 2);
    % F0(F0 < 1) = 1; 
    
    % 4. Native array division
    % F_clean = (F_corr - F0) ./ F0;
    % F_clean = F_corr - F0;
    F_clean = F_corr;
    
    % 5. JOSSELYN ET AL. METHOD: Gaussian smoothing with sigma = 1 second

    % HANDLED BY get_events_oasis:

        % sigma_frames = frame_rate;
        % window_size = max(5, round(5 * sigma_frames));
        % 
        % F_clean = smoothdata(F_clean, 2, 'gaussian', window_size);
end