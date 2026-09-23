% get_events_scipy.m
function [events] = get_events_scipy(F_traces, height, distance, prominence)
    % GET_EVENTS_SCIPY - Calcium transient detection mimicking SciPy's find_peaks
    %
    % Inputs:
    %   F_traces   : Calcium trace matrix (N_cells x N_frames)
    %   height     : Minimum peak height (absolute value)
    %   distance   : Minimum horizontal distance between peaks (in frames)
    %   prominence : Minimum peak prominence (height relative to local baseline)
    
    % Default parameters based on your paper quote
    if nargin < 2 || isempty(height), height = 0.5; end
    if nargin < 3 || isempty(distance), distance = 10; end
    if nargin < 4 || isempty(prominence), prominence = 0.5; end

    [N_cells, N_frames] = size(F_traces);
    events = zeros(N_cells, N_frames);
    
    % Mute warnings for silent cells that never cross the threshold
    warning('off', 'signal:findpeaks:largeMinPeakHeight');
    
    for i = 1:N_cells
        trace = F_traces(i, :);
        
        % Safeguard: Only run if the cell physically crosses the absolute height
        if max(trace, [], 'omitnan') >= height
            [~, locs] = findpeaks(trace, ...
                'MinPeakHeight', height, ...
                'MinPeakDistance', distance, ...
                'MinPeakProminence', prominence);
            
            events(i, locs) = 1;
        end
    end
    
    warning('on', 'signal:findpeaks:largeMinPeakHeight');
end