% get_events.m
function events = get_events(F_z)
    % GET_EVENTS - Calcium transient detection
    % F_z MUST be pre-Z-scored across the entire concatenated recording 
    % to preserve relative state dynamics.
    
    [N_cells, N_frames] = size(F_z);
    events = zeros(N_cells, N_frames);

    % subtract the mean, ensure standard baseline for evaluating spiking
    F_z = F_z - mean(F_z, 2);
    
    % event threshold, standard deviations above the GLOBAL mean
    local_threshold = 1; 
    
    warning('off', 'signal:findpeaks:largeMinPeakHeight');
    
    for i = 1:N_cells
        trace = F_z(i, :);
        
        if max(trace, [], 'omitnan') >= local_threshold
            [~, locs] = findpeaks(trace, 'MinPeakHeight', local_threshold);
            events(i, locs) = 1;
        end
    end
    
    warning('on', 'signal:findpeaks:largeMinPeakHeight');
end