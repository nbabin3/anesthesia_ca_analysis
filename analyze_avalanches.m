% analyze_avalanches.m
function [sizes, durations, frames, theta_final] = analyze_avalanches(events)
    % ANALYZE_AVALANCHES - Extracts neuronal avalanches from population activity
    % Uses the data-driven log-normal thresholding from Capek et al. (2023).
    
    % 1. Calculate Global Population Activity
    pop_activity = sum(events, 1);
    max_pop = max(pop_activity);
    
    if max_pop <= 0
        sizes = []; durations = []; theta_final = 0;
        return;
    end
    
    % 2. Generate the N(Theta) Curve
    % Test every integer threshold from 1 up to the maximum spike count
    theta_range = 1:max_pop; 
    N_theta = zeros(size(theta_range));
    
    for i = 1:length(theta_range)
        is_active = pop_activity > theta_range(i);
        % bwconncomp rapidly counts the number of contiguous active blocks
        cc = bwconncomp(is_active);
        N_theta(i) = cc.NumObjects - 1;
    end
    
    % 3. Fit the Log-Normal Distribution
    % We treat N_theta as a frequency distribution to estimate mu and sigma natively
    weights = N_theta / sum(N_theta);
    
    if sum(weights) == 0
        sizes = []; durations = []; theta_final = 0;
        return;
    end
    
    % Calculate the log-normal shape parameters (mu and sigma of the natural log)
    log_theta = log(theta_range);
    mu_log = sum(weights .* log_theta);
    sigma_log = sqrt(sum(weights .* (log_theta - mu_log).^2));
    
    % 4. Calculate Final Threshold (Capek: Theta = mu - 2*sigma)
    % We evaluate this in log-space and convert back to linear space 
    % to ensure the threshold remains > 0.
    theta_final = exp(mu_log - 2 * sigma_log);
    % theta_final = exp(mu_log + 0 * sigma_log);
    
    % 5. Extract Avalanches using the newly calculated threshold
    is_active_final = pop_activity > theta_final;
    
    % Extract the exact frame indices of avalanches
    props = regionprops(is_active_final, pop_activity, 'Area', 'PixelValues', 'PixelIdxList');
    
    if isempty(props)
        sizes = []; durations = []; frames = [];
        return;
    end
    
    % L = Duration (bins), S = Size (total spikes)
    durations = [props.Area];
    sizes = cellfun(@sum, {props.PixelValues});
    
    % Extract Start and End frames for each avalanche
    num_avalanches = length(props);
    frames = zeros(num_avalanches, 2);
    
    for i = 1:num_avalanches
        idx = props(i).PixelIdxList;
        % Column 1: Start Frame, Column 2: End Frame
        frames(i, 1) = idx(1);
        frames(i, 2) = idx(end);
    end
end