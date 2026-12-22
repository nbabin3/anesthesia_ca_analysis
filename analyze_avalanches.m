function [sizes, durations, frames, theta_final] = analyze_avalanches(events)
% ANALYZE_AVALANCHES - Extracts neuronal avalanches from population activity
% using data-driven log-normal thresholding (Capek et al., 2023).
%
% Pure base-MATLAB implementation (no Image Processing Toolbox required).

    pop_activity = sum(events, 1);
    max_pop = floor(max(pop_activity));

    if isempty(max_pop) || max_pop <= 0
        sizes = []; durations = []; frames = zeros(0, 2); theta_final = 0;
        return;
    end

    % 1. Generate N(Theta) curve: count contiguous supra-threshold excursions
    theta_range = 1:max_pop;
    N_theta = zeros(size(theta_range));
    for i = 1:numel(theta_range)
        is_active = pop_activity > theta_range(i);
        N_theta(i) = sum(diff([false, is_active, false]) == 1);
    end

    total_N = sum(N_theta);
    if total_N == 0
        sizes = []; durations = []; frames = zeros(0, 2); theta_final = 0;
        return;
    end

    % 2. Fit log-normal parameters to N(Theta) and set threshold = mu - 2*sigma
    weights   = N_theta / total_N;
    log_theta = log(theta_range);
    mu_log    = sum(weights .* log_theta);
    sigma_log = sqrt(sum(weights .* (log_theta - mu_log).^2));
    theta_final = exp(mu_log - 2 * sigma_log);

    % 3. Extract contiguous avalanches above theta_final
    is_active_final = pop_activity > theta_final;
    edges  = diff([false, is_active_final, false]);
    starts = find(edges == 1);
    ends   = find(edges == -1) - 1;

    if isempty(starts)
        sizes = []; durations = []; frames = zeros(0, 2);
        return;
    end

    durations = ends - starts + 1;
    cs        = [0, cumsum(pop_activity)];
    sizes     = cs(ends + 1) - cs(starts);
    frames    = [starts(:), ends(:)];
end