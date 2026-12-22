function [sizes, durations, frames, theta_eff, stats] = analyze_avalanches(events)
% ANALYZE_AVALANCHES - Extracts neuronal avalanches using Capek et al. (2023)
% log-normal thresholding with integer-floor singleton protection, weighted
% scaling exponent chi, discrete CSN MLE (tau, alpha), Deviation from
% Criticality Coefficient (DCC), and subsampling-invariant branching ratio sigma.

    pop_activity = sum(double(events > 0), 1);
    max_pop = floor(max(pop_activity));

    stats = struct('theta_raw', 0, 'theta_eff', 0, 'count', 0, ...
                   'chi', NaN, 'tau', NaN, 'alpha', NaN, ...
                   'chi_pred', NaN, 'DCC', NaN, ...
                   'branching_sigma', estimate_branching_mr(pop_activity), ...
                   'unique_L', [], 'mean_S', [], 'counts_L', [], 'fit_poly', []);

    if isempty(max_pop) || max_pop <= 0
        sizes = []; durations = []; frames = zeros(0, 2); theta_eff = 0;
        return;
    end

    % 1. Generate N(Theta) curve (contiguous supra-threshold excursions)
    theta_range = 1:max_pop;
    N_theta = zeros(size(theta_range));
    for i = 1:numel(theta_range)
        is_active = pop_activity > theta_range(i);
        N_theta(i) = sum(diff([false, is_active, false]) == 1);
    end

    total_N = sum(N_theta);
    if total_N == 0
        sizes = []; durations = []; frames = zeros(0, 2); theta_eff = 0;
        return;
    end

    % 2. Log-normal fit to N(Theta) -> Capek threshold exp(mu - 2*sigma)
    weights   = N_theta / total_N;
    log_theta = log(theta_range);
    mu_log    = sum(weights .* log_theta);
    sigma_log = sqrt(sum(weights .* (log_theta - mu_log).^2));
    theta_raw = exp(mu_log - 2 * sigma_log);

    % Enforce floor >= 1.0 so lone 1-neuron spikes are never counted as cascades
    theta_eff = max(1.0, theta_raw);
    stats.theta_raw = theta_raw;
    stats.theta_eff = theta_eff;

    % 3. Extract contiguous avalanches above theta_eff
    is_active_final = pop_activity > theta_eff;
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

    % Filter out any single-spike artifacts (S < 2)
    keep = sizes >= 2;
    sizes     = sizes(keep);
    durations = durations(keep);
    frames    = frames(keep, :);
    stats.count = numel(sizes);

    if stats.count < 5
        return;
    end

    % 4. Count-weighted log-log regression for <S>(L) ~ L^chi
    [unique_L, ~, grp] = unique(durations);
    mean_S   = accumarray(grp(:), sizes(:), [], @mean)';
    counts_L = accumarray(grp(:), 1)';

    stats.unique_L = unique_L;
    stats.mean_S   = mean_S;
    stats.counts_L = counts_L;

    % Prefer durations observed >= 3 times to prevent noisy tail leverage
    fit_mask = counts_L >= 3;
    if sum(fit_mask) < 2
        fit_mask = true(size(unique_L));
    end

    if sum(fit_mask) >= 2
        x = log10(unique_L(fit_mask))';
        y = log10(mean_S(fit_mask))';
        w = counts_L(fit_mask)';
        W = diag(w);
        X = [x, ones(size(x))];
        beta_w = (X' * W * X) \ (X' * W * y);
        stats.chi      = beta_w(1);
        stats.fit_poly = beta_w';
    end

    % 5. Discrete Clauset-Shalizi-Newman MLE for tau (size) and alpha (duration)
    stats.tau   = discrete_powerlaw_mle(sizes);
    stats.alpha = discrete_powerlaw_mle(durations);

    if isfinite(stats.tau) && isfinite(stats.alpha) && stats.tau > 1 && isfinite(stats.chi)
        stats.chi_pred = (stats.alpha - 1) / (stats.tau - 1);
        stats.DCC      = abs(stats.chi_pred - stats.chi);
    end
end

function gamma_hat = discrete_powerlaw_mle(x)
    % Continuous-corrected discrete power-law MLE (Clauset et al., 2009)
    x = x(x >= 1);
    if numel(x) < 10 || numel(unique(x)) < 3
        gamma_hat = NaN;
        return;
    end

    x_min = min(x);
    denom = sum(log(x / (x_min - 0.5)));
    if denom <= 0
        gamma_hat = NaN;
    else
        gamma_hat = 1 + numel(x) / denom;
    end
end

function sigma_hat = estimate_branching_mr(A)
    % Subsampling-invariant multistep regression branching ratio (Wilting & Priesemann, 2018)
    A = A(:);
    T = numel(A);
    k_max = min(15, floor(T / 10));
    if k_max < 2 || var(A) < 1e-12
        sigma_hat = NaN;
        return;
    end

    rk = zeros(1, k_max);
    for k = 1:k_max
        a1 = A(1:(end - k));
        a2 = A((1 + k):end);
        v1 = var(a1);
        if v1 > 1e-12
            c = cov(a1, a2);
            rk(k) = c(1, 2) / v1;
        else
            rk(k) = 0;
        end
    end

    % Use initial contiguous positive autocorrelation lags before noise crossing
    first_nonpos = find(rk <= 0, 1, 'first');
    if isempty(first_nonpos)
        k_end = k_max;
    else
        k_end = first_nonpos - 1;
    end

    if k_end < 2
        sigma_hat = NaN;
        return;
    end

    ks = (1:k_end)';
    ys = log(rk(1:k_end))';
    ws = (rk(1:k_end).^2)';
    W  = diag(ws);
    X  = [ks, ones(size(ks))];
    b  = (X' * W * X) \ (X' * W * ys);
    sigma_hat = min(max(exp(b(1)), 0), 1.5);
end