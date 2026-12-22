function [sizes, durations, frames, theta_eff, stats] = analyze_avalanches(events, fps, pop_continuous)
% ANALYZE_AVALANCHES - Extracts neuronal avalanches using Capek et al. (2023)
% log-normal thresholding with integer-floor singleton protection, count-weighted
% scaling exponent chi, KS-optimal discrete CSN MLE (tau, alpha), Deviation from
% Criticality Coefficient (DCC), and nonlinear profile-LS branching ratio sigma
% plus bin-invariant intrinsic timescale tau_MR (ms) (Wilting & Priesemann, 2018).

    if nargin < 2 || isempty(fps), fps = 30; end
    if nargin < 3, pop_continuous = []; end

    dt_ms = 1000 / fps;
    pop_activity = sum(double(events > 0), 1);
    max_pop = floor(max(pop_activity));

    [sig_bin, mr_r2] = estimate_branching_mr(pop_activity, fps);
    tau_mr_ms = branching_to_timescale_ms(sig_bin, dt_ms);

    if ~isempty(pop_continuous)
        [sig_cont, ~] = estimate_branching_mr(pop_continuous, fps);
        tau_mr_cont_ms = branching_to_timescale_ms(sig_cont, dt_ms);
    else
        sig_cont = NaN;
        tau_mr_cont_ms = NaN;
    end

    stats = struct('theta_raw', 0, 'theta_eff', 0, 'count', 0, ...
                   'chi', NaN, 'tau', NaN, 'tau_xmin', NaN, ...
                   'alpha', NaN, 'alpha_xmin', NaN, ...
                   'chi_pred', NaN, 'DCC', NaN, ...
                   'branching_sigma', sig_bin, 'branching_mr_r2', mr_r2, ...
                   'tau_mr_ms', tau_mr_ms, ...
                   'branching_sigma_cont', sig_cont, 'tau_mr_cont_ms', tau_mr_cont_ms, ...
                   'unique_L', [], 'mean_S', [], 'counts_L', [], 'fit_poly', []);

    if isempty(max_pop) || max_pop <= 0
        sizes = []; durations = []; frames = zeros(0, 2); theta_eff = 0;
        return;
    end

    % 1. Generate N(Theta) curve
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

    % 2. Log-normal fit -> Capek threshold exp(mu - 2*sigma), floored at 1.0
    weights   = N_theta / total_N;
    log_theta = log(theta_range);
    mu_log    = sum(weights .* log_theta);
    sigma_log = sqrt(sum(weights .* (log_theta - mu_log).^2));
    theta_raw = exp(mu_log - 2 * sigma_log);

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

    % 5. KS-optimal discrete Clauset-Shalizi-Newman MLE for tau and alpha
    [stats.tau,   stats.tau_xmin]   = discrete_powerlaw_ks_mle(sizes, 30);
    [stats.alpha, stats.alpha_xmin] = discrete_powerlaw_ks_mle(durations, 30);

    if isfinite(stats.tau) && isfinite(stats.alpha) && stats.tau > 1 && isfinite(stats.chi)
        stats.chi_pred = (stats.alpha - 1) / (stats.tau - 1);
        stats.DCC      = abs(stats.chi_pred - stats.chi);
    end
end

function [best_gamma, best_xmin] = discrete_powerlaw_ks_mle(x, min_tail)
    % Clauset-Shalizi-Newman (2009) KS-optimal x_min selection + discrete MLE
    x = sort(round(x(x >= 1)));
    best_gamma = NaN;
    best_xmin  = NaN;

    uniq_x = unique(x);
    if numel(x) < 15 || numel(uniq_x) < 3
        return;
    end

    min_tail = min(min_tail, max(15, floor(0.4 * numel(x))));
    % Test up to 15 candidate lower cutoffs retaining >= min_tail events & >= 3 unique values
    cand_xmins = uniq_x(1:min(15, numel(uniq_x) - 2));
    best_ks = Inf;

    for xm = cand_xmins(:)'
        tail = x(x >= xm);
        if numel(tail) < min_tail || numel(unique(tail)) < 3
            break;
        end
        denom = sum(log(tail / (xm - 0.5)));
        if denom <= 0, continue; end
        g = 1 + numel(tail) / denom;
        if ~isfinite(g) || g <= 1.05 || g > 8.0, continue; end

        % Exact discrete empirical vs truncated power-law CDF KS statistic
        k_max = tail(end);
        ks_vals = xm:k_max;
        pmf = ks_vals .^ (-g);
        cdf_model = cumsum(pmf) / sum(pmf);

        counts = histcounts(tail, [ks_vals - 0.5, k_max + 0.5]);
        cdf_emp = cumsum(counts) / numel(tail);

        ks_dist = max(abs(cdf_emp - cdf_model));
        if ks_dist < best_ks
            best_ks    = ks_dist;
            best_gamma = g;
            best_xmin  = xm;
        end
    end
end

function tau_ms = branching_to_timescale_ms(sigma_hat, dt_ms)
    if ~isfinite(sigma_hat) || sigma_hat <= 0.01
        tau_ms = 0;
    elseif sigma_hat >= 0.999
        tau_ms = Inf;
    else
        tau_ms = -dt_ms / log(sigma_hat);
    end
end

function [sigma_hat, r2_fit] = estimate_branching_mr(A, fps)
    % Subsampling-invariant MR branching ratio (Wilting & Priesemann, 2018)
    A = double(A(:));
    T = numel(A);
    k_max = min(max(15, round(fps)), floor(T / 10));

    if k_max < 3 || var(A) < 1e-12
        sigma_hat = NaN; r2_fit = NaN;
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
        end
    end

    k_start = 1;
    if rk(1) < rk(2) && k_max >= 4
        k_start = 2;
    end
    ks = k_start:k_max;
    y  = rk(ks);

    if max(y) <= 0
        sigma_hat = 0; r2_fit = 0;
        return;
    end

    m_coarse = linspace(0.05, 1.05, 201);
    [m_best, ~] = profile_ls_exp(ks, y, m_coarse);

    m_fine = linspace(max(0.01, m_best - 0.01), min(1.05, m_best + 0.01), 41);
    [sigma_hat, b_best] = profile_ls_exp(ks, y, m_fine);

    y_pred = b_best * (sigma_hat .^ ks);
    ss_tot = sum((y - mean(y)).^2);
    r2_fit = 1 - sum((y - y_pred).^2) / max(ss_tot, eps);
end

function [m_best, b_best] = profile_ls_exp(ks, y, m_grid)
    best_sse = Inf;
    m_best   = m_grid(1);
    b_best   = 0;
    for m = m_grid
        mk  = m .^ ks;
        den = sum(mk.^2);
        b   = max(0, sum(y .* mk) / max(den, eps));
        sse = sum((y - b * mk).^2);
        if sse < best_sse
            best_sse = sse;
            m_best   = m;
            b_best   = b;
        end
    end
end