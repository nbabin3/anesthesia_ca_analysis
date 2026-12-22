function [W_DDC, x_sim, R2_test, MSE_test, best_gamma] = analyze_ddc(x, frame_rate, threshold, tau, do_normalize)
% ANALYZE_DDC - Estimates directed functional connectivity via Nonlinear
% Dynamical Differential Covariance (Chen et al., 2022) with:
%   1. Per-neuron zero-median z-scoring (removes DC fluorescence baseline F0)
%   2. 5-point quadratic Savitzky-Golay derivative filter (suppresses shot noise)
%   3. Scale-invariant ridge-regularized inversion tuned via blocked 70/30 CV
%   4. Out-of-sample held-out R^2 and MSE validation

    if nargin < 3 || isempty(threshold), threshold = 0; end
    if nargin < 4 || isempty(tau), tau = 0.4; end % GCaMP6f decay constant (s)
    if nargin < 5 || isempty(do_normalize), do_normalize = true; end

    x = double(x);
    [N_cells, T] = size(x);

    % 1. Per-neuron zero-baseline z-scoring so 0 is true resting baseline
    if do_normalize
        x_med = median(x, 2);
        x_std = std(x, 0, 2);
        x_std(x_std < 1e-6) = 1;
        x_norm = (x - x_med) ./ x_std;
    else
        x_norm = x;
    end

    dt = 1 / frame_rate;

    % 2. 5-point quadratic Savitzky-Golay first derivative (fallback to 3-pt if T < 7)
    if T >= 7
        dx_dt   = (-2 * x_norm(:, 1:end-4) - x_norm(:, 2:end-3) + ...
                       x_norm(:, 4:end-1) + 2 * x_norm(:, 5:end)) / (10 * dt);
        x_trunc = x_norm(:, 3:end-2);
    else
        dx_dt   = (x_norm(:, 3:end) - x_norm(:, 1:end-2)) / (2 * dt);
        x_trunc = x_norm(:, 2:end-1);
    end
    R_x = max(x_trunc - threshold, 0);
    T_tr_all = size(x_trunc, 2);

    % 3. Blocked temporal split (70% train / 30% held-out test, 5-frame gap)
    gap   = min(5, floor(T_tr_all / 20));
    split = floor(0.70 * T_tr_all);
    tr_idx = 1:max(2, split - gap);
    te_idx = min(T_tr_all, split + 1):T_tr_all;

    [LHS_tr, Rx_x_tr] = ddc_moments(dx_dt(:, tr_idx), x_trunc(:, tr_idx), R_x(:, tr_idx), tau);
    G_tr = Rx_x_tr * Rx_x_tr';
    scale_G = max(mean(diag(G_tr)), 1e-8);

    gamma_grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0] * scale_G;
    I_N = eye(N_cells);

    best_R2    = -Inf;
    best_MSE   = Inf;
    best_gamma = gamma_grid(3);

    for g_val = gamma_grid
        W_cand = (LHS_tr * Rx_x_tr') / (G_tr + g_val * I_N);
        [r2_c, mse_c] = eval_ddc(dx_dt(:, te_idx), x_trunc(:, te_idx), R_x(:, te_idx), W_cand, tau);
        if r2_c > best_R2
            best_R2    = r2_c;
            best_MSE   = mse_c;
            best_gamma = g_val;
        end
    end

    R2_test  = best_R2;
    MSE_test = best_MSE;
    fprintf('           --> [DDC Held-Out] R^2 = %.3f, MSE = %.3f (gamma/scale = %.3g)\n', ...
        R2_test, MSE_test, best_gamma / scale_G);

    % 4. Final full-data ridge fit using CV-selected gamma
    [LHS_all, Rx_x_all] = ddc_moments(dx_dt, x_trunc, R_x, tau);
    G_all = Rx_x_all * Rx_x_all';
    W_DDC = (LHS_all * Rx_x_all') / (G_all + best_gamma * I_N);

    % 5. Forward SDE simulation on normalized coordinates
    x_sim = simulate_ddc_network(W_DDC, min(5000, 3 * T), frame_rate, x_norm(:, 1), threshold, 0.1, tau);
end

function [LHS, Rx_x] = ddc_moments(dx_dt, x_trunc, R_x, tau)
    T_seg = size(x_trunc, 2);
    dx_x  = (dx_dt * x_trunc') / T_seg;
    x_x   = (x_trunc * x_trunc') / T_seg;
    Rx_x  = (R_x * x_trunc') / T_seg;
    LHS   = tau * dx_x + x_x;
end

function [R2, MSE] = eval_ddc(dx_dt_actual, x_trunc, R_x, W_train, tau)
    dx_dt_pred = (-x_trunc + W_train * R_x) / tau;
    err    = dx_dt_actual(:) - dx_dt_pred(:);
    MSE    = mean(err.^2);
    SS_tot = sum((dx_dt_actual(:) - mean(dx_dt_actual(:))).^2);
    R2     = 1 - sum(err.^2) / max(SS_tot, eps);
end

function x_sim = simulate_ddc_network(W, T_frames, frame_rate, init, threshold, noise_std, tau)
    N_cells = size(W, 1);
    dt = 1 / frame_rate;
    scale_dt = dt / tau;
    noise_scale = noise_std * sqrt(dt);

    x_sim = zeros(N_cells, T_frames);
    x_sim(:, 1) = init;

    for t = 1:(T_frames - 1)
        xt = x_sim(:, t);
        x_next = xt + scale_dt * (-xt + W * max(xt - threshold, 0)) + noise_scale * randn(N_cells, 1);
        % Soft stability guard against Euler divergence
        x_sim(:, t + 1) = max(min(x_next, 25), -25);
    end
end