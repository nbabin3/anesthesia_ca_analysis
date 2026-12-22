function [W_DDC, x_sim, R2_test, MSE_test, best_params] = analyze_ddc(x, frame_rate, threshold, tau_default, do_normalize)
% ANALYZE_DDC - Directed functional connectivity via Nonlinear DDC (Chen et al., 2022):
%   tau * dx/dt = -x + W * R(x) + c
%
% Upgrades:
%   1. Per-neuron zero-median z-scoring so 0 is the true resting baseline
%   2. 5-point quadratic Savitzky-Golay derivative filter
%   3. Unpenalized per-neuron self-term + tonic intercept c_i, with symmetric
%      ridge-regularized cross-neuron regression W_cross = (Y_res*R')/(R*R' + gamma*I)
%   4. Blocked 70/30 temporal CV jointly selecting (tau, gamma) on held-out R^2

    if nargin < 3 || isempty(threshold), threshold = 0; end
    if nargin < 4 || isempty(tau_default), tau_default = 0.4; end
    if nargin < 5 || isempty(do_normalize), do_normalize = true; end

    x = double(x);
    [N_cells, T] = size(x);
    dt = 1 / frame_rate;

    % 1. Per-neuron zero-baseline z-scoring
    if do_normalize
        x_med = median(x, 2);
        x_std = std(x, 0, 2);
        x_std(x_std < 1e-6) = 1;
        x_norm = (x - x_med) ./ x_std;
    else
        x_norm = x;
    end

    % 2. Empirical autocorrelation decay constant tau_emp
    xc = x_norm - mean(x_norm, 2);
    num_r1 = sum(xc(:, 1:end-1) .* xc(:, 2:end), 2);
    den_r1 = sum(xc(:, 1:end-1).^2, 2);
    valid_r = den_r1 > 1e-8;
    if any(valid_r)
        r1_med = median(num_r1(valid_r) ./ den_r1(valid_r));
        r1_med = min(max(r1_med, 0.05), 0.99);
        tau_emp = -dt / log(r1_med);
    else
        tau_emp = 1.0;
    end

    % 3. 5-point quadratic Savitzky-Golay derivative (fallback to 3-pt if T < 7)
    if T >= 7
        dx_dt   = (-2 * x_norm(:, 1:end-4) - x_norm(:, 2:end-3) + ...
                       x_norm(:, 4:end-1) + 2 * x_norm(:, 5:end)) / (10 * dt);
        x_trunc = x_norm(:, 3:end-2);
    else
        dx_dt   = (x_norm(:, 3:end) - x_norm(:, 1:end-2)) / (2 * dt);
        x_trunc = x_norm(:, 2:end-1);
    end
    R_x = max(x_trunc - threshold, 0);
    T_all = size(x_trunc, 2);

    % 4. Blocked 70/30 temporal cross-validation over (tau, gamma)
    gap    = min(5, floor(T_all / 20));
    split  = floor(0.70 * T_all);
    tr_idx = 1:max(2, split - gap);
    te_idx = min(T_all, split + 1):T_all;

    R_tr = R_x(:, tr_idx);
    R_te = R_x(:, te_idx);
    mu_R_tr = mean(R_tr, 2);
    Rc_tr   = R_tr - mu_R_tr;
    T_tr    = numel(tr_idx);

    % Symmetric PSD Gram matrix G_R = Rc_tr * Rc_tr' / T_tr (computed ONCE)
    G_R     = (Rc_tr * Rc_tr') / T_tr;
    scale_G = max(mean(diag(G_R)), 1e-8);
    r_var   = sum(Rc_tr.^2, 2);
    I_N     = eye(N_cells);

    tau_grid   = unique([tau_default, round(tau_emp, 3), 0.8, 1.5, 3.0]);
    gamma_mult = [0.1, 1, 10, 100, 1000, 1e4];

    best_R2    = -Inf;
    best_MSE   = Inf;
    best_tau   = tau_emp;
    best_gamma = 100 * scale_G;
    best_R2_self = -Inf;

    for tau_c = tau_grid
        Y_tr    = tau_c * dx_dt(:, tr_idx) + x_trunc(:, tr_idx);
        mu_Y_tr = mean(Y_tr, 2);
        Yc_tr   = Y_tr - mu_Y_tr;

        % Unpenalized diagonal self-term w_self balances -x_i against R(x_i)
        w_self = sum(Yc_tr .* Rc_tr, 2) ./ (r_var + 1e-8);
        Y_res  = Yc_tr - w_self .* Rc_tr;
        C_YR   = (Y_res * Rc_tr') / T_tr;

        % Pure self-model baseline (gamma = Inf, W_cross = 0)
        W_self_only = diag(w_self);
        c_self_only = mu_Y_tr - W_self_only * mu_R_tr;
        [r2_s, mse_s] = eval_ddc(dx_dt(:, te_idx), x_trunc(:, te_idx), R_te, W_self_only, c_self_only, tau_c);
        if r2_s > best_R2
            best_R2 = r2_s; best_MSE = mse_s;
            best_tau = tau_c; best_gamma = Inf; best_R2_self = r2_s;
        end

        for gm = gamma_mult
            g_val   = gm * scale_G;
            W_cross = C_YR / (G_R + g_val * I_N);
            W_cross(1:N_cells+1:end) = 0; % Keep diagonal purely in w_self
            W_cand  = W_cross + W_self_only;
            c_cand  = mu_Y_tr - W_cand * mu_R_tr;

            [r2_c, mse_c] = eval_ddc(dx_dt(:, te_idx), x_trunc(:, te_idx), R_te, W_cand, c_cand, tau_c);
            if r2_c > best_R2
                best_R2 = r2_c; best_MSE = mse_c;
                best_tau = tau_c; best_gamma = g_val; best_R2_self = r2_s;
            end
        end
    end

    R2_test  = best_R2;
    MSE_test = best_MSE;
    R2_gain  = best_R2 - best_R2_self;

    fprintf('           --> [DDC Held-Out] R^2 = %.4f (cross-gain %+.4f), MSE = %.3f (tau=%.2fs, gamma/scale=%.3g)\n', ...
        R2_test, R2_gain, MSE_test, best_tau, best_gamma / scale_G);

    % 5. Final full-data fit with CV-selected (best_tau, best_gamma)
    Y_all    = best_tau * dx_dt + x_trunc;
    mu_Y_all = mean(Y_all, 2);
    mu_R_all = mean(R_x, 2);
    Yc_all   = Y_all - mu_Y_all;
    Rc_all   = R_x - mu_R_all;

    w_self_all = sum(Yc_all .* Rc_all, 2) ./ (sum(Rc_all.^2, 2) + 1e-8);
    if isfinite(best_gamma)
        Y_res_all = Yc_all - w_self_all .* Rc_all;
        G_all     = (Rc_all * Rc_all') / T_all;
        W_cross   = ((Y_res_all * Rc_all') / T_all) / (G_all + best_gamma * I_N);
        W_cross(1:N_cells+1:end) = 0;
        W_DDC = W_cross + diag(w_self_all);
    else
        W_DDC = diag(w_self_all);
    end
    c_DDC = mu_Y_all - W_DDC * mu_R_all;

    best_params = struct('tau', best_tau, 'tau_emp', tau_emp, ...
                         'gamma', best_gamma, 'R2_self', best_R2_self, 'R2_gain', R2_gain);

    % 6. Forward SDE simulation on normalized coordinates
    x_sim = simulate_ddc_network(W_DDC, c_DDC, min(3000, 2 * T), frame_rate, x_norm(:, 1), threshold, 0.1, best_tau);
end

function [R2, MSE] = eval_ddc(dx_dt_actual, x_trunc, R_x, W_train, c_train, tau)
    dx_dt_pred = (-x_trunc + W_train * R_x + c_train) / tau;
    err    = dx_dt_actual(:) - dx_dt_pred(:);
    MSE    = mean(err.^2);
    SS_tot = sum((dx_dt_actual(:) - mean(dx_dt_actual(:))).^2);
    R2     = 1 - sum(err.^2) / max(SS_tot, eps);
end

function x_sim = simulate_ddc_network(W, c_vec, T_frames, frame_rate, init, threshold, noise_std, tau)
    N_cells = size(W, 1);
    dt = 1 / frame_rate;
    scale_dt = dt / tau;
    noise_scale = noise_std * sqrt(dt);

    x_sim = zeros(N_cells, T_frames);
    x_sim(:, 1) = init;

    for t = 1:(T_frames - 1)
        xt = x_sim(:, t);
        x_next = xt + scale_dt * (-xt + W * max(xt - threshold, 0) + c_vec) + noise_scale * randn(N_cells, 1);
        x_sim(:, t + 1) = max(min(x_next, 25), -25);
    end
end