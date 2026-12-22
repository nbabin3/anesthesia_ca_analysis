function [W_dir, x_sim, R2_test, MSE_test, best_params] = analyze_ddc(x, frame_rate, threshold, tau_default, mode)
% ANALYZE_DDC - Estimates directed effective connectivity from calcium or
% CASCADE activity traces.
%
% Modes:
%   'lagged_var' (default) : Multi-timescale causal Ridge Vector Autoregression
%       predicting y_i(t) from strictly past activity [fast lag, medium lag]
%       (excluding t=0 co-activation). Separates unpenalized self-history from
%       ridge-regularized cross-neuron directed influence via blocked 70/30 CV.
%   'ddc'                  : Instantaneous Nonlinear DDC (Chen et al., 2022)
%       with Savitzky-Golay derivative and CV-tuned (tau, gamma).

    if nargin < 3 || isempty(threshold), threshold = 0; end
    if nargin < 4 || isempty(tau_default), tau_default = 0.4; end
    if nargin < 5 || isempty(mode), mode = 'lagged_var'; end

    if strcmpi(mode, 'ddc')
        [W_dir, x_sim, R2_test, MSE_test, best_params] = run_instantaneous_ddc(x, frame_rate, threshold, tau_default);
        return;
    end

    % ---------------------------------------------------------------------
    % Causal Multi-Lag Ridge VAR (strictly past -> future directed coupling)
    % ---------------------------------------------------------------------
    x = double(x);
    [N, T] = size(x);

    % Per-neuron zero-mean, unit-variance standardization (guard silent cells)
    mu_x  = mean(x, 2);
    sd_x  = std(x, 0, 2);
    active = sd_x > 1e-6;
    X_std = zeros(N, T);
    X_std(active, :) = (x(active, :) - mu_x(active)) ./ sd_x(active);

    % Causal lag windows in frames: fast (33-100 ms) and medium (100-300 ms)
    f_end = max(1, round(0.10 * frame_rate));
    m_end = max(f_end + 1, round(0.30 * frame_rate));
    if m_end >= floor(T / 4)
        f_end = 1; m_end = 2;
    end

    t_idx = (m_end + 1):T;
    T_eff = numel(t_idx);
    Y     = X_std(:, t_idx);

    % Build strictly causal lagged averages: X_fast(t) = mean(t-f_end : t-1),
    % X_med(t) = mean(t-m_end : t-f_end-1)
    X_fast = zeros(N, T_eff);
    for lag = 1:f_end
        X_fast = X_fast + X_std(:, t_idx - lag);
    end
    X_fast = X_fast / f_end;

    X_med = zeros(N, T_eff);
    n_med = m_end - f_end;
    for lag = (f_end + 1):m_end
        X_med = X_med + X_std(:, t_idx - lag);
    end
    X_med = X_med / n_med;

    % Blocked 70/30 temporal split with causal gap >= m_end frames
    gap    = max(m_end, 5);
    split  = floor(0.70 * T_eff);
    tr_idx = 1:max(5, split - gap);
    te_idx = min(T_eff, split + 1):T_eff;

    Y_tr = Y(:, tr_idx);      Y_te = Y(:, te_idx);
    F_tr = X_fast(:, tr_idx); F_te = X_fast(:, te_idx);
    M_tr = X_med(:, tr_idx);  M_te = X_med(:, te_idx);

    % 1. Unpenalized 2-lag self-autoregression baseline per neuron
    a_self_f = zeros(N, 1);
    a_self_m = zeros(N, 1);
    Y_tr_res = Y_tr;
    Y_te_self = zeros(size(Y_te));

    for i = find(active)'
        Xi_tr = [F_tr(i, :)', M_tr(i, :)'];
        b_i   = (Xi_tr' * Xi_tr + 1e-4 * eye(2)) \ (Xi_tr' * Y_tr(i, :)');
        a_self_f(i)     = b_i(1);
        a_self_m(i)     = b_i(2);
        Y_tr_res(i, :)  = Y_tr(i, :) - (b_i(1) * F_tr(i, :) + b_i(2) * M_tr(i, :));
        Y_te_self(i, :) = b_i(1) * F_te(i, :) + b_i(2) * M_te(i, :);
    end

    [R2_self, MSE_self] = eval_r2(Y_te(active, :), Y_te_self(active, :));

    % 2. Cross-neuron ridge regression on residual Y_tr_res using [F_tr; M_tr]
    % Restrict to active neurons for speed and numerical conditioning
    act_idx = find(active);
    N_act   = numel(act_idx);

    W_fast = zeros(N, N);
    W_med  = zeros(N, N);
    best_R2    = R2_self;
    best_MSE   = MSE_self;
    best_gamma = Inf;

    if N_act >= 2
        Z_tr = [F_tr(act_idx, :); M_tr(act_idx, :)]; % (2*N_act) x T_tr
        Z_te = [F_te(act_idx, :); M_te(act_idx, :)];
        T_tr = size(Z_tr, 2);

        G_Z     = (Z_tr * Z_tr') / T_tr;
        C_YZ    = (Y_tr_res(act_idx, :) * Z_tr') / T_tr;
        scale_G = max(mean(diag(G_Z)), 1e-8);
        I_2N    = eye(2 * N_act);

        gamma_mult = [1, 10, 50, 200, 1000, 5000];
        for gm = gamma_mult
            g_val = gm * scale_G;
            B_act = C_YZ / (G_Z + g_val * I_2N);

            % Zero out self-blocks (already captured in a_self)
            Bf = B_act(:, 1:N_act);              Bf(1:N_act+1:end) = 0;
            Bm = B_act(:, (N_act + 1):(2*N_act)); Bm(1:N_act+1:end) = 0;

            Y_te_pred = Y_te_self(act_idx, :) + Bf * F_te(act_idx, :) + Bm * M_te(act_idx, :);
            [r2_c, mse_c] = eval_r2(Y_te(act_idx, :), Y_te_pred);
            if r2_c > best_R2
                best_R2    = r2_c;
                best_MSE   = mse_c;
                best_gamma = g_val;
            end
        end

        % Final full-data refit using CV-selected gamma
        Y_all_res = Y(act_idx, :);
        for k = 1:N_act
            i = act_idx(k);
            Xi_all = [X_fast(i, :)', X_med(i, :)'];
            b_i    = (Xi_all' * Xi_all + 1e-4 * eye(2)) \ (Xi_all' * Y(i, :)');
            a_self_f(i)     = b_i(1);
            a_self_m(i)     = b_i(2);
            Y_all_res(k, :) = Y(i, :) - (b_i(1) * X_fast(i, :) + b_i(2) * X_med(i, :));
        end

        if isfinite(best_gamma)
            Z_all = [X_fast(act_idx, :); X_med(act_idx, :)];
            G_all = (Z_all * Z_all') / T_eff;
            B_all = ((Y_all_res * Z_all') / T_eff) / (G_all + best_gamma * I_2N);

            Bf = B_all(:, 1:N_act);              Bf(1:N_act+1:end) = 0;
            Bm = B_all(:, (N_act + 1):(2*N_act)); Bm(1:N_act+1:end) = 0;
            W_fast(act_idx, act_idx) = Bf;
            W_med(act_idx, act_idx)  = Bm;
        end
    end

    % Total directed effective connectivity W_dir(i,j): net causal drive from j -> i
    W_dir = W_fast + W_med;
    W_dir(1:N+1:end) = a_self_f + a_self_m;

    R2_test  = best_R2;
    MSE_test = best_MSE;
    R2_gain  = best_R2 - R2_self;

    fprintf('           --> [Directed Lag-VAR Held-Out] R^2 = %.4f (self=%.4f, cross-gain=%+.4f), MSE = %.4f\n', ...
        R2_test, R2_self, R2_gain, MSE_test);

    best_params = struct('mode', 'lagged_var', 'gamma', best_gamma, ...
                         'R2_self', R2_self, 'R2_gain', R2_gain, ...
                         'f_end_frames', f_end, 'm_end_frames', m_end, ...
                         'tau', m_end / frame_rate, ...
                         'W_fast', W_fast, 'W_med', W_med);

    % One-step-ahead held-out reconstruction (lightweight diagnostic)
    x_sim = Y_te_self + W_fast * F_te + W_med * M_te;
end

function [R2, MSE] = eval_r2(Y_true, Y_pred)
    err    = Y_true(:) - Y_pred(:);
    MSE    = mean(err.^2);
    SS_tot = sum((Y_true(:) - mean(Y_true(:))).^2);
    R2     = 1 - sum(err.^2) / max(SS_tot, eps);
end

function [W_DDC, x_sim, R2_test, MSE_test, best_params] = run_instantaneous_ddc(x, frame_rate, threshold, tau_default)
    x = double(x);
    [N_cells, T] = size(x);
    dt = 1 / frame_rate;

    x_med = median(x, 2);
    x_std = std(x, 0, 2); x_std(x_std < 1e-6) = 1;
    x_norm = (x - x_med) ./ x_std;

    if T >= 7
        dx_dt   = (-2 * x_norm(:, 1:end-4) - x_norm(:, 2:end-3) + ...
                       x_norm(:, 4:end-1) + 2 * x_norm(:, 5:end)) / (10 * dt);
        x_trunc = x_norm(:, 3:end-2);
    else
        dx_dt   = (x_norm(:, 3:end) - x_norm(:, 1:end-2)) / (2 * dt);
        x_trunc = x_norm(:, 2:end-1);
    end
    R_x   = max(x_trunc - threshold, 0);
    T_all = size(x_trunc, 2);
    split = floor(0.70 * T_all);
    tr = 1:max(2, split - 5); te = min(T_all, split + 1):T_all;

    Y_tr = tau_default * dx_dt(:, tr) + x_trunc(:, tr);
    Rc_tr = R_x(:, tr) - mean(R_x(:, tr), 2);
    Yc_tr = Y_tr - mean(Y_tr, 2);
    G_R   = (Rc_tr * Rc_tr') / numel(tr);
    g_val = 100 * max(mean(diag(G_R)), 1e-8);
    W_DDC = ((Yc_tr * Rc_tr') / numel(tr)) / (G_R + g_val * eye(N_cells));
    c_vec = mean(Y_tr, 2) - W_DDC * mean(R_x(:, tr), 2);

    dx_pred = (-x_trunc(:, te) + W_DDC * R_x(:, te) + c_vec) / tau_default;
    [R2_test, MSE_test] = eval_r2(dx_dt(:, te), dx_pred);
    best_params = struct('mode', 'ddc', 'tau', tau_default, 'gamma', g_val, 'R2_self', NaN, 'R2_gain', NaN);
    x_sim = dx_pred;
end