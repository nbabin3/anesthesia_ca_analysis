function [W_DDC, x_sim, R2, MSE] = analyze_ddc(x, frame_rate, threshold, tau)
% ANALYZE_DDC - Estimates directed functional connectivity via Nonlinear
% Dynamical Differential Covariance (Chen et al., 2022) with calcium decay tau.
% Includes local validation and Euler-Maruyama SDE simulation.

    if nargin < 3 || isempty(threshold), threshold = 0; end
    if nargin < 4 || isempty(tau), tau = 0.4; end % GCaMP6f decay constant (s)

    dt = 1 / frame_rate;

    % 1. Symmetric difference derivative and ReLU nonlinearity
    dx_dt   = (x(:, 3:end) - x(:, 1:end-2)) / (2 * dt);
    x_trunc = x(:, 2:end-1);
    T_trunc = size(x_trunc, 2);
    R_x     = max(x_trunc - threshold, 0);

    % 2. Empirical covariance matrices (Eq. 25, Chen et al. 2022)
    dx_x = (dx_dt * x_trunc') / T_trunc;
    x_x  = (x_trunc * x_trunc') / T_trunc;
    Rx_x = (R_x * x_trunc') / T_trunc;

    W_DDC = (tau * dx_x + x_x) * pinv(Rx_x);

    % 3. Validate derivative prediction and simulate forward dynamics
    [R2, MSE] = validate_ddc_prediction(dx_dt, x_trunc, R_x, W_DDC, tau);
    x_sim     = simulate_ddc_network(W_DDC, 10 * size(x, 2), frame_rate, x(:, 1), threshold, 0.1, tau);
end

function [R2, MSE] = validate_ddc_prediction(dx_dt_actual, x_trunc, R_x, W_train, tau)
    dx_dt_pred = (-x_trunc + W_train * R_x) / tau;
    err = dx_dt_actual(:) - dx_dt_pred(:);
    MSE = mean(err.^2);
    SS_tot = sum((dx_dt_actual(:) - mean(dx_dt_actual(:))).^2);
    R2 = 1 - sum(err.^2) / max(SS_tot, eps);
    fprintf('           --> [DDC Result] R^2 = %.3f, MSE = %.2f\n', R2, MSE);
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
        x_sim(:, t + 1) = xt + scale_dt * (-xt + W * max(xt - threshold, 0)) + noise_scale * randn(N_cells, 1);
    end
end