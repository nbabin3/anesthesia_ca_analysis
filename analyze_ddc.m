% analyze_ddc.m
function [W_DDC, x_sim, R2, MSE] = analyze_ddc(x, frame_rate, threshold, tau)
    % Estimates directed functional connectivity using Nonlinear DDC
    % Incorporates explicit decay constant (tau) for calcium networks (Chen et al. 2022)

    if nargin < 3 || isempty(threshold), threshold = 0; end
    if nargin < 4 || isempty(tau), tau = 0.4; end % GCaMP6f decay constant (seconds)
    
    dt = 1 / frame_rate;

    % 1. Compute the derivative using a symmetric difference quotient
    dx_dt = (x(:, 3:end) - x(:, 1:end-2)) / (2 * dt);

    % Truncate the original traces to perfectly match the timeframes of dx_dt
    x_trunc = x(:, 2:end-1);
    T_trunc = size(x_trunc, 2);

    % 2. Apply Nonlinear Response Function R(x) (ReLU)
    R_x = max(x_trunc - threshold, 0);

    % 3. Calculate outer products averaged across time
    dx_x = (dx_dt * x_trunc') / T_trunc;  % Differential covariance
    x_x  = (x_trunc * x_trunc') / T_trunc; % Standard covariance
    Rx_x = (R_x * x_trunc') / T_trunc;     % Nonlinear covariance

    % 4. Compute the final connectivity matrix W
    % Eq. 25 from Chen et al. 2022 (Modified for spiking/calcium networks)
    W_DDC = (tau * dx_x + x_x) * pinv(Rx_x); 

    % 5. Validate and Simulate
    [R2, MSE] = validate_ddc_prediction(x, W_DDC, frame_rate, threshold, tau);

    sim_init = x(:, 1);
    x_sim = simulate_ddc_network(W_DDC, 10*size(x, 2), frame_rate, sim_init, threshold, 0.1, tau);
end