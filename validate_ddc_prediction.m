% validate_ddc_prediction.m
function [R2, MSE] = validate_ddc_prediction(x_test, W_train, frame_rate, threshold, tau)
    % Evaluates how well a trained DDC matrix predicts unseen dynamics
    
    if nargin < 4 || isempty(threshold), threshold = 0; end
    if nargin < 5 || isempty(tau), tau = 0.4; end
    
    dt = 1 / frame_rate;
    
    dx_dt_actual = (x_test(:, 3:end) - x_test(:, 1:end-2)) / (2 * dt);
    
    x_trunc = x_test(:, 2:end-1);
    R_x = max(x_trunc - threshold, 0);  
    
    % Eq. 24 from Chen et al. 2022 (Solved for dx/dt)
    dx_dt_pred = (-x_trunc + W_train * R_x) / tau;
    
    MSE = mean((dx_dt_actual(:) - dx_dt_pred(:)).^2);
    
    SS_res = sum((dx_dt_actual(:) - dx_dt_pred(:)).^2);
    SS_tot = sum((dx_dt_actual(:) - mean(dx_dt_actual(:))).^2);
    R2 = 1 - (SS_res / SS_tot);

    fprintf('           --> [Result] Model R^2 = %.3f,      MSE = %.2f ...\n', R2, MSE);
end