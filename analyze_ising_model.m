function [J_matrix, spatial_prior, best_params, h_vector, fc, S_sim, R_ee_ss, R_ee_mm, ee, ss, mm, metrics] = analyze_ising_model(events, stat, lambda_space, do_grid_search, num_samples)
% ANALYZE_ISING_MODEL - Estimates a symmetric pairwise Ising model via
% L2-regularized Pseudolikelihood Maximization (PLM) solved with pure-MATLAB
% L-BFGS and blocked temporal cross-validation for lambda_L2.
%
% Freezes ultra-sparse cells (<3 events) to J=0 with Jeffreys-smoothed bias h
% to prevent coupling blow-up in sparse anesthesia states.

    if nargin < 3 || isempty(lambda_space), lambda_space = 100; end
    if nargin < 4 || isempty(do_grid_search), do_grid_search = false; end
    if nargin < 5 || isempty(num_samples), num_samples = 10000; end

    [N_cells, T] = size(events);
    beta = 1.0;

    % 1. Micro-scale spatial structural prior W(i,j) = exp(-d_ij / lambda_space)
    coords = cell2mat(arrayfun(@(s) double(s.med(:)'), stat(:), 'UniformOutput', false));
    W = exp(-squareform(pdist(coords)) / lambda_space);
    W(1:N_cells+1:end) = 0;
    spatial_prior = W;

    % 2. Identify active cells (>= 3 events) to prevent silent-cell noise/divergence
    event_counts = sum(events, 2);
    active_idx   = find(event_counts >= 3);
    N_act        = numel(active_idx);

    % Analytical Jeffreys-smoothed baseline biases for all cells (used for silent cells & init)
    p_smooth = (event_counts + 0.5) / (T + 1);
    h_vector = atanh(2 * p_smooth - 1) / beta;
    J_matrix = zeros(N_cells, N_cells);

    % 3. Blocked Temporal Cross-Validation (70% train / 30% test) for L2 (+ optional spatial) penalty
    lambdas_L2 = [0.005, 0.02, 0.08, 0.30];
    if do_grid_search
        lambdas_sp = [0, 0.01, 0.05];
    else
        lambdas_sp = 0;
    end

    best_l2 = lambdas_L2(2);
    best_sp = 0;

    if N_act >= 2
        S_act = 2 * double(events(active_idx, :) > 0) - 1;
        W_act = W(active_idx, active_idx);
        h_init = h_vector(active_idx);

        T_tr = max(10, floor(0.70 * T));
        S_tr = S_act(:, 1:T_tr);
        S_te = S_act(:, (T_tr + 1):end);

        best_val_nll = Inf;
        fprintf('    PLM Cross-Validation (N_active=%d/%d, T=%d)...\n', N_act, N_cells, T);

        for l2 = lambdas_L2
            for lsp = lambdas_sp
                [h_tr, J_tr] = fit_symmetric_plm_lbfgs(S_tr, W_act, h_init, beta, l2, lsp, 60);
                val_nll = eval_plm_nll(S_te, h_tr, J_tr, beta);
                if val_nll < best_val_nll
                    best_val_nll = val_nll;
                    best_l2 = l2;
                    best_sp = lsp;
                end
            end
        end

        fprintf('      -> Selected lambda_L2 = %.4f, lambda_sp = %.4f (Held-out NLL = %.4f)\n', ...
            best_l2, best_sp, best_val_nll);

        % 4. Final full-data PLM fit using selected regularization
        [h_act, J_act] = fit_symmetric_plm_lbfgs(S_act, W_act, h_init, beta, best_l2, best_sp, 100);
        h_vector(active_idx)             = h_act;
        J_matrix(active_idx, active_idx) = J_act;
    else
        fprintf('    [Ising] Fewer than 2 active cells (>=3 events); using independent model.\n');
    end

    % 5. Single equilibrium Gibbs MCMC validation
    [S_sim, ss, fc, metrics] = simulate_ising_mcmc(J_matrix, h_vector, beta, events, num_samples);

    m  = mean(events, 2);
    ee = metrics.emp_prob;
    mm = m * m';

    R_ee_mm = metrics.fc_indep;
    R_ee_ss = metrics.fc;

    best_params = struct('lambda', best_sp, 'lambda_L2', best_l2, 'beta', beta, ...
                         'n_active', N_act, 'fc_cov', metrics.fc_cov, 'js_pk', metrics.js_pk);
end

% -------------------------------------------------------------------------
% Symmetric L2/Spatial-Regularized Pseudolikelihood Maximization via L-BFGS
% -------------------------------------------------------------------------
function [h, J] = fit_symmetric_plm_lbfgs(S, W, h_init, beta, lam_l2, lam_sp, max_iter)
    N = size(S, 1);
    tri_idx = triu(true(N), 1);
    n_pairs = sum(tri_idx(:));
    M_hist  = 7;

    % Pack free variables x = [h; J_upper_triangle]
    x = [h_init(:); zeros(n_pairs, 1)];
    [f, g] = plm_obj_grad(x, S, W, tri_idx, N, beta, lam_l2, lam_sp);

    S_hist = zeros(numel(x), M_hist);
    Y_hist = zeros(numel(x), M_hist);
    rho    = zeros(1, M_hist);
    hist_count = 0;

    for iter = 1:max_iter
        g_norm = norm(g, Inf);
        if g_norm < 1e-4
            break;
        end

        % Two-loop L-BFGS search direction p = -H_k * g
        q = g;
        k_use = min(hist_count, M_hist);
        alpha_l = zeros(1, k_use);

        for m = k_use:-1:1
            idx_m = mod(hist_count - (k_use - m) - 1, M_hist) + 1;
            alpha_l(m) = rho(idx_m) * (S_hist(:, idx_m)' * q);
            q = q - alpha_l(m) * Y_hist(:, idx_m);
        end

        if k_use > 0
            last_idx = mod(hist_count - 1, M_hist) + 1;
            yy = Y_hist(:, last_idx)' * Y_hist(:, last_idx);
            gamma_h = (S_hist(:, last_idx)' * Y_hist(:, last_idx)) / max(yy, 1e-12);
        else
            gamma_h = 1.0 / max(norm(g), 1.0);
        end
        r = gamma_h * q;

        for m = 1:k_use
            idx_m = mod(hist_count - (k_use - m) - 1, M_hist) + 1;
            beta_l = rho(idx_m) * (Y_hist(:, idx_m)' * r);
            r = r + S_hist(:, idx_m) * (alpha_l(m) - beta_l);
        end
        p = -r;

        % Safeguard descent direction
        gp = g' * p;
        if gp >= 0
            p = -g;
            gp = -(g' * g);
            hist_count = 0;
        end

        % Armijo backtracking line search
        step = 1.0;
        accepted = false;
        for ls = 1:15
            x_new = x + step * p;
            [f_new, g_new] = plm_obj_grad(x_new, S, W, tri_idx, N, beta, lam_l2, lam_sp);
            if f_new <= f + 1e-4 * step * gp
                accepted = true;
                break;
            end
            step = step * 0.5;
        end

        if ~accepted
            break;
        end

        sk = x_new - x;
        yk = g_new - g;
        sy = sk' * yk;

        x = x_new; f = f_new; g = g_new;

        if sy > 1e-12
            hist_count = hist_count + 1;
            slot = mod(hist_count - 1, M_hist) + 1;
            S_hist(:, slot) = sk;
            Y_hist(:, slot) = yk;
            rho(slot)       = 1.0 / sy;
        end

        if norm(sk, Inf) < 1e-5
            break;
        end
    end

    [h, J] = unpack_params(x, tri_idx, N);
end

function [f, g] = plm_obj_grad(x, S, W, tri_idx, N, beta, lam_l2, lam_sp)
    T = size(S, 2);
    [h, J] = unpack_params(x, tri_idx, N);

    H = h + J * S;
    Z = -2 * beta * (S .* H);

    % Numerically stable sum(log(1 + exp(Z))) / T
    loss_data = sum(max(Z, 0) + log1p(exp(-abs(Z))), 'all') / T;
    loss_reg  = 0.5 * lam_l2 * sum(J.^2, 'all');
    if lam_sp > 0
        loss_reg = loss_reg + 0.5 * lam_sp * sum((J - W).^2, 'all');
    end
    f = loss_data + loss_reg;

    P = 1 ./ (1 + exp(-max(min(Z, 40), -40)));
    R = -(2 * beta / T) * (S .* P);

    grad_h = sum(R, 2);
    RS     = R * S';
    % Derivative wrt each independent upper-triangle entry J_ij (i < j) includes both (i,j) and (j,i)
    grad_J_full = (RS + RS') + 2 * lam_l2 * J;
    if lam_sp > 0
        grad_J_full = grad_J_full + 2 * lam_sp * (J - W);
    end

    g = [grad_h; grad_J_full(tri_idx)];
end

function nll = eval_plm_nll(S, h, J, beta)
    T = size(S, 2);
    H = h + J * S;
    Z = -2 * beta * (S .* H);
    nll = sum(max(Z, 0) + log1p(exp(-abs(Z))), 'all') / (size(S, 1) * T);
end

function [h, J] = unpack_params(x, tri_idx, N)
    h = x(1:N);
    J = zeros(N, N);
    J(tri_idx) = x((N + 1):end);
    J = J + J';
end