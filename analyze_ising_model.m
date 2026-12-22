function [J_matrix, spatial_prior, best_params, h_vector, fc, S_sim, R_ee_ss, R_ee_mm, ee, ss, mm, metrics] = analyze_ising_model(events, stat, lambda_space, do_grid_search, num_samples)
% ANALYZE_ISING_MODEL - Estimates a sparse symmetric pairwise Ising model via
% Two-Stage Elastic-Net + Debiased Pseudolikelihood Maximization (PLM):
%   Stage 1: Accelerated proximal gradient (FISTA) with L1 + L2 regularization
%            to identify true coupling support while zeroing noisy pairs.
%   Stage 2: L-BFGS refit restricted to the sparse support (light L2) to
%            remove L1 shrinkage bias on surviving couplings.
% Hyperparameters are selected via blocked 70/30 temporal cross-validation.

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

    % Jeffreys-smoothed analytical baseline biases (exact for silent cells & init)
    p_smooth = (event_counts + 0.5) / (T + 1);
    h_vector = atanh(2 * p_smooth - 1) / beta;
    J_matrix = zeros(N_cells, N_cells);

    best_l1      = 0;
    best_l2      = 0.01;
    best_sp      = 0;
    best_debias  = false;
    nnz_edges    = 0;
    total_edges  = max(1, N_act * (N_act - 1) / 2);

    if N_act >= 2
        S_act  = 2 * double(events(active_idx, :) > 0) - 1;
        W_act  = W(active_idx, active_idx);
        h_init = h_vector(active_idx);
        tri_act = triu(true(N_act), 1);

        T_tr = min(T - 1, max(10, floor(0.70 * T)));
        S_tr = S_act(:, 1:T_tr);
        S_te = S_act(:, (T_tr + 1):end);

        % Candidate L1 sparsity grid + dense L2 baseline (for small N_act like MMF anesth)
        lambdas_L1 = [0.002, 0.006, 0.015, 0.04];
        if do_grid_search
            lambdas_sp = [0, 0.01, 0.05];
        else
            lambdas_sp = 0;
        end
        base_l2  = 0.01;
        refit_l2 = 0.005;

        best_val_nll = Inf;
        fprintf('    Sparse PLM Cross-Validation (N_active=%d/%d, T=%d)...\n', N_act, N_cells, T);

        % Dense L2 baseline candidate (especially effective when N_act << T)
        dense_l2_grid = [0.005, 0.05, 0.5];
        if N_act > 100
            dense_l2_grid = [0.1, 0.5, 2.0];
        end
        for l2_d = dense_l2_grid
            [h_tr, J_tr] = fit_plm_lbfgs_support(S_tr, W_act, h_init, find(tri_act), beta, l2_d, 0, 50);
            val_nll = eval_plm_nll(S_te, h_tr, J_tr, beta);
            if val_nll < best_val_nll
                best_val_nll = val_nll;
                best_l1 = 0; best_l2 = l2_d; best_sp = 0; best_debias = false;
            end
        end

        % Sparse Elastic-Net (L1 + L2) + optional Stage-2 Debiased Refit
        for l1 = lambdas_L1
            for lsp = lambdas_sp
                [h_tr, J_tr] = fit_plm_fista(S_tr, W_act, h_init, beta, l1, base_l2, lsp, 60);
                val_nll = eval_plm_nll(S_te, h_tr, J_tr, beta);
                if val_nll < best_val_nll
                    best_val_nll = val_nll;
                    best_l1 = l1; best_l2 = base_l2; best_sp = lsp; best_debias = false;
                end

                % Stage-2 Debiased refit on nonzero support (if non-empty and reasonably sparse)
                supp = find(tri_act & (abs(J_tr) > 1e-5));
                if ~isempty(supp) && numel(supp) < 0.4 * total_edges
                    [h_db, J_db] = fit_plm_lbfgs_support(S_tr, W_act, h_tr, supp, beta, refit_l2, lsp, 40);
                    val_db = eval_plm_nll(S_te, h_db, J_db, beta);
                    if val_db < best_val_nll
                        best_val_nll = val_db;
                        best_l1 = l1; best_l2 = refit_l2; best_sp = lsp; best_debias = true;
                    end
                end
            end
        end

        % Final full-data fit using winning sparse/debiased configuration
        if best_l1 > 0
            [h_act, J_act] = fit_plm_fista(S_act, W_act, h_init, beta, best_l1, base_l2, best_sp, 100);
            if best_debias
                supp = find(tri_act & (abs(J_act) > 1e-5));
                if ~isempty(supp)
                    [h_act, J_act] = fit_plm_lbfgs_support(S_act, W_act, h_act, supp, beta, best_l2, best_sp, 60);
                end
            end
        else
            [h_act, J_act] = fit_plm_lbfgs_support(S_act, W_act, h_init, find(tri_act), beta, best_l2, best_sp, 80);
        end

        nnz_edges = sum(abs(J_act(tri_act)) > 1e-5);
        h_vector(active_idx)             = h_act;
        J_matrix(active_idx, active_idx) = J_act;

        fprintf('      -> Selected L1=%.4f, L2=%.4f (Debiased=%d) | Active Edges=%d/%d (%.1f%%) | Val NLL=%.4f\n', ...
            best_l1, best_l2, best_debias, nnz_edges, total_edges, 100 * nnz_edges / total_edges, best_val_nll);
    else
        fprintf('    [Ising] Fewer than 2 active cells (>=3 events); using independent model.\n');
    end

    % 3. Single equilibrium Gibbs MCMC validation
    [S_sim, ss, fc, metrics] = simulate_ising_mcmc(J_matrix, h_vector, beta, events, num_samples);

    m  = mean(events, 2);
    ee = metrics.emp_prob;
    mm = m * m';

    R_ee_mm = metrics.fc_indep;
    R_ee_ss = metrics.fc;

    best_params = struct('lambda', best_sp, 'lambda_L1', best_l1, 'lambda_L2', best_l2, ...
                         'debiased', best_debias, 'beta', beta, 'n_active', N_act, ...
                         'nnz_edges', nnz_edges, 'edge_density', nnz_edges / total_edges, ...
                         'fc_cov', metrics.fc_cov, 'js_pk', metrics.js_pk);
end

% -------------------------------------------------------------------------
% Stage 1: Elastic-Net Symmetric PLM via FISTA with Adaptive Restart
% -------------------------------------------------------------------------
function [h, J] = fit_plm_fista(S, W, h_init, beta, lam_l1, lam_l2, lam_sp, max_iter)
    N = size(S, 1);
    supp_idx = find(triu(true(N), 1));
    n_pairs  = numel(supp_idx);

    x = [h_init(:); zeros(n_pairs, 1)];
    y = x;
    t_fista = 1.0;
    step    = 0.5;

    for iter = 1:max_iter
        [fy, gy] = plm_obj_grad_support(y, S, W, supp_idx, N, beta, lam_l2, lam_sp);

        % Backtracking majorization check on smooth part f(y)
        accepted = false;
        for ls = 1:15
            x_new = y - step * gy;
            % Soft-thresholding proximal operator on J entries only (2*lam_l1 for symmetric pairs)
            thr = step * (2 * lam_l1);
            j_part = x_new((N + 1):end);
            x_new((N + 1):end) = sign(j_part) .* max(abs(j_part) - thr, 0);

            dx = x_new - y;
            f_new = plm_obj_only_support(x_new, S, W, supp_idx, N, beta, lam_l2, lam_sp);
            if f_new <= fy + gy' * dx + (0.5 / step) * (dx' * dx) + 1e-10
                accepted = true;
                break;
            end
            step = step * 0.5;
        end

        if ~accepted
            break;
        end

        % O'Donoghue-Candes adaptive restart when momentum opposes descent
        if (y - x_new)' * (x_new - x) > 0
            t_fista = 1.0;
            y = x_new;
        else
            t_next = 0.5 * (1 + sqrt(1 + 4 * t_fista^2));
            y = x_new + ((t_fista - 1) / t_next) * (x_new - x);
            t_fista = t_next;
        end

        diff_inf = max(abs(x_new - x));
        x = x_new;
        if ls == 1
            step = min(step * 1.25, 4.0);
        end
        if diff_inf < 1e-4
            break;
        end
    end

    [h, J] = unpack_support(x, supp_idx, N);
end

% -------------------------------------------------------------------------
% Stage 2: Smooth Support-Restricted Symmetric PLM via L-BFGS
% -------------------------------------------------------------------------
function [h, J] = fit_plm_lbfgs_support(S, W, h_init, supp_idx, beta, lam_l2, lam_sp, max_iter)
    N = size(S, 1);
    n_edges = numel(supp_idx);
    M_hist  = 7;

    x = [h_init(:); zeros(n_edges, 1)];
    [f, g] = plm_obj_grad_support(x, S, W, supp_idx, N, beta, lam_l2, lam_sp);

    S_hist = zeros(numel(x), M_hist);
    Y_hist = zeros(numel(x), M_hist);
    rho    = zeros(1, M_hist);
    hist_count = 0;

    for iter = 1:max_iter
        if norm(g, Inf) < 1e-4
            break;
        end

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

        gp = g' * p;
        if gp >= 0
            p = -g;
            gp = -(g' * g);
            hist_count = 0;
        end

        step = 1.0;
        accepted = false;
        for ls = 1:15
            x_new = x + step * p;
            [f_new, g_new] = plm_obj_grad_support(x_new, S, W, supp_idx, N, beta, lam_l2, lam_sp);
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

    [h, J] = unpack_support(x, supp_idx, N);
end

function [f, g] = plm_obj_grad_support(x, S, W, supp_idx, N, beta, lam_l2, lam_sp)
    T = size(S, 2);
    [h, J] = unpack_support(x, supp_idx, N);

    H = h + J * S;
    Z = -2 * beta * (S .* H);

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
    grad_J_full = (RS + RS') + 2 * lam_l2 * J;
    if lam_sp > 0
        grad_J_full = grad_J_full + 2 * lam_sp * (J - W);
    end

    g = [grad_h; grad_J_full(supp_idx)];
end

function f = plm_obj_only_support(x, S, W, supp_idx, N, beta, lam_l2, lam_sp)
    T = size(S, 2);
    [h, J] = unpack_support(x, supp_idx, N);
    Z = -2 * beta * (S .* (h + J * S));
    f = sum(max(Z, 0) + log1p(exp(-abs(Z))), 'all') / T + 0.5 * lam_l2 * sum(J.^2, 'all');
    if lam_sp > 0
        f = f + 0.5 * lam_sp * sum((J - W).^2, 'all');
    end
end

function nll = eval_plm_nll(S, h, J, beta)
    T = size(S, 2);
    Z = -2 * beta * (S .* (h + J * S));
    nll = sum(max(Z, 0) + log1p(exp(-abs(Z))), 'all') / (size(S, 1) * T);
end

function [h, J] = unpack_support(x, supp_idx, N)
    h = x(1:N);
    J = zeros(N, N);
    if ~isempty(supp_idx)
        J(supp_idx) = x((N + 1):end);
        J = J + J';
    end
end