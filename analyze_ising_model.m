function [J_matrix, spatial_prior, best_params, h_vector, fc, S_sim, R_ee_ss, R_ee_mm, ee, ss, mm, metrics] = analyze_ising_model(events, stat, lambda_space, do_grid_search, num_samples)
% ANALYZE_ISING_MODEL - Estimates a sparse symmetric pairwise Ising model via
% Tree-Anchored Top-K Mutual-Information Pseudolikelihood Maximization (PLM).
%
% Anchors the L2 prior at the exact analytical Tree-Ising solution converted to
% {-1, +1} spin coordinates (J_anchor = 0.25*J_tree, h_anchor = 0.5*h_tree +
% 0.25*sum(J_tree,2)). Tree edges retain their exact minimax-entropy strength
% while extra Top-K loopy edges are smoothly shrunk unless data-supported.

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

    % 2. Identify active cells (>= 3 events) to prevent silent-cell noise
    event_counts = sum(events, 2);
    active_idx   = find(event_counts >= 3);
    N_act        = numel(active_idx);

    p_smooth = (event_counts + 0.5) / (T + 1);
    h_vector = atanh(2 * p_smooth - 1) / beta;
    J_matrix = zeros(N_cells, N_cells);

    best_K      = 0;
    best_l2     = 0.08;
    best_sp     = 0;
    nnz_edges   = 0;
    total_edges = max(1, N_act * (N_act - 1) / 2);

    if N_act >= 2
        ev_act  = double(events(active_idx, :) > 0);
        S_act   = 2 * ev_act - 1;
        W_act   = W(active_idx, active_idx);
        tri_act = triu(true(N_act), 1);

        T_tr = min(T - 1, max(10, floor(0.70 * T)));
        ev_tr = ev_act(:, 1:T_tr);
        S_tr  = S_act(:, 1:T_tr);
        S_te  = S_act(:, (T_tr + 1):end);

        % Training-only MI matrix & exact Tree-Ising anchor in {-1, +1} spin space
        I_tr = compute_mi_matrix(ev_tr);
        [tree_tr, h_anc_tr, J_anc_tr] = fit_tree_anchor_pm(ev_tr, I_tr);

        K_grid = [4, 8, 16];
        K_grid = K_grid(K_grid < N_act);
        if N_act <= 40 || isempty(K_grid)
            K_grid = unique([K_grid, N_act - 1]);
        end
        l2_grid = [0.01, 0.05, 0.20];
        if do_grid_search
            sp_grid = [0, 0.01, 0.05];
        else
            sp_grid = 0;
        end

        % Baseline: pure Tree-Ising anchor (K = 0, no extra loopy edges)
        best_val_nll = eval_plm_nll(S_te, h_anc_tr, J_anc_tr, beta);
        best_K  = 0;
        best_l2 = Inf;
        best_sp = 0;

        fprintf('    Tree-Anchored Top-K PLM CV (N_active=%d/%d, T=%d | Tree Val NLL=%.4f)...\n', ...
            N_act, N_cells, T, best_val_nll);

        for K = K_grid
            supp_tr = build_topk_support(I_tr, tree_tr, K, tri_act);
            for l2 = l2_grid
                for lsp = sp_grid
                    [h_tr, J_tr] = fit_plm_lbfgs_anchored(S_tr, W_act, h_anc_tr, J_anc_tr, ...
                                                          supp_tr, beta, l2, lsp, 60);
                    val_nll = eval_plm_nll(S_te, h_tr, J_tr, beta);
                    if val_nll < best_val_nll
                        best_val_nll = val_nll;
                        best_K  = K;
                        best_l2 = l2;
                        best_sp = lsp;
                    end
                end
            end
        end

        % Final full-data fit anchored to full-data exact Tree-Ising solution
        I_all = compute_mi_matrix(ev_act);
        [tree_all, h_anc_all, J_anc_all] = fit_tree_anchor_pm(ev_act, I_all);

        if best_K == 0
            h_act     = h_anc_all;
            J_act     = J_anc_all;
            nnz_edges = N_act - 1;
        else
            supp_all = build_topk_support(I_all, tree_all, best_K, tri_act);
            [h_act, J_act] = fit_plm_lbfgs_anchored(S_act, W_act, h_anc_all, J_anc_all, ...
                                                    supp_all, beta, best_l2, best_sp, 100);
            nnz_edges = numel(supp_all);
        end

        h_vector(active_idx)             = h_act;
        J_matrix(active_idx, active_idx) = J_act;

        fprintf('      -> Selected Top-K=%d, L2=%.4g, sp=%.3f | Edges=%d/%d (%.1f%%) | Val NLL=%.4f\n', ...
            best_K, best_l2, best_sp, nnz_edges, total_edges, 100 * nnz_edges / total_edges, best_val_nll);
    else
        fprintf('    [Ising] Fewer than 2 active cells (>=3 events); using independent model.\n');
    end

    % 3. Equilibrium Gibbs MCMC validation
    [S_sim, ss, fc, metrics] = simulate_ising_mcmc(J_matrix, h_vector, beta, events, num_samples);

    m  = mean(events, 2);
    ee = metrics.emp_prob;
    mm = m * m';

    R_ee_mm = metrics.fc_indep;
    R_ee_ss = metrics.fc;

    best_params = struct('lambda', best_sp, 'top_K', best_K, 'lambda_L2', best_l2, ...
                         'beta', beta, 'n_active', N_act, ...
                         'nnz_edges', nnz_edges, 'edge_density', nnz_edges / total_edges, ...
                         'fc_cov', metrics.fc_cov, 'js_pk', metrics.js_pk);
end

% -------------------------------------------------------------------------
% Exact Tree-Ising Anchor Converted Analytically from {0,1} to {-1,+1}
% -------------------------------------------------------------------------
function [tree_adj, h_pm, J_pm] = fit_tree_anchor_pm(ev, I_mat)
    [N, T] = size(ev);
    eps_v  = 1e-4;

    % Prim's MST
    in_tree = false(N, 1);
    in_tree(1) = true;
    max_w  = I_mat(:, 1); max_w(1) = -Inf;
    parent = ones(N, 1);
    edges  = zeros(N - 1, 2);
    tree_adj = false(N, N);

    for k = 1:(N - 1)
        vw = max_w; vw(in_tree) = -Inf;
        [~, v_new] = max(vw);
        u = parent(v_new);
        in_tree(v_new) = true;
        tree_adj(u, v_new) = true; tree_adj(v_new, u) = true;
        edges(k, :) = [u, v_new];

        col_w = I_mat(:, v_new);
        better = ~in_tree & (col_w > max_w);
        max_w(better) = col_w(better);
        parent(better) = v_new;
    end

    % Exact {0, 1} Lynn et al. (2025) parameters with mild smoothing for MCMC stability
    m = min(max((sum(ev, 2) + 0.5) / (T + 1), eps_v), 1 - eps_v);
    C = (ev * ev') / T;

    J_01 = zeros(N, N);
    for k = 1:size(edges, 1)
        i = edges(k, 1); j = edges(k, 2);
        c_ij = min(max(C(i, j), eps_v), min(m(i), m(j)) - eps_v);
        num  = max(c_ij * (1 - m(i) - m(j) + c_ij), eps_v);
        den  = max((m(i) - c_ij) * (m(j) - c_ij), eps_v);
        J_val = max(min(log(num / den), 6.0), -6.0);
        J_01(i, j) = J_val;
        J_01(j, i) = J_val;
    end

    h_01 = log(m ./ (1 - m));
    for i = 1:N
        nbrs = find(tree_adj(i, :));
        if ~isempty(nbrs)
            m_i  = m(i);
            m_j  = m(nbrs)';
            c_ij = min(max(C(i, nbrs), eps_v), min(m_i, m_j) - eps_v);
            num  = max((1 - m_i) * (m_i - c_ij), eps_v);
            den  = max(m_i * (1 - m_i - m_j + c_ij), eps_v);
            h_01(i) = h_01(i) + sum(log(num ./ den));
        end
    end

    % Exact algebraic map {0,1} -> {-1,+1} (preserves Boltzmann distribution identically)
    J_pm = 0.25 * J_01;
    h_pm = 0.5 * h_01 + 0.25 * sum(J_01, 2);
end

function I_mat = compute_mi_matrix(ev)
    [N, T] = size(ev);
    eps_v = 1e-6;
    m  = min(max(mean(ev, 2), eps_v), 1 - eps_v);
    C  = (ev * ev') / T;
    m0 = 1 - m;

    p11 = max(C, eps_v);
    p10 = max(m - C, eps_v);
    p01 = max(m' - C, eps_v);
    p00 = max(1 - m - m' + C, eps_v);

    I_mat = p11 .* log(p11 ./ (m * m'))  ...
          + p10 .* log(p10 ./ (m * m0')) ...
          + p01 .* log(p01 ./ (m0 * m')) ...
          + p00 .* log(p00 ./ (m0 * m0'));
    I_mat(1:N+1:end) = 0;
    I_mat = max((I_mat + I_mat') / 2, 0);
end

function supp_idx = build_topk_support(I_mat, tree_mask, K, tri_mask)
    N = size(I_mat, 1);
    if K >= N - 1
        supp_idx = find(tri_mask);
        return;
    end
    adj = tree_mask;
    [~, ord] = sort(I_mat, 1, 'descend');
    for i = 1:N
        nbrs = ord(1:min(K, N - 1), i);
        nbrs = nbrs(nbrs ~= i);
        adj(nbrs, i) = true;
        adj(i, nbrs) = true;
    end
    supp_idx = find(tri_mask & adj);
end

% -------------------------------------------------------------------------
% Support-Restricted Symmetric PLM Anchored at J_anchor via L-BFGS
% -------------------------------------------------------------------------
function [h, J] = fit_plm_lbfgs_anchored(S, W, h_anc, J_anc, supp_idx, beta, lam_l2, lam_sp, max_iter)
    N = size(S, 1);
    M_hist = 7;

    % Warm-start directly at exact Tree-Ising solution
    x = [h_anc(:); J_anc(supp_idx)];
    [f, g] = plm_obj_grad_anchored(x, S, W, J_anc, supp_idx, N, beta, lam_l2, lam_sp);

    S_hist = zeros(numel(x), M_hist);
    Y_hist = zeros(numel(x), M_hist);
    rho    = zeros(1, M_hist);
    hist_count = 0;

    for iter = 1:max_iter
        if norm(g, Inf) < 1e-4, break; end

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
            p = -g; gp = -(g' * g); hist_count = 0;
        end

        step = 1.0;
        accepted = false;
        for ls = 1:15
            x_new = x + step * p;
            [f_new, g_new] = plm_obj_grad_anchored(x_new, S, W, J_anc, supp_idx, N, beta, lam_l2, lam_sp);
            if f_new <= f + 1e-4 * step * gp
                accepted = true;
                break;
            end
            step = step * 0.5;
        end

        if ~accepted, break; end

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
        if norm(sk, Inf) < 1e-5, break; end
    end

    [h, J] = unpack_support(x, supp_idx, N);
end

function [f, g] = plm_obj_grad_anchored(x, S, W, J_anc, supp_idx, N, beta, lam_l2, lam_sp)
    T = size(S, 2);
    [h, J] = unpack_support(x, supp_idx, N);

    Z = -2 * beta * (S .* (h + J * S));
    dJ = J - J_anc;

    loss_data = sum(max(Z, 0) + log1p(exp(-abs(Z))), 'all') / T;
    loss_reg  = 0.5 * lam_l2 * sum(dJ.^2, 'all');
    if lam_sp > 0
        loss_reg = loss_reg + 0.5 * lam_sp * sum((J - W).^2, 'all');
    end
    f = loss_data + loss_reg;

    P = 1 ./ (1 + exp(-max(min(Z, 40), -40)));
    R = -(2 * beta / T) * (S .* P);

    grad_h = sum(R, 2);
    RS     = R * S';
    grad_J_full = (RS + RS') + 2 * lam_l2 * dJ;
    if lam_sp > 0
        grad_J_full = grad_J_full + 2 * lam_sp * (J - W);
    end
    g = [grad_h; grad_J_full(supp_idx)];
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