function [J_matrix, h_vector, tree_adj, I_matrix, S_sim, f_c, metrics, edges] = analyze_tree_ising(events, num_samples)
% ANALYZE_TREE_ISING - Exactly solvable minimax entropy Ising model on a tree
% (Lynn et al., 2025) for binary {0, 1} spike events.
%
% Uses vectorized MI calculation, Prim's maximum spanning tree, exact algebraic
% (J, h) solutions, exact ancestral sampling, and connected-covariance metrics.

    if nargin < 2 || isempty(num_samples), num_samples = 10000; end

    events = double(events > 0);
    [N_cells, T_bins] = size(events);
    epsilon = 1e-6;

    % 1. Empirical marginals P(x_i = 1) and pairwise co-activation P(x_i=1, x_j=1)
    m = min(max(mean(events, 2), epsilon), 1 - epsilon);
    C = (events * events') / T_bins;

    % 2. Vectorized Mutual Information Matrix
    p11 = max(C, epsilon);
    p10 = max(m - C, epsilon);
    p01 = max(m' - C, epsilon);
    p00 = max(1 - m - m' + C, epsilon);
    m0  = 1 - m;

    I_matrix = p11 .* log(p11 ./ (m * m'))  ...
             + p10 .* log(p10 ./ (m * m0')) ...
             + p01 .* log(p01 ./ (m0 * m')) ...
             + p00 .* log(p00 ./ (m0 * m0'));
    I_matrix(1:N_cells+1:end) = 0;
    I_matrix = max((I_matrix + I_matrix') / 2, 0);

    % 3. Maximum Spanning Tree (Prim's algorithm, O(N^2), vectorized inner update)
    in_tree = false(N_cells, 1);
    in_tree(1) = true;
    max_weight = I_matrix(:, 1);
    max_weight(1) = -Inf;
    parent = ones(N_cells, 1);

    edges = zeros(N_cells - 1, 2);
    tree_adj = zeros(N_cells, N_cells);

    for k = 1:(N_cells - 1)
        valid_w = max_weight;
        valid_w(in_tree) = -Inf;
        [~, v_new] = max(valid_w);
        u_tree = parent(v_new);

        in_tree(v_new) = true;
        tree_adj(u_tree, v_new) = 1;
        tree_adj(v_new, u_tree) = 1;
        edges(k, :) = [u_tree, v_new];

        col_w = I_matrix(:, v_new);
        better = ~in_tree & (col_w > max_weight);
        max_weight(better) = col_w(better);
        parent(better) = v_new;
    end

    % 4. Exact Algebraic Solutions for J and h in {0, 1} convention (Lynn et al., Eq. 7 & 8)
    J_matrix = zeros(N_cells, N_cells);
    for k = 1:size(edges, 1)
        i = edges(k, 1);
        j = edges(k, 2);
        c_ij = max(C(i, j), epsilon);
        num = max(c_ij * (1 - m(i) - m(j) + c_ij), epsilon);
        den = max((m(i) - c_ij) * (m(j) - c_ij), epsilon);
        J_val = log(num / den);
        J_matrix(i, j) = J_val;
        J_matrix(j, i) = J_val;
    end

    h_vector = log(m ./ (1 - m));
    for i = 1:N_cells
        neighbors = find(tree_adj(i, :));
        if ~isempty(neighbors)
            c_ij = max(C(i, neighbors), epsilon);
            m_i  = m(i);
            m_j  = m(neighbors)';
            num  = max((1 - m_i) * (m_i - c_ij), epsilon);
            den  = max(m_i * (1 - m_i - m_j + c_ij), epsilon);
            h_vector(i) = h_vector(i) + sum(log(num ./ den));
        end
    end

    % 5. Exact i.i.d. Ancestral Sampling on the Tree (in {0, 1} event space)
    S_sim = zeros(N_cells, num_samples);
    S_sim(1, :) = double(rand(1, num_samples) < m(1));
    for k = 1:(N_cells - 1)
        u = edges(k, 1);
        v = edges(k, 2);
        c_uv = min(max(C(u, v), 0), min(m(u), m(v)));
        p_v_u1 = min(max(c_uv / m(u), 0), 1);
        p_v_u0 = min(max((m(v) - c_uv) / (1 - m(u)), 0), 1);
        p_v = S_sim(u, :) * p_v_u1 + (1 - S_sim(u, :)) * p_v_u0;
        S_sim(v, :) = double(rand(1, num_samples) < p_v);
    end

    metrics = evaluate_binary_model(S_sim, events);
    f_c     = metrics.fc;
    fprintf('       [Tree-Ising Result] fc = %.3f | fc_cov = %.3f | JS(P_K) = %.4f bits\n', ...
        metrics.fc, metrics.fc_cov, metrics.js_pk);
end