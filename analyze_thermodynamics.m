function [E_time_series, specific_heat, energy_pdf, energy_bins, energy_bin_edges, extra] = analyze_thermodynamics(X, param1, param2, param3, mode, tree_edges)
% ANALYZE_THERMODYNAMICS - Computes Hamiltonian/Free Energy landscapes,
% specific heat capacity, true independent-null interaction heat capacity
% (delta_C = C - C_indep), and (for Tree-Ising) exact O(N) BP C(T) sweeps.
%
% Modes:
%   'ising'    (default) : {-1, +1} spins; (X, J, h [, beta])
%   'ising_01'           : {0, 1} events (Tree-Ising); (X, J, h [, beta, 'ising_01', edges])
%   'rbm'                : {0, 1} events; (X, W, a, b, 'rbm')

    if nargin < 5 || isempty(mode), mode = 'ising'; end
    if nargin < 6, tree_edges = []; end

    [N, T] = size(X);

    % Convert input to {0, 1} to compute convention-invariant independent null C_indep
    if min(X(:)) < 0
        V_emp = double(X > 0);
    else
        V_emp = double(X > 0);
    end
    m_emp = min(max(mean(V_emp, 2), 1e-6), 1 - 1e-6);
    h_ind = log(m_emp ./ (1 - m_emp));

    extra = struct('C_indep', NaN, 'delta_C', NaN, ...
                   'T_grid', [], 'C_curve', [], 'C_indep_curve', [], ...
                   'T_star', NaN, 'T_star_excess', NaN, 'C_exact_T1', NaN);

    switch lower(mode)
        case 'ising'
            J = param1;
            h = param2(:);
            if nargin < 4 || isempty(param3), beta = 1.0; else, beta = param3; end

            S = 2 * V_emp - 1;
            E_h = -(h' * S);
            E_J = -0.5 * sum(S .* (J * S), 1);
            E_time_series = E_h + E_J;
            specific_heat = (beta^2) * var(E_time_series) / N;

            extra.C_indep = indep_specific_heat(h_ind, beta);
            extra.delta_C = specific_heat - extra.C_indep;

        case 'ising_01'
            J = param1;
            h = param2(:);
            if nargin < 4 || isempty(param3), beta = 1.0; else, beta = param3; end

            E_h = -(h' * V_emp);
            E_J = -0.5 * sum(V_emp .* (J * V_emp), 1);
            E_time_series = E_h + E_J;
            specific_heat = (beta^2) * var(E_time_series) / N;

            extra.C_indep = indep_specific_heat(h_ind, beta);
            extra.delta_C = specific_heat - extra.C_indep;

            % Exact O(N) Belief-Propagation temperature sweep C(T) over T in [0.3, 4.0]
            if ~isempty(tree_edges)
                T_grid        = linspace(0.3, 4.0, 100);
                C_curve       = zeros(size(T_grid));
                C_indep_curve = zeros(size(T_grid));
                db = 1e-3;
                for k = 1:numel(T_grid)
                    bk = 1.0 / T_grid(k);
                    lz_p = tree_logZ(h, J, tree_edges, bk + db);
                    lz_0 = tree_logZ(h, J, tree_edges, bk);
                    lz_m = tree_logZ(h, J, tree_edges, bk - db);
                    C_curve(k)       = (bk^2 / N) * max(0, (lz_p - 2 * lz_0 + lz_m) / (db^2));
                    C_indep_curve(k) = indep_specific_heat(h_ind, bk);
                end
                [~, pk_idx]   = max(C_curve);
                [max_ex, pk_ex_id] = max(C_curve - C_indep_curve);

                extra.T_grid        = T_grid;
                extra.C_curve       = C_curve;
                extra.C_indep_curve = C_indep_curve;
                extra.T_star        = T_grid(pk_idx);
                if max_ex > 1e-3
                    extra.T_star_excess = T_grid(pk_ex_id);
                else
                    extra.T_star_excess = NaN;
                end

                lz_p1 = tree_logZ(h, J, tree_edges, 1.0 + db);
                lz_01 = tree_logZ(h, J, tree_edges, 1.0);
                lz_m1 = tree_logZ(h, J, tree_edges, 1.0 - db);
                extra.C_exact_T1 = (1.0 / N) * max(0, (lz_p1 - 2 * lz_01 + lz_m1) / (db^2));
            end

        case 'rbm'
            W = param1;
            a = param2(:);
            b = param3(:);

            Z = W' * V_emp + b;
            softplus_Z = max(Z, 0) + log1p(exp(-abs(Z)));
            E_time_series = -(a' * V_emp) - sum(softplus_Z, 1);
            specific_heat = var(E_time_series) / N;

            extra.C_indep = indep_specific_heat(h_ind, 1.0);
            extra.delta_C = specific_heat - extra.C_indep;

        otherwise
            error('analyze_thermodynamics: Unknown mode "%s".', mode);
    end

    % Freedman-Diaconis dynamic binning bounded to [15, 50]
    iqr_E = iqr(E_time_series);
    if iqr_E > 0
        bin_width = 2 * iqr_E / (T^(1/3));
        num_bins  = min(50, max(15, ceil((max(E_time_series) - min(E_time_series)) / bin_width)));
    else
        num_bins = 15;
    end

    [energy_pdf, energy_bin_edges] = histcounts(E_time_series, num_bins, 'Normalization', 'pdf');
    energy_bins = energy_bin_edges(1:end-1) + diff(energy_bin_edges) / 2;
end

function C_ind = indep_specific_heat(h_ind, beta)
    % Exact specific heat of an independent model with empirical rates m_i
    z = max(min(beta * h_ind, 40), -40);
    p = 1 ./ (1 + exp(-z));
    C_ind = (beta^2 / numel(h_ind)) * sum((h_ind.^2) .* p .* (1 - p));
end

function logZ = tree_logZ(h, J, edges, beta)
    % Exact O(N) bottom-up log-space belief propagation for {0,1} tree Ising model
    N = numel(h);
    lm0 = zeros(N, 1);
    lm1 = beta * h(:);

    for k = size(edges, 1):-1:1
        u = edges(k, 1);
        v = edges(k, 2);
        m0 = lse2(lm0(v), lm1(v));
        m1 = lse2(lm0(v), lm1(v) + beta * J(u, v));
        lm0(u) = lm0(u) + m0;
        lm1(u) = lm1(u) + m1;
    end
    logZ = lse2(lm0(1), lm1(1));
end

function y = lse2(a, b)
    m = max(a, b);
    y = m + log(exp(a - m) + exp(b - m));
end