function [E_time_series, specific_heat, energy_pdf, energy_bins, energy_bin_edges, extra] = analyze_thermodynamics(X, param1, param2, param3, mode, tree_edges)
% ANALYZE_THERMODYNAMICS - Computes Hamiltonian/Free Energy landscapes,
% specific heat capacity, interaction-specific heat (delta_C = C - C_indep),
% and (for Tree-Ising) exact O(N) belief-propagation temperature sweeps C(T).
%
% Modes:
%   'ising'    (default) : {-1, +1} spins; (X, J, h [, beta])
%   'ising_01'           : {0, 1} events (Tree-Ising); (X, J, h [, beta, 'ising_01', edges])
%   'rbm'                : {0, 1} events; (X, W, a, b, 'rbm')

    if nargin < 5 || isempty(mode), mode = 'ising'; end
    if nargin < 6, tree_edges = []; end

    [N, T] = size(X);
    extra = struct('C_indep', NaN, 'delta_C', NaN, ...
                   'T_grid', [], 'C_curve', [], 'T_star', NaN, 'C_exact_T1', NaN);

    switch lower(mode)
        case 'ising'
            J = param1;
            h = param2(:);
            if nargin < 4 || isempty(param3), beta = 1.0; else, beta = param3; end

            if min(X(:)) >= 0 && max(X(:)) <= 1 && any(X(:) == 0)
                S = 2 * X - 1;
            else
                S = X;
            end

            E_h = -(h' * S);
            E_J = -0.5 * sum(S .* (J * S), 1);
            E_time_series = E_h + E_J;
            specific_heat = (beta^2) * var(E_time_series) / N;

            extra.C_indep = (beta^2) * var(E_h) / N;
            extra.delta_C = specific_heat - extra.C_indep;

        case 'ising_01'
            J = param1;
            h = param2(:);
            if nargin < 4 || isempty(param3), beta = 1.0; else, beta = param3; end

            V = double(X > 0);
            E_h = -(h' * V);
            E_J = -0.5 * sum(V .* (J * V), 1);
            E_time_series = E_h + E_J;
            specific_heat = (beta^2) * var(E_time_series) / N;

            extra.C_indep = (beta^2) * var(E_h) / N;
            extra.delta_C = specific_heat - extra.C_indep;

            % Exact O(N) Belief-Propagation temperature sweep C(T) on the tree
            if ~isempty(tree_edges)
                T_grid  = linspace(0.4, 2.0, 65);
                C_curve = zeros(size(T_grid));
                db = 1e-3;
                for k = 1:numel(T_grid)
                    bk = 1.0 / T_grid(k);
                    lz_p = tree_logZ(h, J, tree_edges, bk + db);
                    lz_0 = tree_logZ(h, J, tree_edges, bk);
                    lz_m = tree_logZ(h, J, tree_edges, bk - db);
                    C_curve(k) = (bk^2 / N) * max(0, (lz_p - 2 * lz_0 + lz_m) / (db^2));
                end
                [~, pk_idx] = max(C_curve);
                extra.T_grid     = T_grid;
                extra.C_curve    = C_curve;
                extra.T_star     = T_grid(pk_idx);
                lz_p1 = tree_logZ(h, J, tree_edges, 1.0 + db);
                lz_01 = tree_logZ(h, J, tree_edges, 1.0);
                lz_m1 = tree_logZ(h, J, tree_edges, 1.0 - db);
                extra.C_exact_T1 = (1.0 / N) * max(0, (lz_p1 - 2 * lz_01 + lz_m1) / (db^2));
            end

        case 'rbm'
            W = param1;
            a = param2(:);
            b = param3(:);
            V = double(X > 0);

            Z = W' * V + b;
            softplus_Z = max(Z, 0) + log1p(exp(-abs(Z)));
            E_h = -(a' * V);
            E_time_series = E_h - sum(softplus_Z, 1);
            specific_heat = var(E_time_series) / N;

            extra.C_indep = var(E_h) / N;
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