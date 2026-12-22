function [E_time_series, specific_heat, energy_pdf, energy_bins, energy_bin_edges] = analyze_thermodynamics(X, param1, param2, param3, mode)
% ANALYZE_THERMODYNAMICS - Computes Hamiltonian/Free Energy time series,
% specific heat capacity, and energy PDF (Freedman-Diaconis histogram).
%
% Modes:
%   Ising (default): analyze_thermodynamics(S_or_events, J, h [, beta])
%       S_or_events is converted to {-1, +1} if given in {0, 1}.
%       E(t) = -h'*S - 0.5 * S'*J*S;  C = beta^2 * Var(E) / N
%   RBM free energy: analyze_thermodynamics(events, W, a, b, 'rbm')
%       Exact marginalized free energy for binary {0, 1} visible units:
%       F(v) = -a'*v - sum_k log(1 + exp(b_k + W(:,k)'*v));  C = Var(F) / N

    if nargin < 5 || isempty(mode), mode = 'ising'; end

    [N, T] = size(X);

    switch lower(mode)
        case 'ising'
            J = param1;
            h = param2(:);
            if nargin < 4 || isempty(param3), beta = 1.0; else, beta = param3; end

            % Auto-convert {0, 1} events to {-1, +1} Ising spins if needed
            if min(X(:)) >= 0 && max(X(:)) <= 1 && any(X(:) == 0)
                S = 2 * X - 1;
            else
                S = X;
            end

            E_h = -(h' * S);
            E_J = -0.5 * sum(S .* (J * S), 1);
            E_time_series = E_h + E_J;
            specific_heat = (beta^2) * var(E_time_series) / N;

        case 'rbm'
            W = param1;
            a = param2(:);
            b = param3(:);
            V = double(X > 0);

            % Numerically stable softplus: log(1 + exp(z)) = max(z,0) + log1p(exp(-|z|))
            Z = W' * V + b;
            softplus_Z = max(Z, 0) + log1p(exp(-abs(Z)));
            E_time_series = -(a' * V) - sum(softplus_Z, 1);
            specific_heat = var(E_time_series) / N;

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