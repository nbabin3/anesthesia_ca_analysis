function [S_sim, simulated_prob, f_c, metrics] = simulate_ising_mcmc(J, h, beta, empirical_events, num_samples, burn_in)
% SIMULATE_ISING_MCMC - Glauber Gibbs sampler for a symmetric Ising model
% with {-1, +1} spins and Hamiltonian H(S) = -h'*S - 0.5*S'*J*S.
%
% Uses incremental local-field updates (O(N) only on spin flips) for ~10x speedup.

    if nargin < 5 || isempty(num_samples), num_samples = 10000; end
    if nargin < 6 || isempty(burn_in), burn_in = 1000; end

    N = size(J, 1);
    J = (J + J') / 2;
    J(1:N+1:end) = 0;
    h = h(:);

    % Initialize spin state from independent marginals (faster burn-in for sparse data)
    p_init = 0.5 * (1 + tanh(beta * h));
    S = 2 * double(rand(N, 1) < p_init) - 1;
    C = h + J * S;

    S_sim = zeros(N, num_samples);
    total_sweeps = num_samples + burn_in;

    fprintf('    -> Running Gibbs MCMC (Samples: %d, Burn-in: %d)...\n', num_samples, burn_in);

    for t = 1:total_sweeps
        update_order = randperm(N);
        u = rand(N, 1);

        for idx = 1:N
            i = update_order(idx);
            p_fire = 0.5 * (1 + tanh(beta * C(i)));
            s_new = 2 * double(u(idx) < p_fire) - 1;

            if s_new ~= S(i)
                C = C + (s_new - S(i)) * J(:, i);
                S(i) = s_new;
            end
        end

        if mod(t, 1000) == 0
            C = h + J * S;
        end

        if t > burn_in
            S_sim(:, t - burn_in) = S;
        end
    end

    if nargin >= 4 && ~isempty(empirical_events)
        metrics = evaluate_binary_model(S_sim, empirical_events);
        simulated_prob = metrics.sim_prob;
        f_c = metrics.fc;
        fprintf('       [Result] fc = %.3f | fc_cov = %.3f | JS(P_K) = %.4f bits | Rate Err = %.4f\n', ...
            metrics.fc, metrics.fc_cov, metrics.js_pk, metrics.mae_rate);
    else
        ev_sim = (S_sim + 1) / 2;
        simulated_prob = (ev_sim * ev_sim') / num_samples;
        f_c = NaN;
        metrics = struct('sim_prob', simulated_prob);
    end
end