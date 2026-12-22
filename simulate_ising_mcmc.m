function [S_sim, simulated_prob, f_c] = simulate_ising_mcmc(J, h, beta, empirical_events, num_samples, burn_in)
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

    % Initialize random {-1, +1} spin state and local field C = h + J*S
    S = 2 * double(rand(N, 1) > 0.5) - 1;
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

        % Periodic exact refresh to prevent floating-point drift
        if mod(t, 1000) == 0
            C = h + J * S;
        end

        if t > burn_in
            S_sim(:, t - burn_in) = S;
        end
    end

    % Evaluate joint firing probability agreement (f_c) in {0, 1} event space
    events_sim = (S_sim + 1) / 2;
    if min(empirical_events(:)) >= 0
        events_emp = double(empirical_events > 0);
    else
        events_emp = (empirical_events + 1) / 2;
    end

    simulated_prob = (events_sim * events_sim') / num_samples;
    empirical_prob = (events_emp * events_emp') / size(events_emp, 2);

    tri_idx = triu(true(N), 1);
    f_c = corr(simulated_prob(tri_idx), empirical_prob(tri_idx), 'Type', 'Pearson');
    fprintf('       [Result] Model fc = %.3f\n', f_c);
end