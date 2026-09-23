% simulate_ising_mcmc.m
function [S_sim, simulated_prob, f_c] = simulate_ising_mcmc(J, h, beta, empirical_events, num_samples, burn_in)
    % SIMULATE_ISING_MCMC - Runs a Gibbs Sampler on an estimated Ising model
    % to generate artificial binary transients and validate functional connectivity (fc).
    %
    % Inputs:
    %   J                   : Estimated functional coupling matrix (N x N)
    %   h                   : Estimated first-order bias vector (N x 1)
    %   beta                : The temperature parameter used during estimation
    %   empirical_events    : The real events matrix (N x T, for calculating fc)
    %   num_samples         : Number of artificial time bins to generate (default: 10000)
    %   burn_in             : Number of initial sweeps to discard (default: 1000)
    
    if nargin < 5 || isempty(num_samples), num_samples = 10000; end
    if nargin < 6 || isempty(burn_in), burn_in = 1000; end

    N = size(J, 1);
    
    % Initialize the network in a random state of {-1, 1}
    S = sign(randn(N, 1));
    S(S == 0) = 1; 
    
    S_sim = zeros(N, num_samples);
    total_sweeps = num_samples + burn_in;

    J = zeros(size(J));
    
    fprintf('    -> Running Gibbs MCMC (Samples: %d, Burn-in: %d)...\n', num_samples, burn_in);
    
    % 1. The MCMC Loop
    for t = 1:total_sweeps
        % Randomize the update order to prevent artificial oscillations
        update_order = randperm(N);
        
        for idx = 1:N
            i = update_order(idx);
            
            % Calculate Local Field C_i = h_i + sum_j(J_ij * S_j)
            % J(i, :) is 1xN, S is Nx1. Dot product yields a scalar.
            C_i = h(i) + (J(i, :) * S);
            
            % Calculate probability of firing (+1 state) using Glauber dynamics
            p_fire = 0.5 * (1 + tanh(beta * C_i));
            
            % Roll the digital die
            if rand() < p_fire
                S(i) = 1;
            else
                S(i) = -1;
            end
        end
        
        % 2. Record the state (only after the system has stabilized)
        if t > burn_in
            S_sim(:, t - burn_in) = S;
        end
    end
    
    % 3. Evaluate the Simulation
    fprintf('    -> Calculating Simulated vs Empirical Joint Probability (fc)...\n');
    
    % Convert simulated Ising spins {-1, 1} back to biological spikes {0, 1}
    events_sim = (S_sim + 1) / 2;
    
    % Convert empirical target {-1, 1} back to biological spikes {0, 1}
    % (We reconstruct it from empirical_Z, which we will now pass as the raw events)
    events_emp = (empirical_events + 1) / 2; 
    
    % --- Use Joint Firing Probability instead of Pearson ---
    % Probability = (Count of simultaneous spikes) / (Total time bins)
    simulated_prob = (events_sim * events_sim') / num_samples;
    empirical_prob = (events_emp * events_emp') / size(events_emp, 2);
    
    % Extract the upper triangles to compute fc (Fortel's validation metric)
    tri_idx = triu(true(N), 1);
    P_sim_vec = simulated_prob(tri_idx);
    P_emp_vec = empirical_prob(tri_idx);
    
    % Calculate the final model fitness (r) between the empirical and simulated probabilities
    f_c = corr(P_sim_vec, P_emp_vec, 'Type', 'Pearson');
    
    fprintf('       [Result] Model fc = %.3f\n', f_c);
end