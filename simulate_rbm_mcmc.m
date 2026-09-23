% simulate_rbm_mcmc.m
function [v_sim, fc, mae_J, mae_rate] = simulate_rbm_mcmc(W, a, b, emp_events, num_samples, burn_in)
    if nargin < 5 || isempty(num_samples), num_samples = 10000; end
    if nargin < 6 || isempty(burn_in), burn_in = 1000; end

    [N_vis, ~] = size(emp_events);
    num_hidden = size(W, 2);
    
    % Initialize random visible state
    v = double(rand(N_vis, 1) > 0.5);
    v_sim = zeros(N_vis, num_samples);
    
    fprintf('    -> Running RBM MCMC (Samples: %d)...\n', num_samples);
    
    for t = 1:(num_samples + burn_in)
        % 1. Sample Hidden | Visible
        hid_probs = 1 ./ (1 + exp(-(W' * v + b)));
        h = double(rand(num_hidden, 1) < hid_probs);
        
        % 2. Sample Visible | Hidden
        vis_probs = 1 ./ (1 + exp(-(W * h + a)));
        v = double(rand(N_vis, 1) < vis_probs);
        
        if t > burn_in
            v_sim(:, t - burn_in) = v;
        end
    end
    
    % Calculate Statistics
    sim_prob = (v_sim * v_sim') / num_samples;
    emp_prob = (emp_events * emp_events') / size(emp_events, 2);
    
    tri_idx = triu(true(N_vis), 1);
    
    % 1. Second-Order Similarity (Pearson fc)
    fc = corr(sim_prob(tri_idx), emp_prob(tri_idx), 'Type', 'Pearson');
    
    % 2. Second-Order Error (MAE of Joint Probabilities)
    mae_J = mean(abs(sim_prob(tri_idx) - emp_prob(tri_idx))) / mean(emp_prob(tri_idx));
    
    % 3. First-Order Error (MAE of Firing Rates)
    mae_rate = mean(abs(mean(v_sim, 2) - mean(emp_events, 2))) / mean(emp_events, 'all');
    
    fprintf('       [RBM Result] fc = %.3f | Joint Error = %.4f | Rate Error = %.4f\n', fc, mae_J, mae_rate);
end