function [W, a, b, hidden_probs, sim] = analyze_rbm(events, num_hidden, max_iter, learning_rate, num_samples, burn_in)
% ANALYZE_RBM - Trains a Binary Restricted Boltzmann Machine via CD-1 and
% optionally validates it with parallel-chain Gibbs MCMC when 5 outputs are requested.
%
% Outputs:
%   W, a, b      : Trained weights (N_vis x N_hid) and biases (N_vis x 1, N_hid x 1)
%   hidden_probs : Posterior hidden activations P(h=1 | v) (N_hid x T)
%   sim          : Struct (.v_sim, .fc, .mae_J, .mae_rate) computed only if nargout >= 5

    if nargin < 2 || isempty(num_hidden), num_hidden = 20; end
    if nargin < 3 || isempty(max_iter), max_iter = 500; end
    if nargin < 4 || isempty(learning_rate), learning_rate = 0.05; end
    if nargin < 5 || isempty(num_samples), num_samples = 10000; end
    if nargin < 6 || isempty(burn_in), burn_in = 100; end

    [N_vis, T] = size(events);

    W = 0.01 * randn(N_vis, num_hidden);
    emp_rates = min(max(mean(events, 2), 0.001), 0.999);
    a = log(emp_rates ./ (1 - emp_rates));
    b = zeros(num_hidden, 1);

    fprintf('      Training RBM (%d Hidden Units, %d Iters)...\n', num_hidden, max_iter);

    for iter = 1:max_iter
        % Positive phase (Data -> Hidden)
        pos_hid_probs  = sigmoid(W' * events + b);
        pos_hid_states = double(rand(num_hidden, T) < pos_hid_probs);

        % Negative phase (Hidden -> Reconstructed Visible -> Hidden)
        neg_vis_probs = sigmoid(W * pos_hid_states + a);
        neg_hid_probs = sigmoid(W' * neg_vis_probs + b);

        % CD-1 gradient ascent
        W = W + learning_rate * ((events * pos_hid_probs' - neg_vis_probs * neg_hid_probs') / T);
        a = a + learning_rate * mean(events - neg_vis_probs, 2);
        b = b + learning_rate * mean(pos_hid_probs - neg_hid_probs, 2);

        if mod(iter, 100) == 0
            recon_mse = mean(sum((events - neg_vis_probs).^2, 1));
            fprintf('        [Iter %d: MSE %.2f]\n', iter, recon_mse);
        end
    end

    hidden_probs = sigmoid(W' * events + b);

    if nargout >= 5
        sim = run_rbm_mcmc(W, a, b, events, num_samples, burn_in);
    end
end

function sim = run_rbm_mcmc(W, a, b, emp_events, num_samples, burn_in)
    % Parallel-chain block Gibbs sampling (uses BLAS GEMM for ~20-50x speedup)
    [N_vis, T_emp] = size(emp_events);
    num_hidden = size(W, 2);
    n_chains = min(100, num_samples);
    steps_per_chain = ceil(num_samples / n_chains);

    V = double(rand(N_vis, n_chains) > 0.5);
    v_sim = zeros(N_vis, n_chains * steps_per_chain);

    fprintf('    -> Running RBM MCMC (%d samples across %d chains, burn-in %d sweeps)...\n', ...
        num_samples, n_chains, burn_in);

    for t = 1:(burn_in + steps_per_chain)
        H = double(rand(num_hidden, n_chains) < sigmoid(W' * V + b));
        V = double(rand(N_vis, n_chains)      < sigmoid(W * H + a));
        if t > burn_in
            col_start = (t - burn_in - 1) * n_chains + 1;
            v_sim(:, col_start:(col_start + n_chains - 1)) = V;
        end
    end
    v_sim = v_sim(:, 1:num_samples);

    sim_prob = (v_sim * v_sim') / num_samples;
    emp_prob = (emp_events * emp_events') / T_emp;
    tri_idx  = triu(true(N_vis), 1);

    sim.v_sim    = v_sim;
    sim.fc       = corr(sim_prob(tri_idx), emp_prob(tri_idx), 'Type', 'Pearson');
    sim.mae_J    = mean(abs(sim_prob(tri_idx) - emp_prob(tri_idx))) / max(mean(emp_prob(tri_idx)), eps);
    sim.mae_rate = mean(abs(mean(v_sim, 2) - mean(emp_events, 2))) / max(mean(emp_events, 'all'), eps);

    fprintf('       [RBM Result] fc = %.3f | Joint Error = %.4f | Rate Error = %.4f\n', ...
        sim.fc, sim.mae_J, sim.mae_rate);
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-max(min(x, 40), -40)));
end