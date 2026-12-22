function [W, a, b, hidden_probs, sim] = analyze_rbm(events, num_hidden, max_epochs, learning_rate, num_samples, burn_in)
% ANALYZE_RBM - Trains a Centered Binary Restricted Boltzmann Machine using
% mini-batch Persistent Contrastive Divergence (PCD-5) with momentum, L2 decay,
% sparse hidden bias initialization, and Jeffreys-smoothed visible rate floor.
%
% Returns standard uncentered parameters (W, a, b) algebraically equivalent to
% the trained centered RBM so all downstream energy/sampling code works directly.

    if nargin < 2 || isempty(num_hidden), num_hidden = 10; end
    if nargin < 3 || isempty(max_epochs), max_epochs = 200; end
    if nargin < 4 || isempty(learning_rate), learning_rate = 0.02; end
    if nargin < 5 || isempty(num_samples), num_samples = 10000; end
    if nargin < 6 || isempty(burn_in), burn_in = 200; end

    events = double(events > 0);
    [N_vis, T] = size(events);

    % Hyperparameters for centered mini-batch PCD
    batch_size   = min(100, T);
    k_pcd        = 5;
    momentum     = 0.85;
    weight_decay = 1e-4;
    nu_center    = 0.01; % Running hidden-mean centering rate

    % Jeffreys-smoothed empirical visible rates (prevents over-biasing ultra-sparse states)
    emp_rates = (sum(events, 2) + 0.5) / (T + 1);
    mu_v      = mean(events, 2);

    % Initialize centered parameters: sparse hidden bias b = -2 breaks W~0 saddle point
    W    = (0.1 / sqrt(max(N_vis, 1))) * randn(N_vis, num_hidden);
    a    = log(emp_rates ./ (1 - emp_rates));
    b    = -2.0 * ones(num_hidden, 1);
    mu_h = sigmoid(b);

    dW = zeros(size(W));
    da = zeros(size(a));
    db = zeros(size(b));

    % Initialize persistent negative chains from empirical data draws
    n_chains = batch_size;
    V_neg = events(:, randi(T, 1, n_chains));

    fprintf('      Training Centered PCD-%d RBM (%d Hidden, %d Epochs, Batch %d)...\n', ...
        k_pcd, num_hidden, max_epochs, batch_size);

    for epoch = 1:max_epochs
        perm = randperm(T);
        lr = learning_rate / (1 + 0.005 * (epoch - 1)); % Gentle decay

        for start_idx = 1:batch_size:T
            end_idx = min(start_idx + batch_size - 1, T);
            V_pos = events(:, perm(start_idx:end_idx));
            B = size(V_pos, 2);

            % Positive phase (centered)
            Vc_pos = V_pos - mu_v;
            H_pos  = sigmoid(W' * Vc_pos + b);

            % Persistent negative phase (k_pcd Gibbs steps)
            for step = 1:k_pcd
                H_neg_p = sigmoid(W' * (V_neg - mu_v) + b);
                H_neg_s = double(rand(num_hidden, n_chains) < H_neg_p);
                V_neg_p = sigmoid(W * (H_neg_s - mu_h) + a);
                V_neg   = double(rand(N_vis, n_chains) < V_neg_p);
            end
            H_neg = sigmoid(W' * (V_neg - mu_v) + b);

            % Centered PCD gradients (Melchior et al., 2016)
            grad_W = (Vc_pos * (H_pos - mu_h)') / B ...
                   - ((V_neg - mu_v) * (H_neg - mu_h)') / n_chains ...
                   - weight_decay * W;
            grad_a = mean(V_pos, 2) - mean(V_neg, 2);
            grad_b = mean(H_pos, 2) - mean(H_neg, 2);

            % Momentum updates
            dW = momentum * dW + lr * grad_W;
            da = momentum * da + lr * grad_a;
            db = momentum * db + lr * grad_b;

            W = W + dW;
            a = a + da;
            b = b + db;

            % Update hidden centering offset mu_h with energy-preserving bias reparameterization
            mu_h_new = (1 - nu_center) * mu_h + nu_center * mean(H_pos, 2);
            a = a + W * (mu_h_new - mu_h);
            mu_h = mu_h_new;
        end

        if mod(epoch, 50) == 0 || epoch == max_epochs
            H_all = sigmoid(W' * (events - mu_v) + b);
            V_rec = sigmoid(W * (H_all - mu_h) + a);
            recon_mse = mean(sum((events - V_rec).^2, 1));
            fprintf('        [Epoch %d: Recon MSE %.3f | Mean H %.3f]\n', ...
                epoch, recon_mse, mean(H_all, 'all'));
        end
    end

    % Convert centered (W, a, b, mu_v, mu_h) -> exact standard uncentered RBM parameters
    a = a - W * mu_h;
    b = b - W' * mu_v;

    hidden_probs = sigmoid(W' * events + b);

    if nargout >= 5
        sim = run_rbm_mcmc(W, a, b, events, num_samples, burn_in);
    end
end

function sim = run_rbm_mcmc(W, a, b, emp_events, num_samples, burn_in)
    [N_vis, ~] = size(emp_events);
    num_hidden = size(W, 2);
    n_chains   = min(100, num_samples);
    steps_per_chain = ceil(num_samples / n_chains);

    % Initialize chains from empirical marginals for fast mixing
    p_init = mean(emp_events, 2);
    V = double(rand(N_vis, n_chains) < p_init);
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

    m = evaluate_binary_model(v_sim, emp_events);
    sim = struct('v_sim', v_sim, 'fc', m.fc, 'fc_cov', m.fc_cov, 'js_pk', m.js_pk, ...
                 'mae_J', m.mae_J, 'mae_rate', m.mae_rate);

    fprintf('       [RBM Result] fc = %.3f | fc_cov = %.3f | JS(P_K) = %.4f bits | Rate Err = %.4f\n', ...
        sim.fc, sim.fc_cov, sim.js_pk, sim.mae_rate);
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-max(min(x, 40), -40)));
end