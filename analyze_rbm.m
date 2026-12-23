function [W, a, b, hidden_probs, sim] = analyze_rbm(events, num_hidden, max_epochs, learning_rate, num_samples, burn_in)
% ANALYZE_RBM - Trains a Centered Binary Restricted Boltzmann Machine using:
%   1. Active-cell filtering (>= 3 events) to prevent silent-cell noise drowning
%   2. SVD/PCA warm-start for W so hidden units immediately align with data modes
%   3. Adam optimizer on mini-batch Centered PCD-5 with balanced L2/L1 decay (2e-4 / 1e-4)
%   4. Gentle continuous-probability equilibrium bias polish (no 0/1 sparse overshoot)

    if nargin < 2 || isempty(num_hidden), num_hidden = 10; end
    if nargin < 3 || isempty(max_epochs), max_epochs = 150; end
    if nargin < 4 || isempty(learning_rate), learning_rate = 0.01; end
    if nargin < 5 || isempty(num_samples), num_samples = 10000; end
    if nargin < 6 || isempty(burn_in), burn_in = 200; end

    events = double(events > 0);
    [N_vis, T] = size(events);

    event_counts = sum(events, 2);
    emp_rates    = (event_counts + 0.5) / (T + 1);
    a = log(emp_rates ./ (1 - emp_rates));
    W = zeros(N_vis, num_hidden);
    b = -1.0 * ones(num_hidden, 1);

    active_idx = find(event_counts >= 3);
    N_act      = numel(active_idx);

    if N_act >= 2
        V_act = events(active_idx, :);
        mu_v  = mean(V_act, 2);
        Vc    = V_act - mu_v;

        % SVD/PCA warm-start for W_act
        [U, ~, ~] = svd(Vc, 'econ');
        k_svd = min([num_hidden, size(U, 2), N_act]);
        W_act = 0.05 * randn(N_act, num_hidden);
        for k = 1:k_svd
            u_k = U(:, k);
            proj_std = std(u_k' * Vc);
            if proj_std > 1e-6
                W_act(:, k) = max(min((0.8 / proj_std) * u_k, 1.5), -1.5);
            end
        end

        a_act = a(active_idx);
        mu_h  = mean(sigmoid(W_act' * Vc + b), 2);

        batch_size = min(100, T);
        k_pcd      = 5;
        l2_decay   = 2e-4; % Balanced L2 preserves strong assemblies even on small N_act
        l1_decay   = 1e-4;
        nu_center  = 0.02;
        beta1 = 0.9; beta2 = 0.999; eps_a = 1e-8;

        mW = zeros(size(W_act)); vW = zeros(size(W_act));
        ma = zeros(size(a_act)); va = zeros(size(a_act));
        mb = zeros(size(b));     vb = zeros(size(b));
        step_t = 0;

        n_chains = batch_size;
        V_neg = V_act(:, randi(T, 1, n_chains));

        fprintf('      Training SVD-Init Adam PCD-%d RBM (N_act=%d/%d, %d Hidden, %d Epochs)...\n', ...
            k_pcd, N_act, N_vis, num_hidden, max_epochs);

        for epoch = 1:max_epochs
            perm = randperm(T);
            lr = learning_rate / (1 + 0.006 * (epoch - 1));

            for start_idx = 1:batch_size:T
                end_idx = min(start_idx + batch_size - 1, T);
                V_pos = V_act(:, perm(start_idx:end_idx));
                B = size(V_pos, 2);

                Vc_pos = V_pos - mu_v;
                H_pos  = sigmoid(W_act' * Vc_pos + b);

                for gs = 1:k_pcd
                    H_neg_p = sigmoid(W_act' * (V_neg - mu_v) + b);
                    H_neg_s = double(rand(num_hidden, n_chains) < H_neg_p);
                    V_neg_p = sigmoid(W_act * (H_neg_s - mu_h) + a_act);
                    V_neg   = double(rand(N_act, n_chains) < V_neg_p);
                end
                H_neg = sigmoid(W_act' * (V_neg - mu_v) + b);

                grad_W = (Vc_pos * (H_pos - mu_h)') / B ...
                       - ((V_neg - mu_v) * (H_neg - mu_h)') / n_chains ...
                       - l2_decay * W_act - l1_decay * sign(W_act);
                grad_a = mean(V_pos, 2) - mean(V_neg, 2);
                grad_b = mean(H_pos, 2) - mean(H_neg, 2);

                step_t = step_t + 1;
                bc1 = 1 - beta1^step_t;
                bc2 = 1 - beta2^step_t;

                mW = beta1 * mW + (1 - beta1) * grad_W;
                vW = beta2 * vW + (1 - beta2) * (grad_W.^2);
                W_act = W_act + lr * (mW / bc1) ./ (sqrt(vW / bc2) + eps_a);

                ma = beta1 * ma + (1 - beta1) * grad_a;
                va = beta2 * va + (1 - beta2) * (grad_a.^2);
                a_act = a_act + lr * (ma / bc1) ./ (sqrt(va / bc2) + eps_a);

                mb = beta1 * mb + (1 - beta1) * grad_b;
                vb = beta2 * vb + (1 - beta2) * (grad_b.^2);
                b = b + lr * (mb / bc1) ./ (sqrt(vb / bc2) + eps_a);

                mu_h_new = (1 - nu_center) * mu_h + nu_center * mean(H_pos, 2);
                a_act = a_act + W_act * (mu_h_new - mu_h);
                mu_h  = mu_h_new;
            end

            if mod(epoch, 50) == 0 || epoch == max_epochs
                H_all = sigmoid(W_act' * (V_act - mu_v) + b);
                V_rec = sigmoid(W_act * (H_all - mu_h) + a_act);
                recon_mse = mean(sum((V_act - V_rec).^2, 1));
                fprintf('        [Epoch %d: Recon MSE %.3f | Mean H %.3f | Std W %.3f]\n', ...
                    epoch, recon_mse, mean(H_all, 'all'), std(W_act(:)));
            end
        end

        % Exact conversion from centered -> standard uncentered RBM parameters
        a_act = a_act - W_act * mu_h;
        b     = b - W_act' * mu_v;

        % Gentle variance-free equilibrium bias polish using continuous probabilities
        n_cal = 500;
        V_cal = double(rand(N_act, n_cal) < mu_v);
        for gs = 1:40
            H_cal = double(rand(num_hidden, n_cal) < sigmoid(W_act' * V_cal + b));
            V_cal = double(rand(N_act, n_cal)      < sigmoid(W_act * H_cal + a_act));
        end
        for cal_it = 1:5
            p_acc = zeros(N_act, 1);
            for gs = 1:10
                H_cal   = double(rand(num_hidden, n_cal) < sigmoid(W_act' * V_cal + b));
                V_probs = sigmoid(W_act * H_cal + a_act);
                V_cal   = double(rand(N_act, n_cal) < V_probs);
                p_acc   = p_acc + mean(V_probs, 2);
            end
            rate_prob = p_acc / 10;
            % Clamped damped Newton step in log-odds using smooth probabilities (never 0)
            denom   = max(rate_prob .* (1 - rate_prob), 0.02);
            delta_a = max(min(0.25 * (mu_v - rate_prob) ./ denom, 0.10), -0.10);
            a_act   = a_act + delta_a;
        end

        W(active_idx, :) = W_act;
        a(active_idx)    = a_act;
    else
        fprintf('      [RBM] Fewer than 2 active cells (>=3 events); using independent biases.\n');
    end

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