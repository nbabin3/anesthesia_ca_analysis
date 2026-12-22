function [J_matrix, spatial_prior, best_params, h_vector, fc, S_sim, R_ee_ss, R_ee_mm, ee, ss, mm] = analyze_ising_model(events, stat, lambda_space, do_grid_search, num_samples)
% ANALYZE_ISING_MODEL - Estimates a spatially-constrained pairwise Ising model
% via Contrastive Divergence (CD-1) with optional (lambda, beta) grid search.

    if nargin < 3 || isempty(lambda_space), lambda_space = 100; end
    if nargin < 4 || isempty(do_grid_search), do_grid_search = false; end
    if nargin < 5 || isempty(num_samples), num_samples = 10000; end

    [N_cells, T] = size(events);
    tri_idx = triu(true(N_cells), 1);
    S = (events * 2) - 1; % Convert {0, 1} to {-1, +1}

    % 1. Micro-scale spatial structural prior W(i,j) = exp(-d_ij / lambda_space)
    coords = cell2mat(arrayfun(@(s) double(s.med(:)'), stat(:), 'UniformOutput', false));
    W = exp(-squareform(pdist(coords)) / lambda_space);
    W(1:N_cells+1:end) = 0;
    spatial_prior = W;

    % 2. Fit model (grid search or default hyperparameters)
    if do_grid_search
        fprintf('    Running Grid Search (tuning Lambda and Beta)...\n');
        lambdas = [0.02, 0.1];
        betas   = [0.1, 0.5, 1.0];

        best_fc = -Inf;
        best_lambda = lambdas(1);
        best_beta = betas(1);
        best_J = zeros(N_cells);
        best_h = zeros(N_cells, 1);
        best_S_sim = [];

        for l = 1:numel(lambdas)
            for b = 1:numel(betas)
                fprintf('    Searching Lambda = %.3f, Beta = %.2f...\n', lambdas(l), betas(b));
                [J_test, h_test, fc_test, S_sim_test] = run_gradient_ascent(S, W, lambdas(l), betas(b), 150, num_samples);
                if fc_test > best_fc
                    best_fc = fc_test;
                    best_lambda = lambdas(l);
                    best_beta = betas(b);
                    best_J = J_test;
                    best_h = h_test;
                    best_S_sim = S_sim_test;
                end
            end
        end
        fprintf('      -> Best Params: Lambda = %.4f, Beta = %.2f (f_c = %.3f)\n', best_lambda, best_beta, best_fc);
    else
        best_lambda = 0;
        best_beta   = 1.0;
        fprintf('    Optimizing Ising Model (N=%d) | Lambda=%.4f, Beta=%.2f...\n', N_cells, best_lambda, best_beta);
        [best_J, best_h, best_fc, best_S_sim] = run_gradient_ascent(S, W, best_lambda, best_beta, 150, num_samples);
    end

    % 3. Empirical vs Independent & Simulated Validation Correlations
    m = mean(events, 2);
    s = (best_S_sim + 1) / 2;

    ee = (events * events') / T;
    mm = m * m';
    ss = (s * s') / size(s, 2);

    R_ee_mm = corr(ee(tri_idx), mm(tri_idx), 'type', 'Pearson');
    R_ee_ss = corr(ee(tri_idx), ss(tri_idx), 'type', 'Pearson');

    J_matrix = best_J;
    h_vector = best_h;
    fc       = best_fc;
    S_sim    = best_S_sim;

    best_params.lambda = best_lambda;
    best_params.beta   = best_beta;
end

function [J, h, fc, S_sim] = run_gradient_ascent(S, W, lambda, beta, max_iter, num_samples)
    [N_cells, t_max] = size(S);
    diag_idx = 1:N_cells+1:N_cells^2;

    lr_J = 0.05;
    lr_h = 0.05;
    tolerance = 1e-4;
    epsilon = 1e-8;

    J = zeros(N_cells, N_cells);

    % Analytical independent-model initialization of first-order bias h
    m = min(max(mean(S, 2), -0.999), 0.999);
    h = atanh(m) / beta;

    % Precompute empirical statistics once
    data_rate  = mean(S, 2);
    data_coact = (S * S') / t_max;

    best_fc = -Inf;
    best_J = J;
    best_h = h;
    best_S_sim = zeros(N_cells, num_samples);

    for iter = 1:max_iter
        J_old = J;
        h_old = h;

        % 1. Contrastive Divergence (CD-1) sequential Gibbs pass (column-major J(:,i))
        S_sim_cd = S;
        for i = 1:N_cells
            C_i = h(i) + (J(:, i)' * S_sim_cd);
            p_fire = 0.5 * (1 + tanh(beta * C_i));
            S_sim_cd(i, :) = (rand(1, t_max) < p_fire) * 2 - 1;
        end

        model_rate  = mean(S_sim_cd, 2);
        model_coact = (S_sim_cd * S_sim_cd') / t_max;

        % 2. Gradient updates (scaled by beta per Boltzmann log-likelihood)
        grad_J = beta * (data_coact - model_coact);
        if lambda > 0
            sgn_J = J ./ (abs(J) + epsilon);
            grad_J = grad_J - lambda * (abs(J) - W) .* sgn_J;
        end
        J = J + lr_J * grad_J;
        J = (J + J') / 2;
        J(diag_idx) = 0;

        h = h + lr_h * beta * (data_rate - model_rate);

        % 3. Convergence / Checkpoint MCMC evaluation
        converged = max(abs(J(:) - J_old(:))) < tolerance && max(abs(h(:) - h_old(:))) < tolerance;
        if converged || iter == max_iter || mod(iter, 75) == 0
            if converged
                fprintf('   GRADIENT ASCENT: Converged at iter %d.\n', iter);
            elseif iter == max_iter
                fprintf('   GRADIENT ASCENT: Reached max iterations (%d).\n', max_iter);
            else
                fprintf('   ITERATION: %d\n', iter);
            end

            [S_sim_temp, ~, temp_fc] = simulate_ising_mcmc(J, h, beta, S, num_samples);
            if temp_fc > best_fc
                best_fc = temp_fc;
                best_J = J;
                best_h = h;
                best_S_sim = S_sim_temp;
            end
            if converged || iter == max_iter
                break;
            end
        end
    end

    J = best_J;
    h = best_h;
    fc = best_fc;
    S_sim = best_S_sim;
end