% analyze_ising_model.m
function [J_matrix, spatial_prior, best_params, h_vector, fc, S_sim, R_ee_ss, R_ee_mm, ee, ss, mm] = analyze_ising_model(events, stat, lambda_space, do_grid_search)
    % ANALYZE_ISING_MODEL - Estimates a spatially-constrained Ising model 
    % Supports optional hyperparameter grid search for Beta and Lambda.
    
    if nargin < 3 || isempty(lambda_space), lambda_space = 100; end
    if nargin < 4 || isempty(do_grid_search), do_grid_search = false; end
    
    [N_cells, T] = size(events);
    tri_idx = triu(true(N_cells), 1);

    S = (events * 2) - 1; % Convert {0, 1} to {-1, 1}
    
    % 1. Construct the Micro-Scale Structural Prior (W)
    coords = zeros(N_cells, 2);
    for i = 1:N_cells
        coords(i, :) = stat(i).med; 
    end
    dist_matrix = squareform(pdist(coords));
    W = exp(-dist_matrix / lambda_space); 
    W(logical(eye(N_cells))) = 0;
    spatial_prior = W;

    % 2. Hyperparameter Grid Search (Optional)
    if do_grid_search
        fprintf('    Running Grid Search (tuning hyperparameters Lambda and Beta)...\n');
        
        lambdas = [0.02, 0.1];  
        betas = [0.1, 0.5, 1.0];
        
        best_fc = -Inf;
        best_lambda = lambdas(1);
        best_beta = betas(1);
        best_J = zeros(N_cells);
        best_h = zeros(N_cells, 1);
        
        
        % Z_vec = empirical_Z(tri_idx);
        
        for l = 1:length(lambdas)
            for b = 1:length(betas)

                fprintf('    Searching Lambda = %.3f , Beta = %.2f ...\n', lambdas(l), betas(b));

                % Fast, low-iteration run for estimation (Ignore h output here)
                [J_test, h_test, fc_test, S_sim_test] = run_gradient_ascent(S, W, lambdas(l), betas(b), 150);
                % [~, ~, fc] = simulate_ising_mcmc(J_test, h_test, betas(b), S);
                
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
        % Default Fallback
        % best_lambda = 0.02;
        best_lambda = 0;
        best_beta = 1.0;
        [best_J, best_h, best_fc, best_S_sim] = run_gradient_ascent(S, W, best_lambda, best_beta, 150);
    end
    
    % 3. Final Full-Depth Optimization
    fprintf('    Optimizing Ising Model (N=%d) | Lambda=%.4f, Beta=%.2f...\n', N_cells, best_lambda, best_beta);
    
    m = mean(events, 2);
    s = (best_S_sim + 1) / 2;

    ee = events * events';
    mm = m * m';
    ss = s * s';

    R_ee_mm = corr(ee(tri_idx), mm(tri_idx), 'type', 'Pearson');
    R_ee_ss = corr(ee(tri_idx), ss(tri_idx), 'type', 'Pearson');

    % Catch both J_matrix and h_vector on the best run
    J_matrix            = best_J;
    h_vector            = best_h;
    fc                  = best_fc;
    S_sim               = best_S_sim;

    best_params.lambda  = best_lambda;
    best_params.beta    = best_beta;
end




% --- SUB-FUNCTION: Gradient Ascent (Covariance-Tuned CD-1) ---
function [J, h, fc, S_sim] = run_gradient_ascent(S, W, lambda, beta, max_iter)
    [N_cells, t_max] = size(S);
    
    % Asymmetric learning rates: h needs more power to pull the network down
    learning_rate_J = 0.05; 
    learning_rate_h = 0.05;  
    tolerance = 1e-4;
    
    J = zeros(N_cells, N_cells); 
    
    % -------------------------------------------------------------
    % Analytical Initialization of First-Order Bias (h)
    % -------------------------------------------------------------
    m = mean(S, 2);
    m(m >= 0.999) = 0.999;
    m(m <= -0.999) = -0.999;
    h = atanh(m) / beta; 
    
    % -------------------------------------------------------------
    % 1. Calculate Empirical (Data) Terms ONCE
    % -------------------------------------------------------------
    data_rate = mean(S, 2); 
    data_coact = (S * S') / t_max; 
    
    % COVARIANCE: Coactivation minus outer product of rates
    data_cov = data_coact - (data_rate * data_rate');

    best_fc = -Inf;
    best_J = J;
    best_h = h;
    best_S_sim = zeros(N_cells, 20000);

    for iter = 1:max_iter
        J_old = J;
        h_old = h;
        
        % -------------------------------------------------------------
        % 2. Contrastive Divergence (The "Dream" Phase)
        % -------------------------------------------------------------
        S_sim_cd = S; % Start simulation at the empirical states
        
        % Run 1 step of Gibbs Sampling (Sequential update)
        for i = 1:N_cells
            C_i = h(i) + (J(i, :) * S_sim_cd);
            p_fire = 0.5 * (1 + tanh(beta * C_i));
            
            % Spin update {-1, 1}
            S_sim_cd(i, :) = (rand(1, t_max) < p_fire) * 2 - 1; 
        end
        
        % Calculate Model Terms based on the HALLUCINATED data
        % s = (S_sim_cd + 1) / 2;
        model_rate = mean(S_sim_cd, 2);
        model_coact = (S_sim_cd * S_sim_cd') / t_max;
        model_cov = model_coact - (model_rate * model_rate');
        
        % -------------------------------------------------------------
        % 3. Gradient Updates
        % -------------------------------------------------------------
        % --- 2nd-Order Gradient (Update J using Coactivation Difference) ---
        % grad_unconstrained_J = data_cov - model_cov;
        grad_unconstrained_J = data_coact - model_coact;
        
        epsilon = 1e-8;
        sgn_J = J ./ (abs(J) + epsilon);
        penalty = lambda * (abs(J) - W) .* sgn_J; 
        
        grad_total_J = grad_unconstrained_J - penalty;
        J = J + (learning_rate_J * grad_total_J);
        
        % Force Symmetry & Zero Diagonal
        J = (J + J') / 2;
        J(logical(eye(N_cells))) = 0;
        
        % --- 1st-Order Gradient (Update h using Rate Difference) ---
        grad_h = data_rate - model_rate;
        h = h + (learning_rate_h * grad_h);
    
        % -------------------------------------------------------------
        % 4. Convergence and Fit Checking
        % -------------------------------------------------------------
        if iter == max_iter || mod(iter, 75) == 0
            if iter == max_iter
                fprintf('   GRADIENT ASCENT: Reached max iterations (%d).\n', max_iter);            
            else
                fprintf('   ITERATION: %d\n', iter);
            end
            
            [S_sim_temp, ~, temp_fc] = simulate_ising_mcmc(J, h, beta, S);
            if temp_fc > best_fc
                best_fc = temp_fc;
                best_J = J;
                best_h = h;
                best_S_sim = S_sim_temp;
            end
            
            if iter == max_iter
                break;
            end
        end
        
        % Check if J, h have converged
        if max(abs(J(:) - J_old(:))) < tolerance && max(abs(h(:) - h_old(:))) < tolerance
            fprintf('   GRADIENT ASCENT: Converged at iter %d.\n', iter);

            [S_sim_temp, ~, temp_fc] = simulate_ising_mcmc(J, h, beta, S);
            if temp_fc > best_fc
                best_fc = temp_fc;
                best_J = J;
                best_h = h;
                best_S_sim = S_sim_temp;
            end
            break;
        end
    end

    % Return the J, h with highest f_c
    J = best_J;
    h = best_h;
    fc = best_fc;
    S_sim = best_S_sim;
end