% analyze_rbm.m
function [W, a, b, hidden_probs] = analyze_rbm(events, num_hidden, max_iter, learning_rate)
    % ANALYZE_RBM - Trains a Restricted Boltzmann Machine on binary spike trains
    % Inputs:
    %   events        : N_cells x T binary matrix {0, 1}
    %   num_hidden    : Number of latent hidden units to model


    %% ADD A LOCAL INHIBITORY LAYER IN CD1

    
    if nargin < 2 || isempty(num_hidden), num_hidden = 20; end
    if nargin < 3 || isempty(max_iter), max_iter = 500; end
    if nargin < 4 || isempty(learning_rate), learning_rate = 0.05; end

    [N_vis, T] = size(events);

    % Initialize weights with small random values to break symmetry
    W = 0.01 * randn(N_vis, num_hidden); 
    
    % Initialize biases based on empirical firing rates to speed up convergence
    emp_rates = mean(events, 2);
    emp_rates(emp_rates == 0) = 0.001; % Prevent log(0)
    emp_rates(emp_rates == 1) = 0.999;
    a = log(emp_rates ./ (1 - emp_rates)); 
    b = zeros(num_hidden, 1);

    fprintf('      Training RBM (%d Hidden Units, %d Iters)... \n', num_hidden, max_iter);

    for iter = 1:max_iter
        % -------------------------------------------------------------
        % 1. Positive Phase (Data -> Hidden)
        % -------------------------------------------------------------
        pos_hid_input = (W' * events) + b; 
        pos_hid_probs = 1 ./ (1 + exp(-pos_hid_input));
        
        % Sample hidden states for the reconstruction pass
        pos_hid_states = double(rand(num_hidden, T) < pos_hid_probs);

        % -------------------------------------------------------------
        % 2. Negative Phase (Hidden -> Hallucinated Data -> Hidden)
        % -------------------------------------------------------------
        neg_vis_input = (W * pos_hid_states) + a; 
        neg_vis_probs = 1 ./ (1 + exp(-neg_vis_input)); % Hallucinated spikes
        
        neg_hid_input = (W' * neg_vis_probs) + b;
        neg_hid_probs = 1 ./ (1 + exp(-neg_hid_input));

        % -------------------------------------------------------------
        % 3. Calculate Gradients (Contrastive Divergence)
        % -------------------------------------------------------------
        grad_W = (events * pos_hid_probs' - neg_vis_probs * neg_hid_probs') / T;
        grad_a = mean(events - neg_vis_probs, 2);
        grad_b = mean(pos_hid_probs - neg_hid_probs, 2);

        % -------------------------------------------------------------
        % 4. Weight Updates
        % -------------------------------------------------------------
        W = W + (learning_rate * grad_W);
        a = a + (learning_rate * grad_a);
        b = b + (learning_rate * grad_b);
        
        if mod(iter, 100) == 0
            % Mean Squared Error of the reconstruction for monitoring
            recon_mse = mean(sum((events - neg_vis_probs).^2, 1));
            fprintf('[Iter %d: MSE %.2f] \n', iter, recon_mse);
        end
    end
    fprintf(' Done.\n');
    
    % Return the final time-series activation probabilities for the hidden units
    hidden_probs = 1 ./ (1 + exp(-(W' * events + b)));
end