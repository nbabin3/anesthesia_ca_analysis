% analyze_tree_ising.m
function [J_matrix, h_vector, tree_adj, I_matrix, S_sim, f_c] = analyze_tree_ising(events)
    % ANALYZE_TREE_ISING - Exactly solvable minimax entropy Ising model 
    % on a tree graph (Lynn et al., 2025).
    %
    % Inputs:
    %   events : N_cells x T_bins binary matrix {0, 1}
    % Outputs:
    %   J_matrix : N x N symmetric interaction matrix (zeros where no edge exists)
    %   h_vector : N x 1 vector of intrinsic biases
    %   tree_adj : N x N binary adjacency matrix of the optimal tree
    %   I_matrix : N x N matrix of mutual information between all pairs

    [N_cells, T_bins] = size(events);
    
    % Small epsilon to prevent log(0) or division by zero in deterministic math
    epsilon = 1e-6;
    
    % -------------------------------------------------------------
    % 1. Calculate Empirical Probabilities (Observables)
    % -------------------------------------------------------------
    % Mean firing probability P(x_i = 1)
    m = mean(events, 2);
    m(m < epsilon) = epsilon;
    m(m > 1 - epsilon) = 1 - epsilon;
    
    % Pairwise co-activation P(x_i = 1, x_j = 1)
    C = (events * events') / T_bins;
    
    % -------------------------------------------------------------
    % 2. Calculate Mutual Information Matrix
    % -------------------------------------------------------------
    I_matrix = zeros(N_cells, N_cells);
    
    for i = 1:N_cells
        for j = (i+1):N_cells
            
            % Joint probabilities for the 4 possible states {0,0}, {0,1}, {1,0}, {1,1}
            p11 = C(i, j);
            p10 = m(i) - C(i, j);
            p01 = m(j) - C(i, j);
            p00 = 1 - m(i) - m(j) + C(i, j);
            
            % Apply epsilon boundaries
            p11 = max(p11, epsilon);
            p10 = max(p10, epsilon);
            p01 = max(p01, epsilon);
            p00 = max(p00, epsilon);
            
            % Marginal probabilities
            pi_1 = m(i); pi_0 = 1 - m(i);
            pj_1 = m(j); pj_0 = 1 - m(j);
            
            % Mutual Information calculation
            I_11 = p11 * log(p11 / (pi_1 * pj_1));
            I_10 = p10 * log(p10 / (pi_1 * pj_0));
            I_01 = p01 * log(p01 / (pi_0 * pj_1));
            I_00 = p00 * log(p00 / (pi_0 * pj_0));
            
            I_matrix(i, j) = I_11 + I_10 + I_01 + I_00;
            I_matrix(j, i) = I_matrix(i, j); % Symmetric
        end
    end
    
    
    % -------------------------------------------------------------
    % 3. Find the Optimal Tree (Minimax Entropy Principle)
    % -------------------------------------------------------------
    % We want the MAXIMUM spanning tree to maximize mutual information.
    % To avoid version/toolbox collisions with minspantree or graph objects,
    % we utilize a custom, highly-optimized Prim's Algorithm (O(V^2)).
    
    in_tree = false(N_cells, 1);
    in_tree(1) = true; % Initialize tree with the first neuron
    
    % Track the maximum connection from the current tree to nodes outside the tree
    max_weight = I_matrix(1, :); 
    max_weight(1) = -Inf; % A node cannot connect to itself
    parent = ones(1, N_cells); % Tracks which tree node provides the max connection
    
    edges = zeros(N_cells - 1, 2);
    tree_adj = zeros(N_cells, N_cells);
    
    for k = 1:(N_cells - 1)
        % Find the node outside the tree with the strongest connection to the tree
        valid_weights = max_weight;
        valid_weights(in_tree) = -Inf; % Mask out nodes already in the tree
        
        [~, v_new] = max(valid_weights);
        u_tree = parent(v_new);
        
        % Add the new edge to the tree
        in_tree(v_new) = true;
        tree_adj(u_tree, v_new) = 1;
        tree_adj(v_new, u_tree) = 1;
        edges(k, :) = [u_tree, v_new];
        
        % Update the connection weights for the remaining outside nodes
        % If the newly added node has a stronger connection to an outside node, update it
        for v = 1:N_cells
            if ~in_tree(v) && I_matrix(v_new, v) > max_weight(v)
                max_weight(v) = I_matrix(v_new, v);
                parent(v) = v_new;
            end
        end
    end
    

    % -------------------------------------------------------------
    % 4. Exact Algebraic Solutions for J and h (Eq. 7 & 8)
    % -------------------------------------------------------------
    J_matrix = zeros(N_cells, N_cells);
    h_vector = zeros(N_cells, 1);
    
    % Calculate J_ij exclusively for pairs on the tree (Eq. 7)
    for k = 1:size(edges, 1)
        i = edges(k, 1);
        j = edges(k, 2);
        
        c_ij = max(C(i, j), epsilon);
        m_i  = m(i);
        m_j  = m(j);
        
        num = c_ij * (1 - m_i - m_j + c_ij);
        den = (m_i - c_ij) * (m_j - c_ij);
        
        % Force denominator > epsilon to prevent infinite weights
        den = max(den, epsilon);
        num = max(num, epsilon);
        
        % Eq 7
        J_val = log(num / den); 
        
        J_matrix(i, j) = J_val;
        J_matrix(j, i) = J_val;
    end
    
    % Calculate h_i for all neurons (Eq. 8)
    for i = 1:N_cells
        m_i = m(i);
        
        % First term: isolated bias
        term1 = log(m_i / (1 - m_i));
        
        % Second term: sum of neighbor influences
        term2_sum = 0;
        neighbors = find(tree_adj(i, :));
        
        for idx = 1:length(neighbors)
            j = neighbors(idx);
            m_j = m(j);
            c_ij = max(C(i, j), epsilon);
            
            num = (1 - m_i) * (m_i - c_ij);
            den = m_i * (1 - m_i - m_j + c_ij);
            
            den = max(den, epsilon);
            num = max(num, epsilon);
            
            term2_sum = term2_sum + log(num / den);
        end
        
        % Eq 8
        h_vector(i) = term1 + term2_sum;
    end

    % -------------------------------------------------------------
    % 5. Validate the model using MCMC sampling.
    % -------------------------------------------------------------

    beta = 1.0;
    num_samples = 10000;
    burn_in = 1000;

    [S_sim, ~, f_c] =simulate_ising_mcmc(J_matrix, h_vector, beta, events, num_samples, burn_in);

end