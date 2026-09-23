% sort_network_hierarchy.m
function [Z_sorted, sort_idx] = sort_network_hierarchy(Z)
    % SORT_NETWORK_HIERARCHY - Performs agglomerative hierarchical clustering 
    % on a functional connectivity matrix to group coactive neurons.
    %
    % Inputs:
    %   Z        : Fisher Z-transformed coactivity matrix (N x N)
    % Outputs:
    %   Z_sorted : The reorganized matrix
    %   sort_idx : The sorting indices used to reorder the neurons

    % 1. Clean the matrix to prevent math errors during distance calculation
    Z_clean = Z;
    Z_clean(isnan(Z_clean)) = 0;
    Z_clean(isinf(Z_clean)) = 0;
    
    % 2. Calculate pairwise distances (treating each neuron's connectivity profile as a vector)
    dist_vector = pdist(Z_clean, 'euclidean');
    
    % 3. Create the hierarchical tree using Ward's linkage (minimizes inner-cluster variance)
    tree = linkage(dist_vector, 'ward');
    
    % 4. Extract the optimal leaf ordering (the sorting index)
    % We use dendrogram with 0 leaves (no truncation) on an invisible figure 
    % to extract the layout extremely fast without hijacking the screen.
    f = figure('Visible', 'off');
    [~, ~, sort_idx] = dendrogram(tree, 0);
    close(f);
    
    % Ensure sort_idx is a row vector
    sort_idx = sort_idx(:)';
    
    % 5. Apply the sorting to generate the sorted matrix output
    Z_sorted = Z(sort_idx, sort_idx);
end