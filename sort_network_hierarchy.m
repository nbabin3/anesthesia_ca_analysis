function [Z_sorted, sort_idx] = sort_network_hierarchy(Z)
% SORT_NETWORK_HIERARCHY - Ward hierarchical clustering leaf ordering on a connectivity matrix.

    Z_clean = Z;
    Z_clean(~isfinite(Z_clean)) = 0;

    tree = linkage(pdist(Z_clean, 'euclidean'), 'ward');

    f = figure('Visible', 'off');
    cleanup = onCleanup(@() close(f));
    [~, ~, sort_idx] = dendrogram(tree, 0);

    sort_idx = sort_idx(:)';
    Z_sorted = Z(sort_idx, sort_idx);
end