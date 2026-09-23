function [idx_ref, idx_target] = align_rois_across_sessions(stat_ref, stat_target, dist_threshold)
    % 1. Extract and convert to double matrix to avoid py.list issues
    % stat_ref.med is a py.ndarray (or py.list), so we cast to double()
    med_ref = arrayfun(@(x) double(x.med), stat_ref, 'UniformOutput', false);
    med_ref = vertcat(med_ref{:});
    
    med_target = arrayfun(@(x) double(x.med), stat_target, 'UniformOutput', false);
    med_target = vertcat(med_target{:});

    % Ensure centroids are Nx2 (Suite2p usually stores as [y, x])
    % If they come in as 2xN, transpose them
    if size(med_ref, 2) ~= 2 && size(med_ref, 1) == 2
        med_ref = med_ref';
    end
    if size(med_target, 2) ~= 2 && size(med_target, 1) == 2
        med_target = med_target';
    end
    
    % 2. Compute Euclidean distance matrix (N_ref x N_target)
    dist_mat = pdist2(med_ref, med_target);
    
    % 3. Find nearest neighbor
    [min_dist, idx_target] = min(dist_mat, [], 2);
    
    % 4. Threshold
    valid_matches = min_dist < dist_threshold;
    
    idx_ref = find(valid_matches);
    idx_target = idx_target(valid_matches);
    
    fprintf('Aligned %d neurons across sessions.\n', length(idx_ref));
end