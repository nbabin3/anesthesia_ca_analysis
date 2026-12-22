function plot_within_day_hierarchy(results, sessions, matrix_type)
% PLOT_WITHIN_DAY_HIERARCHY - Plots hierarchically sorted connectivity matrices
% across Awake, Anesthesia, and Recovery states.
%   matrix_type : 'ising' (default) | 'coactivity' | 'ddc' | 'tree'

    if nargin < 3 || isempty(matrix_type), matrix_type = 'ising'; end
    sessions = plot_utils.active_sessions(results, sessions);
    if isempty(sessions), return; end

    states = {'awake', 'anesth', 'recovery'};
    state_titles = {'Awake', 'Anesth', 'Recov (6h)'};
    num_sessions = numel(sessions);
    cmap = plot_utils.rwb_cmap(256);

    switch lower(matrix_type)
        case 'ising'
            cb_label = 'Ising J'; clim_range = [-0.1, 0.1];
        case 'coactivity'
            cb_label = 'Fisher Z'; clim_range = [-1, 1];
        case 'ddc'
            cb_label = 'DDC W'; clim_range = [-1, 1];
        case 'tree'
            cb_label = 'Tree Ising J'; clim_range = [-2, 2];
        otherwise
            error('Unknown matrix_type "%s".', matrix_type);
    end

    figure('Name', sprintf('Network Connectivity (%s, Hierarchical)', matrix_type), ...
           'Position', [100, 100, 1500, 380 * num_sessions]);

    for s = 1:num_sessions
        drug = sessions{s};
        col  = plot_utils.drug_color(drug);
        sort_idx = results.(drug).sort_idx.network;

        for st = 1:3
            state = states{st};
            switch lower(matrix_type)
                case 'ising',      M = results.(drug).ising.(state).J;
                case 'coactivity', M = results.(drug).(['Z_' state]);
                case 'ddc',        M = results.(drug).ddc.(state).W;
                case 'tree',       M = results.(drug).ising_tree.(state).J;
            end

            subplot(num_sessions, 3, (s - 1) * 3 + st);
            imagesc(M(sort_idx, sort_idx));
            colormap(gca, cmap); clim(clim_range);
            cb = colorbar; cb.Label.String = cb_label;
            title(sprintf('%s: %s', upper(drug), state_titles{st}), 'Color', col);
            axis square; set(gca, 'XTick', [], 'YTick', []);
        end
    end
    drawnow;
end