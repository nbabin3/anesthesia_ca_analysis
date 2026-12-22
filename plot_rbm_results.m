function plot_rbm_results(results, sessions)
% PLOT_RBM_RESULTS - Visualizes RBM latent hidden activations and visible-hidden weights.

    sessions = plot_utils.active_sessions(results, sessions);
    states = {'awake', 'anesth', 'recovery'};
    cmap = plot_utils.rwb_cmap(128);

    for s = 1:numel(sessions)
        drug = sessions{s};
        if ~isfield(results.(drug), 'rbm'), continue; end

        state_titles = {'Awake', upper(drug), 'Recovery (6h)'};
        sort_idx = results.(drug).sort_idx.network;

        figure('Name', sprintf('RBM Latent Dynamics: %s', drug), 'Position', [100, 100, 1400, 800]);
        for i = 1:3
            H_probs = results.(drug).rbm.(states{i}).H_probs;
            subplot(3, 1, i);
            imagesc(H_probs);
            colormap(gca, parula); clim([0, 1]); colorbar;
            title(sprintf('%s - Latent Hidden Unit Probabilities P(h|v)', state_titles{i}));
            ylabel('Hidden Unit ID');
            if i == 3, xlabel('Time Bins'); end
            set(gca, 'TickDir', 'out', 'Box', 'off');
        end

        figure('Name', sprintf('RBM Weights: %s', drug), 'Position', [150, 150, 1400, 400]);
        for i = 1:3
            W_sorted = results.(drug).rbm.(states{i}).W(sort_idx, :);
            max_W = max(abs(W_sorted(:)));
            if max_W == 0, max_W = 1; end

            subplot(1, 3, i);
            imagesc(W_sorted);
            colormap(gca, cmap); clim([-max_W, max_W]); colorbar;
            title(sprintf('%s Weights (W)', state_titles{i}));
            xlabel('Hidden Unit ID');
            if i == 1, ylabel('Visible Neuron ID (Sorted)'); end
            set(gca, 'TickDir', 'out', 'Box', 'off');
        end
    end
    drawnow;
end