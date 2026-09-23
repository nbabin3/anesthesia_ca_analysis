% plot_rbm_results.m
function plot_rbm_results(results, sessions)
    for s = 1:length(sessions)
        drug = sessions{s};
        if ~isfield(results, drug) || ~isfield(results.(drug), 'rbm'); continue; end
        
        states = {'awake', 'anesth', 'recovery'};
        state_titles = {'Awake', upper(drug), 'Recovery (6h)'};
        
        % -------------------------------------------------------------
        % PLOT 1: Hidden Unit Activation Dynamics (Latent Trajectories)
        % -------------------------------------------------------------
        fig1 = figure('Name', sprintf('RBM Latent Dynamics: %s', drug), 'Position', [100, 100, 1400, 800]);
        
        for i = 1:3
            st = states{i};
            H_probs = results.(drug).rbm.(st).H_probs;
            
            subplot(3, 1, i);
            imagesc(H_probs);
            colormap(gca, parula);
            clim([0.48, 0.52]); % Probabilities bounded 0 to 1
            colorbar;
            
            title(sprintf('%s - Latent Hidden Unit Probabilities P(h|v)', state_titles{i}));
            ylabel('Hidden Unit ID');
            if i == 3; xlabel('Time (Frames)'); end
            set(gca, 'TickDir', 'out', 'Box', 'off');
        end
        
        % -------------------------------------------------------------
        % PLOT 2: Weight Matrix (Visible-to-Hidden Coupling)
        % -------------------------------------------------------------
        fig2 = figure('Name', sprintf('RBM Weights: %s', drug), 'Position', [150, 150, 1400, 400]);
        
        for i = 1:3
            st = states{i};
            W = results.(drug).rbm.(st).W;
            
            % Sort neurons based on previously calculated hierarchy for cleaner visualization
            sort_idx = results.(drug).sort_idx.network;
            W_sorted = W(sort_idx, :);
            
            subplot(1, 3, i);
            % Use a diverging colormap (red/blue) centered on 0 for weights
            imagesc(W_sorted);
            colormap(gca, redbluecmap()); 
            
            % Center the color axis on 0 to distinguish excitatory/inhibitory weights
            max_W = max(abs(W_sorted(:)));
            clim([-max_W, max_W]);
            
            title(sprintf('%s Weights (W)', state_titles{i}));
            xlabel('Hidden Unit ID');
            if i == 1; ylabel('Visible Neuron ID (Sorted)'); end
            
            colorbar;
            set(gca, 'TickDir', 'out', 'Box', 'off');
        end
    end
end

% Helper function for diverging colormap
function cmap = redbluecmap()
    m = 64;
    r = (0:m-1)'/max(m-1,1);
    g = r;
    r = [r; ones(m,1)];
    g = [g; flipud(g)];
    b = flipud(r);
    cmap = [r g b];
end