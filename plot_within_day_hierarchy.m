% plot_within_day_hierarchy.m
function plot_within_day_hierarchy(results, sessions)
    num_sessions = length(sessions);
    figure('Name', 'Network Coactivity (Hierarchical)', 'Position', [100, 100, 1600, 1000]);
    
    % 1. Create Custom Red-White-Blue Diverging Colormap
    % Blue = Negative Correlation (-1), White = Zero (0), Red = Positive Correlation (+1)
    num_c = 256;
    blue_to_white = [linspace(0, 1, num_c/2)', linspace(0, 1, num_c/2)', linspace(1, 1, num_c/2)'];
    white_to_red  = [linspace(1, 1, num_c/2)', linspace(1, 0, num_c/2)', linspace(1, 0, num_c/2)'];
    rwb_cmap = [blue_to_white; white_to_red];
    
    % 2. Set symmetrical color limits so White is strictly fixed at 0
    clim_range = [-.1, .1]; 
    % clim_range = [-15, 15]; 
    
    for s = 1:num_sessions
        drug = sessions{s};
        
        if strcmpi(drug, 'isoflurane') || strcmpi(drug, 'iso')
            col = [0, 114, 177]/255; % Blue
        elseif strcmpi(drug, 'keta')
            col = [0, 159, 115]/255; % Green
        elseif strcmpi(drug, 'MMF') || strcmpi(drug, 'mmf')
            col = [214, 93, 0]/255;  % Orange
        else
            col = [0.2, 0.2, 0.2];
        end
        
        % Pull matrices and the locked sorting index directly from results
        % Z_aw = results.(drug).Z_awake;
        % Z_an = results.(drug).Z_anesth;
        % Z_rec = results.(drug).Z_recovery;

        Z_aw = results.(drug).ising.awake.J;
        Z_an = results.(drug).ising.anesth.J;
        Z_rec = results.(drug).ising.recovery.J;

        % Z_aw = results.(drug).ddc.awake.W;
        % Z_an = results.(drug).ddc.anesth.W;
        % Z_rec = results.(drug).ddc.recovery.W;

        sort_idx = results.(drug).sort_idx.network;
        
        % Awake
        subplot(num_sessions, 3, (s-1)*3 + 1);
        imagesc(Z_aw(sort_idx, sort_idx));
        colormap(gca, rwb_cmap); clim(clim_range);
        cb = colorbar; cb.Label.String = 'Ising J';
        title(sprintf('%s: Awake', upper(drug)), 'Color', col);
        axis square; set(gca, 'XTick', [], 'YTick', []);
        
        % Anesthesia
        subplot(num_sessions, 3, (s-1)*3 + 2);
        imagesc(Z_an(sort_idx, sort_idx));
        colormap(gca, rwb_cmap); clim(clim_range);
        cb = colorbar; cb.Label.String = 'Ising J';
        title(sprintf('%s: Anesth', upper(drug)), 'Color', col);
        axis square; set(gca, 'XTick', [], 'YTick', []);
        
        % Recovery
        subplot(num_sessions, 3, (s-1)*3 + 3);
        imagesc(Z_rec(sort_idx, sort_idx));
        colormap(gca, rwb_cmap); clim(clim_range);
        cb = colorbar; cb.Label.String = 'Ising J';
        title(sprintf('%s: Recov (6h)', upper(drug)), 'Color', col);
        axis square; set(gca, 'XTick', [], 'YTick', []);
    end
    drawnow;
end