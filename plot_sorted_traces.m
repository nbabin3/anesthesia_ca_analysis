% plot_sorted_traces.m
function plot_sorted_traces(results, sessions)
    num_sessions = length(sessions);
    figure('Name', 'Calcium Traces (Sorted by Peak Activation Time)', 'Position', [150, 150, 1600, 1000]);
    
    for s = 1:num_sessions
        drug = sessions{s};
        
        % Set color-coding
        if strcmpi(drug, 'isoflurane') || strcmpi(drug, 'iso')
            col = [0, 114, 177]/255; % Blue
        elseif strcmpi(drug, 'keta')
            col = [0, 159, 115]/255; % Green
        elseif strcmpi(drug, 'MMF') || strcmpi(drug, 'mmf')
            col = [214, 93, 0]/255;  % Orange
        else
            col = [0.2, 0.2, 0.2];
        end
        
        % Pull the globally Z-scored traces directly from memory

        % F_aw_z = results.(drug).F_z_awake;
        % F_an_z = results.(drug).F_z_anesth;
        % F_rec_z = results.(drug).F_z_recovery;

        F_aw_z = results.(drug).highres.F_z_awake;
        F_an_z = results.(drug).highres.F_z_anesth;
        F_rec_z = results.(drug).highres.F_z_recovery;
        
        % Pull the Peak TIME sorting index
        sort_idx = results.(drug).sort_idx.peak_time;
        
        % Awake
        subplot(num_sessions, 3, (s-1)*3 + 1);
        imagesc(F_aw_z(sort_idx, :));
        colormap(gca, 'parula'); clim([-1 2]);
        cb = colorbar; cb.Label.String = 'Z-Score';
        title(sprintf('%s: Awake', upper(drug)), 'Color', col);
        if s == num_sessions; xlabel('Frames'); end
        ylabel('Neuron ID (Sorted by Peak Time)'); set(gca, 'TickDir', 'out');
        
        % Anesthesia
        subplot(num_sessions, 3, (s-1)*3 + 2);
        imagesc(F_an_z(sort_idx, :));
        colormap(gca, 'parula'); clim([-1 2]);
        cb = colorbar; cb.Label.String = 'Z-Score';
        title(sprintf('%s: Anesth', upper(drug)), 'Color', col);
        if s == num_sessions; xlabel('Frames'); end
        set(gca, 'TickDir', 'out', 'YTick', []);
        
        % Recovery
        subplot(num_sessions, 3, (s-1)*3 + 3);
        imagesc(F_rec_z(sort_idx, :));
        colormap(gca, 'parula'); clim([-1 2]);
        cb = colorbar; cb.Label.String = 'Z-Score';
        title(sprintf('%s: Recov (6h)', upper(drug)), 'Color', col);
        if s == num_sessions; xlabel('Frames'); end
        set(gca, 'TickDir', 'out', 'YTick', []);
    end
    drawnow;
end