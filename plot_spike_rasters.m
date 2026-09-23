% plot_spike_rasters.m
function plot_spike_rasters(results, sessions)
    % PLOT_SPIKE_RASTERS - Visualizes binary calcium transient events as 
    % high-density raster plots across states. Data pulled directly from results.
    
    figure('Name', 'Neural Event Rasters: State Transitions', 'Position', [50, 50, 1600, 1000]);
    num_sessions = length(sessions);
    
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
        
        % 1. Create a custom binary colormap [Background = Dark Gray, Spike = Drug Color]
        raster_cmap = [0.05, 0.05, 0.05; col];
        
        % 2. Extract pre-calculated binary event matrices
        ev_aw  = results.(drug).events.awake;
        ev_an  = results.(drug).events.anesth;
        ev_rec = results.(drug).events.recovery;

        % ev_aw = results.(drug).highres.events_awake;
        % ev_an  = results.(drug).highres.events_anesth;
        % ev_rec = results.(drug).highres.events_recovery;
        
        % 3. Pull Master Activity Sorting Index
        sort_idx = results.(drug).sort_idx.peak_time;
        
        %% COLUMN 1: Awake Raster
        subplot(num_sessions, 3, (s-1)*3 + 1);
        imagesc(ev_aw(sort_idx, :));
        colormap(gca, raster_cmap); clim([0 1]);
        
        title(sprintf('%s Day: Awake', upper(drug)), 'Color', col);
        ylabel(sprintf('%s\nNeuron ID (Sorted)', upper(drug)), 'FontWeight', 'bold', 'Color', col);
        if s == num_sessions; xlabel('Frames'); end
        set(gca, 'TickDir', 'out');
        
        %% COLUMN 2: Anesthesia Raster
        subplot(num_sessions, 3, (s-1)*3 + 2);
        imagesc(ev_an(sort_idx, :));
        colormap(gca, raster_cmap); clim([0 1]);
        
        title(sprintf('%s Day: Anesthesia', upper(drug)), 'Color', col);
        if s == num_sessions; xlabel('Frames'); end
        set(gca, 'TickDir', 'out', 'YTick', []);
        
        %% COLUMN 3: Recovery Raster
        subplot(num_sessions, 3, (s-1)*3 + 3);
        imagesc(ev_rec(sort_idx, :));
        colormap(gca, raster_cmap); clim([0 1]);
        
        title(sprintf('%s Day: Recovery (6h)', upper(drug)), 'Color', col);
        if s == num_sessions; xlabel('Frames'); end
        set(gca, 'TickDir', 'out', 'YTick', []);
    end
    
    drawnow;
end