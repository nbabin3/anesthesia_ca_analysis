function plot_activity_heatmaps(results, sessions, mode)
% PLOT_ACTIVITY_HEATMAPS - Renders sorted z-scored calcium trace heatmaps
% and/or binary spike rasters across Awake, Anesthesia, and Recovery states.
%   mode : 'both' (default) | 'traces' | 'rasters'

    if nargin < 3 || isempty(mode), mode = 'both'; end
    sessions = plot_utils.active_sessions(results, sessions);
    if isempty(sessions), return; end

    states = {'awake', 'anesth', 'recovery'};
    state_titles = {'Awake', 'Anesthesia', 'Recovery (6h)'};
    num_sessions = numel(sessions);

    if ismember(lower(mode), {'traces', 'both'})
        figure('Name', 'Calcium Traces (Sorted by Peak Time)', 'Position', [100, 100, 1500, 350 * num_sessions]);
        for s = 1:num_sessions
            drug = sessions{s};
            col = plot_utils.drug_color(drug);
            sort_idx = results.(drug).sort_idx.peak_time;

            for st = 1:3
                F_z = results.(drug).highres.(['F_z_' states{st}]);
                subplot(num_sessions, 3, (s - 1) * 3 + st);
                imagesc(F_z(sort_idx, :));
                colormap(gca, 'parula'); clim([-1 2]);
                cb = colorbar; cb.Label.String = 'Z-Score';
                title(sprintf('%s: %s', upper(drug), state_titles{st}), 'Color', col);
                if s == num_sessions, xlabel('Frames'); end
                if st == 1
                    ylabel('Neuron ID (Sorted)'); set(gca, 'TickDir', 'out');
                else
                    set(gca, 'TickDir', 'out', 'YTick', []);
                end
            end
        end
        drawnow;
    end

    if ismember(lower(mode), {'rasters', 'both'})
        figure('Name', 'Neural Event Rasters: State Transitions', 'Position', [50, 50, 1500, 350 * num_sessions]);
        for s = 1:num_sessions
            drug = sessions{s};
            col = plot_utils.drug_color(drug);
            raster_cmap = [0.05, 0.05, 0.05; col];
            sort_idx = results.(drug).sort_idx.peak_time;

            for st = 1:3
                ev = results.(drug).events.(states{st});
                subplot(num_sessions, 3, (s - 1) * 3 + st);
                imagesc(ev(sort_idx, :));
                colormap(gca, raster_cmap); clim([0 1]);
                title(sprintf('%s: %s', upper(drug), state_titles{st}), 'Color', col);
                if s == num_sessions, xlabel('Time Bins'); end
                if st == 1
                    ylabel(sprintf('%s\nNeuron ID', upper(drug)), 'FontWeight', 'bold', 'Color', col);
                    set(gca, 'TickDir', 'out');
                else
                    set(gca, 'TickDir', 'out', 'YTick', []);
                end
            end
        end
        drawnow;
    end
end
