function plot_avalanches(arg1, arg2)
% PLOT_AVALANCHES - Visualizes neuronal avalanches.
%
% Usage:
%   plot_avalanches(results, sessions)  -> Log-log size vs. duration scaling + weighted chi, DCC, sigma
%   plot_avalanches(events, frames)     -> Spike raster with shaded avalanche bounds

    if isstruct(arg1)
        plot_scaling(arg1, arg2);
    else
        plot_raster(arg1, arg2);
    end
end

function plot_scaling(results, sessions)
    sessions = plot_utils.active_sessions(results, sessions);
    if isempty(sessions), return; end

    num_sessions = numel(sessions);
    states = {'awake', 'anesth', 'recovery'};
    state_titles = {'Awake', 'Anesthesia', 'Recovery (6h)'};

    figure('Name', 'Avalanche Scaling (Size vs. Duration)', 'Position', [100, 100, 1400, 380 * num_sessions]);

    for s = 1:num_sessions
        drug = sessions{s};
        col  = plot_utils.drug_color(drug);

        for st = 1:3
            av = results.(drug).avalanches.(states{st});
            subplot(num_sessions, 3, (s - 1) * 3 + st);

            if isempty(av.sizes) || isempty(av.durations) || numel(unique(av.durations)) < 2
                title(sprintf('%s: %s (Insufficient Avalanches)', upper(drug), state_titles{st}), 'Color', col);
                continue;
            end

            scatter(av.durations, av.sizes, 15, col, 'filled', 'MarkerFaceAlpha', 0.2);
            hold on;

            if isfield(av, 'stats') && ~isempty(av.stats.unique_L) && ~isempty(av.stats.fit_poly)
                unique_L = av.stats.unique_L;
                mean_S   = av.stats.mean_S;
                p        = av.stats.fit_poly;
                chi      = av.stats.chi;
                dcc_val  = av.stats.DCC;
                sig_val  = av.stats.branching_sigma;
            else
                [unique_L, ~, grp] = unique(av.durations);
                mean_S  = accumarray(grp(:), av.sizes(:), [], @mean)';
                p       = polyfit(log10(unique_L), log10(mean_S), 1);
                chi     = p(1);
                dcc_val = NaN;
                sig_val = NaN;
            end

            plot(unique_L, mean_S, 'ko', 'MarkerSize', 5, 'MarkerFaceColor', 'k');
            fit_L = linspace(min(unique_L), max(unique_L), 100);
            plot(fit_L, 10.^polyval(p, log10(fit_L)), 'k-', 'LineWidth', 2);
            hold off;

            set(gca, 'XScale', 'log', 'YScale', 'log');
            title(sprintf('%s: %s (n=%d)', upper(drug), state_titles{st}, numel(av.sizes)), 'Color', col);
            xlabel('Duration L (bins)'); ylabel('Size S (spikes)');

            fit_lbl = sprintf('\\chi=%.2f | DCC=%.2f | \\sigma=%.2f', chi, dcc_val, sig_val);
            legend('Raw Avalanches', '<S> per L', fit_lbl, 'Location', 'northwest', 'Box', 'off');
            grid on; axis square;
        end
    end
    drawnow;
end

function plot_raster(events, frames)
    [N_cells, N_frames] = size(events);
    figure('Name', 'Avalanche Raster', 'Color', 'w', 'Position', [150, 150, 1400, 600]);
    hold on;

    if ~isempty(frames)
        x_verts = [frames(:, 1) - 0.5, frames(:, 2) + 0.5, frames(:, 2) + 0.5, frames(:, 1) - 0.5]';
        y_verts = repmat([0; 0; N_cells + 1; N_cells + 1], 1, size(frames, 1));
        patch(x_verts, y_verts, [0.85 0.9 0.95], 'EdgeColor', 'none', 'FaceAlpha', 0.6);
    end

    [row, col] = find(events > 0);
    plot(col, row, 'k.', 'MarkerSize', 4);
    hold off;

    xlim([1, N_frames]); ylim([0.5, N_cells + 0.5]);
    xlabel('Time (Bins)'); ylabel('Neuron ID');
    title(sprintf('Network Activity Raster with %d Detected Avalanches', size(frames, 1)));
    set(gca, 'TickDir', 'out', 'Box', 'off');
end
