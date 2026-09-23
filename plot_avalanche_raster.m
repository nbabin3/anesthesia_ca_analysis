% plot_avalanche_raster.m
function plot_avalanche_raster(events, frames)
    % PLOT_AVALANCHE_RASTER - Plots a neural spike raster with shaded 
    % regions indicating the exact bounds of detected avalanches.
    %
    % Inputs:
    %   events : Binary spike matrix (N_cells x N_frames)
    %   frames : Avalanche bounds matrix (K_avalanches x 2) [start, end]

    [N_cells, N_frames] = size(events);

    figure('Name', 'Avalanche Raster', 'Color', 'w', 'Position', [150, 150, 1400, 600]);
    hold on;

    % 1. Draw the Avalanches (Shaded Background)
    % We draw these first so the spikes render cleanly on top of them
    if ~isempty(frames)
        for i = 1:size(frames, 1)
            % Pad by 0.5 so single-frame avalanches are visible rectangles
            x_start = frames(i, 1) - 0.5;
            x_end   = frames(i, 2) + 0.5;
            y_bottom = 0;
            y_top    = N_cells + 1;
            
            % Draw a translucent blue patch
            patch([x_start, x_end, x_end, x_start], ...
                  [y_bottom, y_bottom, y_top, y_top], ...
                  [0.85 0.9 0.95], 'EdgeColor', 'none', 'FaceAlpha', 0.6);
        end
    end

    % 2. Draw the Spikes
    % find() efficiently grabs the row (Neuron ID) and col (Time Frame) of every 1
    [row, col] = find(events > 0);
    plot(col, row, 'k.', 'MarkerSize', 4);

    % 3. Formatting
    axis tight;
    xlim([1, N_frames]);
    ylim([0.5, N_cells + 0.5]);
    
    xlabel('Time (Frames)');
    ylabel('Neuron ID');
    title(sprintf('Network Activity Raster with %d Detected Avalanches', size(frames, 1)));
    
    set(gca, 'TickDir', 'out', 'Box', 'off');
    hold off;
end