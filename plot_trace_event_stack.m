% plot_trace_event_stack.m
function plot_trace_event_stack(traces, events, sort_idx)
    % PLOT_TRACE_EVENT_STACK - Visualizes continuous calcium traces stacked 
    % vertically, with detected binary events marked as red dots at the peaks.
    %
    % Inputs:
    %   traces   : Continuous calcium trace matrix (N_cells x N_timepoints)
    %   events   : Binary/Count event matrix (N_cells x N_timepoints)
    %   sort_idx : (Optional) Array of indices for sorting the neurons
    
    if nargin < 3 || isempty(sort_idx)
        sort_idx = 1:size(traces, 1);
    end

    % 1. Sort the matrices
    traces = traces(sort_idx, :);
    events = events(sort_idx, :);

    [N_cells, N_timepoints] = size(traces);

    % 2. Calculate Dynamic Spacing
    % Gind the 95th percentile of the peak-to-peak amplitudes across all cells.
    % This guarantees that large transients don't bleed into the trace above them.
    trace_max = max(traces, [], 2);
    trace_min = min(traces, [], 2);
    amplitudes = trace_max - trace_min;
    
    spacing = prctile(amplitudes, 95) * 0.8; % 0.8 allows for a tight, aesthetic stack
    if spacing == 0 || isnan(spacing)
        spacing = 1; % Fallback
    end

    % 3. Setup the Figure
    figure('Name', 'Stacked Traces with Events', 'Position', [150, 150, 1400, 800], 'Color', 'w');
    hold on;

    % Y-offsets decrease so that Trace 1 is rendered at the top of the graph
    y_offsets = (N_cells:-1:1) * spacing;

    fprintf('Rendering %d stacked traces...\n', N_cells);

    % 4. Render Loop
    for i = 1:N_cells
        % Offset the entire continuous trace
        current_trace = traces(i, :) + y_offsets(i);

        % Plot the black continuous trace
        plot(1:N_timepoints, current_trace, 'k-', 'LineWidth', 0.5);

        % Find the exact time bins where an event occurred
        event_locs = find(events(i, :) > 0);

        if ~isempty(event_locs)
            % Overlay red dots exactly at the amplitude of the trace at that time bin
            plot(event_locs, current_trace(event_locs), 'r.', 'MarkerSize', 12);
        end
    end

    hold off;
    
    % 5. Formatting
    axis tight;
    set(gca, 'YTick', [], 'TickDir', 'out'); % Hide the arbitrary Y-axis numbers
    
    % Adjust Y-limits to add a little padding at the top and bottom
    ylim([min(y_offsets) - spacing, max(y_offsets) + spacing*2]);
    
    xlabel('Time Bins');
    ylabel(sprintf('Neuron ID (N = %d, Sorted Top to Bottom)', N_cells));
    title('Neural Traces with Detected Events Marked at Peaks');
    box off;
end