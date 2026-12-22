function plot_trace_event_stack(traces, events, sort_idx)
% PLOT_TRACE_EVENT_STACK - Plots vertically stacked calcium traces with
% detected events overlaid as red markers (vectorized single-call rendering).

    if nargin < 3 || isempty(sort_idx)
        sort_idx = 1:size(traces, 1);
    end

    traces = traces(sort_idx, :);
    events = events(sort_idx, :);
    [N_cells, N_timepoints] = size(traces);

    amplitudes = max(traces, [], 2) - min(traces, [], 2);
    spacing = prctile(amplitudes, 95) * 0.8;
    if ~isfinite(spacing) || spacing == 0, spacing = 1; end

    y_offsets = (N_cells:-1:1)' * spacing;
    offset_traces = traces + y_offsets;

    % Vectorize all traces into one NaN-separated line object for fast rendering
    X_line = [repmat(1:N_timepoints, N_cells, 1), nan(N_cells, 1)]';
    Y_line = [offset_traces, nan(N_cells, 1)]';

    [ev_rows, ev_cols] = find(events > 0);
    ev_y = offset_traces(sub2ind([N_cells, N_timepoints], ev_rows, ev_cols));

    figure('Name', 'Stacked Traces with Events', 'Position', [150, 150, 1400, 800], 'Color', 'w');
    hold on;
    plot(X_line(:), Y_line(:), 'k-', 'LineWidth', 0.5);
    if ~isempty(ev_cols)
        plot(ev_cols, ev_y, 'r.', 'MarkerSize', 10);
    end
    hold off;

    axis tight;
    ylim([min(y_offsets) - spacing, max(y_offsets) + 2 * spacing]);
    set(gca, 'YTick', [], 'TickDir', 'out', 'Box', 'off');
    xlabel('Time Bins');
    ylabel(sprintf('Neuron ID (N = %d, Sorted Top to Bottom)', N_cells));
    title('Neural Traces with Detected Events Marked at Peaks');
end