function plot_thermodynamics(results, sessions)
% PLOT_THERMODYNAMICS - Renders Energy PDFs and Specific Heat bar charts.

    sessions = plot_utils.active_sessions(results, sessions);
    sessions = sessions(cellfun(@(d) isfield(results.(d), 'thermo'), sessions));
    if isempty(sessions), return; end

    num_sessions = numel(sessions);
    c_aw  = [0.5, 0.5, 0.5];
    c_rec = [0.6, 0.4, 0.8];

    % Figure 1: Energy Landscapes
    figure('Name', 'Thermodynamic Energy Landscapes', 'Color', 'w', 'Position', [100, 100, 480 * num_sessions, 400]);
    for s = 1:num_sessions
        drug = sessions{s};
        th   = results.(drug).thermo;

        subplot(1, num_sessions, s);
        hold on;
        bar(th.awake.bins,    th.awake.pdf_E,    1, 'FaceColor', c_aw, 'FaceAlpha', 0.4, 'EdgeColor', 'none');
        bar(th.anesth.bins,   th.anesth.pdf_E,   1, 'FaceColor', plot_utils.drug_color(drug), 'FaceAlpha', 0.5, 'EdgeColor', 'none');
        bar(th.recovery.bins, th.recovery.pdf_E, 1, 'FaceColor', c_rec, 'FaceAlpha', 0.4, 'EdgeColor', 'none');
        hold off;

        title(sprintf('Energy Landscape: %s', upper(drug)));
        xlabel('Network Energy State (E)'); ylabel('Probability Density');
        legend({'Awake', upper(drug), 'Recovery (6h)'}, 'Location', 'northwest', 'Box', 'off');
        set(gca, 'TickDir', 'out', 'Box', 'off', 'FontSize', 11);
    end

    % Figure 2: Specific Heat Capacity
    figure('Name', 'Specific Heat Capacity', 'Color', 'w', 'Position', [150, 150, 800, 500]);
    C_matrix = zeros(num_sessions, 3);
    drug_labels = upper(sessions);
    for s = 1:num_sessions
        th = results.(sessions{s}).thermo;
        C_matrix(s, :) = [th.awake.C, th.anesth.C, th.recovery.C];
    end

    if num_sessions == 1
        C_matrix = [C_matrix; 0, 0, 0];
    end

    b = bar(C_matrix, 'grouped', 'EdgeColor', 'none');
    b(1).FaceColor = c_aw;
    b(2).FaceColor = [0.2, 0.6, 0.8];
    b(3).FaceColor = c_rec;

    if num_sessions == 1, xlim([0.5, 1.5]); end
    set(gca, 'XTick', 1:num_sessions, 'XTickLabel', drug_labels, 'TickDir', 'out', 'Box', 'off', 'FontSize', 12);
    ylabel('Specific Heat (C = \beta^2 Var(E) / N)');
    title('Thermodynamic Phase Transitions via Specific Heat');
    legend({'Awake', 'Anesthesia', 'Recovery'}, 'Location', 'northeast', 'Box', 'off');
end