function plot_signal_skewness(results, sessions)
% PLOT_SIGNAL_SKEWNESS - Visualizes signal skewness across state transitions
% and cross-day awake baselines.

    sessions = plot_utils.active_sessions(results, sessions);
    if isempty(sessions), return; end
    num_sessions = numel(sessions);
    n_cols = num_sessions + 1;

    all_skew = cell2mat(cellfun(@(d) [results.(d).metrics.awake_skew; results.(d).metrics.anesth_skew; ...
        results.(d).metrics.rec_skew], sessions(:), 'UniformOutput', false));
    lims = [min(all_skew) - 0.5, max(all_skew) + 0.5];

    figure('Name', 'Signal Skewness Analysis', 'Position', [100, 100, 380 * n_cols, 760]);

    aw_data = [];
    aw_groups = [];
    day_labels = cell(1, num_sessions);

    for s = 1:num_sessions
        drug = sessions{s};
        col  = plot_utils.drug_color(drug);
        m    = results.(drug).metrics;

        subplot(2, n_cols, s);
        boxplot([m.awake_skew, m.anesth_skew, m.rec_skew], 'Labels', {'Awake', 'Anesth', 'Recov'});
        title(sprintf('%s Skewness', upper(drug)), 'Color', col);
        ylabel('Signal Skewness'); ylim(lims); xlim([0.5, 3.5]);

        aw_data   = [aw_data; m.awake_skew(:)]; %#ok<AGROW>
        aw_groups = [aw_groups; s * ones(numel(m.awake_skew), 1)]; %#ok<AGROW>
        day_labels{s} = [upper(drug) '-Day'];

        ax = subplot(2, n_cols, n_cols + s);
        plot_utils.scatter_unity(ax, m.awake_skew, m.anesth_skew, col, ...
            sprintf('%s: Awake vs Anesth', upper(drug)), 'Awake Skewness', 'Anesthesia Skewness', lims, 0.2, false);
    end

    subplot(2, n_cols, n_cols);
    boxplot(aw_data, aw_groups, 'Labels', day_labels);
    title('Awake Baselines Across Days', 'Color', 'k', 'FontWeight', 'bold');
    ylabel('Signal Skewness'); ylim(lims); xlim([0.5, num_sessions + 0.5]);
    drawnow;
end