function plot_firing_rates(results, sessions)
% PLOT_FIRING_RATES - Visualizes empirical firing-rate state transitions and
% empirical vs. Ising-simulated firing rates.

    sessions = plot_utils.active_sessions(results, sessions);
    if isempty(sessions), return; end
    num_sessions = numel(sessions);

    fig1 = figure('Name', 'Neural Firing Rates: State Transitions', 'Position', [100, 100, 950, 380 * num_sessions]);
    fig2 = figure('Name', 'Neural Firing Rates: Empirical vs Simulated', 'Position', [150, 150, 1400, 380 * num_sessions]);

    states = {'awake', 'anesth', 'recovery'};
    state_labels = {'AWAKE', 'ANESTHESIA', 'RECOVERY'};

    for s = 1:num_sessions
        drug = sessions{s};
        col  = plot_utils.drug_color(drug);

        r_aw  = results.(drug).rates.awake;
        r_an  = results.(drug).rates.anesth;
        r_rec = results.(drug).rates.recovery;

        max_emp = max([r_aw; r_an; r_rec], [], 'all');
        if isempty(max_emp) || ~isfinite(max_emp) || max_emp == 0, max_emp = 1; else, max_emp = max_emp * 1.1; end

        ax1 = subplot(num_sessions, 2, (s - 1) * 2 + 1, 'Parent', fig1);
        plot_utils.scatter_unity(ax1, r_aw, r_an, col, sprintf('%s: Awake vs Anesth', upper(drug)), ...
            'Awake Rate (Hz)', 'Anesthesia Rate (Hz)', [0, max_emp], 0.4, true);

        ax2 = subplot(num_sessions, 2, (s - 1) * 2 + 2, 'Parent', fig1);
        plot_utils.scatter_unity(ax2, r_aw, r_rec, col, sprintf('%s: Awake vs Recov (6h)', upper(drug)), ...
            'Awake Rate (Hz)', 'Recovery Rate (Hz)', [0, max_emp], 0.4, true);

        if isfield(results.(drug), 'ising') && isfield(results.(drug).ising, 'rates')
            emp_all = {r_aw, r_an, r_rec};
            sim_all = cellfun(@(st) results.(drug).ising.rates.(['sim_' st]), states, 'UniformOutput', false);
            max_sim = max([r_aw; r_an; r_rec; vertcat(sim_all{:})], [], 'all');
            if isempty(max_sim) || ~isfinite(max_sim) || max_sim == 0, max_sim = 1; else, max_sim = max_sim * 1.1; end

            for st = 1:3
                ax = subplot(num_sessions, 3, (s - 1) * 3 + st, 'Parent', fig2);
                plot_utils.scatter_unity(ax, emp_all{st}, sim_all{st}, col, ...
                    sprintf('%s %s', upper(drug), state_labels{st}), ...
                    'Empirical Rate (Hz)', 'Simulated Rate (Hz)', [0, max_sim], 0.5, false);
            end
        end
    end
    drawnow;
end