function plot_cohort_summary(cohort)
% PLOT_COHORT_SUMMARY - Visualizes multi-mouse cohort state transitions
% (individual mouse trajectories + mean +/- SEM) and pooled C(T) sweeps.

    T = cohort.table;
    if isempty(T) || height(T) == 0, return; end

    sessions = cohort.sessions;
    states   = {'awake', 'anesth', 'recovery'};
    x_pos    = 1:3;

    % Figure 1: Core Cohort Metrics (2 x 3)
    metrics = {
        'active_frac',  'Active Fraction (N_{act}/N)';
        'rbm_fc_cov',   'RBM Connected Fit (fc_{cov})';
        'ising_fc_cov', 'Top-K PLM Ising Fit (fc_{cov})';
        'tree_dC',      'Tree Interaction Heat (\DeltaC)';
        'T_star',       'Critical Peak Temp (T*)';
        'dir_R2_gain',  'Directed Cross-Neuron R^2 Gain'
    };

    figure('Name', sprintf('Cohort State Summary (N = %d mice)', cohort.n_mice), ...
           'Color', 'w', 'Position', [80, 80, 1450, 780]);

    for k = 1:size(metrics, 1)
        mcol = metrics{k, 1};
        mlbl = metrics{k, 2};
        subplot(2, 3, k); hold on;

        h_leg = gobjects(0);
        leg_lbls = {};

        for s = 1:numel(sessions)
            drug = sessions{s};
            col  = plot_utils.drug_color(drug);
            sub_d = T(T.drug == string(drug), :);
            if isempty(sub_d), continue; end

            mice = unique(sub_d.mouse_id);
            M = nan(numel(mice), 3);
            for m = 1:numel(mice)
                for st = 1:3
                    idx = (sub_d.mouse_id == mice(m)) & (sub_d.state == string(states{st}));
                    if any(idx)
                        M(m, st) = mean(sub_d.(mcol)(idx), 'omitnan');
                    end
                end
                % Individual mouse trajectory (faint)
                plot(x_pos + (s - 2) * 0.08, M(m, :), '-o', 'Color', [col, 0.3], ...
                     'MarkerSize', 4, 'LineWidth', 0.8);
            end

            mu  = mean(M, 1, 'omitnan');
            n_v = sum(isfinite(M), 1);
            sem = std(M, 0, 1, 'omitnan') ./ sqrt(max(n_v, 1));
            h = errorbar(x_pos + (s - 2) * 0.08, mu, sem, '-o', 'Color', col, ...
                         'MarkerFaceColor', col, 'LineWidth', 2.2, 'MarkerSize', 6);
            h_leg(end + 1)    = h; %#ok<AGROW>
            leg_lbls{end + 1} = upper(drug); %#ok<AGROW>
        end

        hold off;
        set(gca, 'XTick', 1:3, 'XTickLabel', {'Awake', 'Anesth', 'Recov (6h)'}, ...
            'TickDir', 'out', 'Box', 'off', 'FontSize', 10);
        xlim([0.5, 3.5]); ylabel(mlbl); title(mlbl); grid on;
        if k == 1 && ~isempty(h_leg)
            legend(h_leg, leg_lbls, 'Location', 'best', 'Box', 'off');
        end
    end

    % Figure 2: Pooled Exact Tree C(T) Curves (Mean +/- SEM across mice)
    drugs_ct = fieldnames(cohort.pooled_CT);
    if ~isempty(drugs_ct)
        n_d = numel(drugs_ct);
        c_aw  = [0.45, 0.45, 0.45];
        c_rec = [0.55, 0.35, 0.80];

        figure('Name', sprintf('Cohort Pooled Tree C(T) (N = %d mice)', cohort.n_mice), ...
               'Color', 'w', 'Position', [100, 120, 480 * n_d, 400]);

        for s = 1:n_d
            drug = drugs_ct{s};
            col  = plot_utils.drug_color(drug);
            pd   = cohort.pooled_CT.(drug);
            cols = {c_aw, col, c_rec};
            lbls = {'Awake', upper(drug), 'Recovery (6h)'};

            subplot(1, n_d, s); hold on;
            h_lines = gobjects(0);
            used_lbls = {};
            for st = 1:3
                k = states{st};
                if ~isfield(pd, k), continue; end
                tg = pd.(k).T_grid;
                cm = pd.(k).C_mean;
                cs = pd.(k).C_sem;
                if pd.(k).n_mice > 1
                    fill([tg, fliplr(tg)], [cm + cs, fliplr(cm - cs)], cols{st}, ...
                         'FaceAlpha', 0.18, 'EdgeColor', 'none');
                end
                h_lines(end + 1)   = plot(tg, cm, '-', 'Color', cols{st}, 'LineWidth', 2.2); %#ok<AGROW>
                plot(tg, pd.(k).Ci_mean, ':', 'Color', cols{st}, 'LineWidth', 1.2);
                used_lbls{end + 1} = sprintf('%s (n=%d)', lbls{st}, pd.(k).n_mice); %#ok<AGROW>
            end
            xline(1.0, 'k--', 'LineWidth', 1.2);
            hold off;
            title(sprintf('Cohort Pooled C(T): %s', upper(drug)));
            xlabel('Temperature T = 1/\beta'); ylabel('Exact Specific Heat C(T)');
            legend(h_lines, used_lbls, 'Location', 'southeast', 'Box', 'off', 'FontSize', 9);
            grid on; set(gca, 'TickDir', 'out', 'Box', 'off', 'FontSize', 10);
        end
    end
    drawnow;
end
