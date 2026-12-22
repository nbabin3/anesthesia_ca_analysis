function plot_thermodynamics(results, sessions)
% PLOT_THERMODYNAMICS - Renders Energy PDFs, Specific Heat bar charts, and
% (when available) exact Tree-Ising C(T) sweeps with independent Schottky nulls.

    sessions = plot_utils.active_sessions(results, sessions);
    has_thermo = sessions(cellfun(@(d) isfield(results.(d), 'thermo'), sessions));
    has_tree   = sessions(cellfun(@(d) isfield(results.(d), 'thermo_tree'), sessions));

    c_aw  = [0.5, 0.5, 0.5];
    c_rec = [0.6, 0.4, 0.8];

    % Figure 1 & 2: Empirical Energy Landscapes + Specific Heat Bars
    if ~isempty(has_thermo)
        num_s = numel(has_thermo);
        figure('Name', 'Thermodynamic Energy Landscapes', 'Color', 'w', 'Position', [100, 100, 480 * num_s, 400]);
        for s = 1:num_s
            drug = has_thermo{s};
            th   = results.(drug).thermo;

            subplot(1, num_s, s);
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

        figure('Name', 'Specific Heat Capacity', 'Color', 'w', 'Position', [150, 150, 800, 500]);
        C_matrix = zeros(num_s, 3);
        for s = 1:num_s
            th = results.(has_thermo{s}).thermo;
            C_matrix(s, :) = [th.awake.C, th.anesth.C, th.recovery.C];
        end
        if num_s == 1, C_matrix = [C_matrix; 0, 0, 0]; end

        b = bar(C_matrix, 'grouped', 'EdgeColor', 'none');
        b(1).FaceColor = c_aw;
        b(2).FaceColor = [0.2, 0.6, 0.8];
        b(3).FaceColor = c_rec;
        if num_s == 1, xlim([0.5, 1.5]); end

        set(gca, 'XTick', 1:num_s, 'XTickLabel', upper(has_thermo), 'TickDir', 'out', 'Box', 'off', 'FontSize', 12);
        ylabel('Specific Heat (C = \beta^2 Var(E) / N)');
        title('Thermodynamic Specific Heat (Sparse PLM Ising)');
        legend({'Awake', 'Anesthesia', 'Recovery'}, 'Location', 'northeast', 'Box', 'off');
    end

    % Figure 3: Exact Tree-Ising C(T) vs Independent Schottky Null C_indep(T)
    if ~isempty(has_tree)
        num_t = numel(has_tree);
        figure('Name', 'Exact Specific Heat Temperature Sweep C(T)', 'Color', 'w', 'Position', [120, 120, 480 * num_t, 420]);
        for s = 1:num_t
            drug = has_tree{s};
            tt   = results.(drug).thermo_tree;
            col  = plot_utils.drug_color(drug);

            subplot(1, num_t, s);
            hold on;
            h1 = plot(tt.awake.T_grid,    tt.awake.C_curve,    '-', 'Color', c_aw,  'LineWidth', 2);
            h2 = plot(tt.anesth.T_grid,   tt.anesth.C_curve,   '-', 'Color', col,   'LineWidth', 2.2);
            h3 = plot(tt.recovery.T_grid, tt.recovery.C_curve, '-', 'Color', c_rec, 'LineWidth', 2);

            % Dashed independent-null Schottky curves for direct collective-excess comparison
            if isfield(tt.awake, 'C_indep_curve') && ~isempty(tt.awake.C_indep_curve)
                plot(tt.awake.T_grid,    tt.awake.C_indep_curve,    ':', 'Color', c_aw,  'LineWidth', 1.2);
                plot(tt.anesth.T_grid,   tt.anesth.C_indep_curve,   ':', 'Color', col,   'LineWidth', 1.2);
                plot(tt.recovery.T_grid, tt.recovery.C_indep_curve, ':', 'Color', c_rec, 'LineWidth', 1.2);
            end
            h4 = xline(1.0, 'k--', 'LineWidth', 1.2);
            hold off;

            title(sprintf('Exact Tree C(T) vs Indep (dotted): %s', upper(drug)));
            xlabel('Temperature T = 1/\beta'); ylabel('Exact Specific Heat C(T)');
            legend([h1, h2, h3, h4], ...
                {fmt_tstar('Awake', tt.awake), ...
                 fmt_tstar(upper(drug), tt.anesth), ...
                 fmt_tstar('Recov', tt.recovery), ...
                 'Operating T=1'}, ...
                'Location', 'southeast', 'Box', 'off', 'FontSize', 8);
            grid on; set(gca, 'TickDir', 'out', 'Box', 'off', 'FontSize', 10);
        end
    end
    drawnow;
end

function lbl = fmt_tstar(prefix, st)
    if isfield(st, 'T_star_excess') && isfinite(st.T_star_excess)
        lbl = sprintf('%s (T*=%.2f, T*_{ex}=%.2f)', prefix, st.T_star, st.T_star_excess);
    else
        lbl = sprintf('%s (T*=%.2f, no excess)', prefix, st.T_star);
    end
end