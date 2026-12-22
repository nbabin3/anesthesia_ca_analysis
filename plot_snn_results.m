function plot_snn_results(snn, cohort)
% PLOT_SNN_RESULTS - Visualizes tuned SNN performance vs. statistical models,
% cohort-prior vs. individualized EB tuning gains, and mechanistic drug shifts.

    T_snn = snn.table;
    if isempty(T_snn) || height(T_snn) == 0, return; end

    sessions = cohort.sessions;
    states   = {'awake', 'anesth', 'recovery'};
    T_coh    = cohort.table;

    % Figure 1: Model Benchmark (fc_cov: PLM Ising vs Tree-Ising vs RBM vs Tuned SNN)
    figure('Name', 'Blended LIF SNN Benchmark & Mechanistic Parameters', ...
           'Color', 'w', 'Position', [90, 90, 1450, 720]);

    % Panel 1: Mean fc_cov by model family across states
    subplot(2, 2, 1);
    M_fc = zeros(3, 5);
    for st = 1:3
        k = string(states{st});
        sub_c = T_coh(T_coh.state == k, :);
        sub_s = T_snn(T_snn.state == k, :);
        M_fc(st, 1) = mean(sub_c.ising_fc_cov, 'omitnan');
        M_fc(st, 2) = mean(sub_c.tree_fc_cov,  'omitnan');
        M_fc(st, 3) = mean(sub_c.rbm_fc_cov,   'omitnan');
        M_fc(st, 4) = mean(sub_s.prior_fc_cov, 'omitnan');
        M_fc(st, 5) = mean(sub_s.snn_fc_cov,   'omitnan');
    end
    b = bar(M_fc, 'grouped', 'EdgeColor', 'none');
    cols5 = [0.35 0.45 0.65; 0.20 0.65 0.55; 0.75 0.40 0.25; 0.65 0.65 0.65; 0.15 0.15 0.15];
    for j = 1:5, b(j).FaceColor = cols5(j, :); end
    set(gca, 'XTick', 1:3, 'XTickLabel', {'Awake', 'Anesthesia', 'Recovery'}, ...
        'TickDir', 'out', 'Box', 'off', 'FontSize', 10);
    ylabel('Connected Covariance Fit (fc_{cov})');
    title('Model Family Benchmark (Cohort Mean)');
    legend({'Top-K PLM', 'Tree-Ising', 'RBM (PCD)', 'SNN (Cohort Prior)', 'SNN (Blended EB)'}, ...
           'Location', 'best', 'Box', 'off', 'FontSize', 8);
    grid on;

    % Panel 2: SNN Synchrony JS(P_K) and Firing Rate Error by Drug & State
    subplot(2, 2, 2); hold on;
    for s = 1:numel(sessions)
        drug = sessions{s};
        col  = plot_utils.drug_color(drug);
        vals = nan(1, 3);
        for st = 1:3
            sub = T_snn(T_snn.drug == string(drug) & T_snn.state == string(states{st}), :);
            if ~isempty(sub), vals(st) = mean(sub.snn_fc_cov, 'omitnan'); end
        end
        plot(1:3, vals, '-o', 'Color', col, 'MarkerFaceColor', col, 'LineWidth', 2, 'MarkerSize', 6);
    end
    hold off;
    set(gca, 'XTick', 1:3, 'XTickLabel', {'Awake', 'Anesthesia', 'Recovery'}, ...
        'TickDir', 'out', 'Box', 'off', 'FontSize', 10);
    xlim([0.5, 3.5]); ylabel('Blended SNN fc_{cov}');
    title('Tuned LIF SNN Connected Fit by Drug');
    legend(upper(sessions), 'Location', 'best', 'Box', 'off');
    grid on;

    % Panel 3: Tuned Recurrent vs Latent Gain (g_rec vs g_lat) per Drug & State
    subplot(2, 2, 3); hold on;
    markers = {'o', 's', '^'};
    for s = 1:numel(sessions)
        drug = sessions{s};
        col  = plot_utils.drug_color(drug);
        for st = 1:3
            sub = T_snn(T_snn.drug == string(drug) & T_snn.state == string(states{st}), :);
            if isempty(sub), continue; end
            scatter(sub.g_rec, sub.g_lat, 55, col, markers{st}, 'filled', 'MarkerFaceAlpha', 0.75);
        end
    end
    hold off;
    xlabel('Sparse Recurrent Gain (g_{rec})');
    ylabel('Low-Rank Latent Drive Gain (g_{lat})');
    title('Tuned SNN Operating Regime (o=Awake, sq=Anesth, tri=Recov)');
    grid on; set(gca, 'TickDir', 'out', 'Box', 'off', 'FontSize', 10);

    % Panel 4: Mechanistic Awake -> Anesthesia Biophysical Perturbation Deltas
    subplot(2, 2, 4);
    dd_drugs = fieldnames(snn.drug_deltas);
    if ~isempty(dd_drugs)
        D_mat = zeros(numel(dd_drugs), 3);
        for s = 1:numel(dd_drugs)
            dd = snn.drug_deltas.(dd_drugs{s});
            D_mat(s, :) = [dd.d_g_rec, dd.d_g_lat, dd.d_I_tonic];
        end
        if numel(dd_drugs) == 1, D_mat = [D_mat; 0, 0, 0]; end
        b2 = bar(D_mat, 'grouped', 'EdgeColor', 'none');
        b2(1).FaceColor = [0.20, 0.45, 0.75];
        b2(2).FaceColor = [0.85, 0.40, 0.15];
        b2(3).FaceColor = [0.35, 0.65, 0.40];
        if numel(dd_drugs) == 1, xlim([0.5, 1.5]); end
        yline(0, 'k-', 'LineWidth', 1);
        set(gca, 'XTick', 1:numel(dd_drugs), 'XTickLabel', upper(dd_drugs), ...
            'TickDir', 'out', 'Box', 'off', 'FontSize', 10);
        ylabel('\Delta Parameter (Anesth - Awake)');
        title('Mechanistic Drug Perturbation Profile');
        legend({'\Delta g_{rec} (Recurrent)', '\Delta g_{lat} (Latent Sync)', '\Delta I_{tonic} (Excitability)'}, ...
               'Location', 'best', 'Box', 'off', 'FontSize', 8);
        grid on;
    end
    drawnow;
end
