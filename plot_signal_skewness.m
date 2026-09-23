% plot_signal_skewness.m
function plot_signal_skewness(results, sessions)
    % PLOT_SIGNAL_SKEWNESS - Visualizes the distribution and state-transition
    % shifts of signal skewness (a proxy for bursty neural activity).
    
    num_sessions = length(sessions);
    fig = figure('Name', 'Signal Skewness Analysis', 'Position', [100, 100, 1600, 800]);
    
    % Calculate global Y-limits to ensure perfectly uniform framing
    all_skew = cell2mat(cellfun(@(d) [results.(d).metrics.awake_skew; results.(d).metrics.anesth_skew; results.(d).metrics.rec_skew], sessions, 'UniformOutput', false)');
    g_min = min(all_skew) - 0.5;
    g_max = max(all_skew) + 0.5;
    
    %% ROW 1: State Boxplots & Awake Baseline Control
    for s = 1:num_sessions
        drug = sessions{s};
        
        if strcmpi(drug, 'isoflurane') || strcmpi(drug, 'iso')
            col = [0, 114, 177]/255; 
        elseif strcmpi(drug, 'MMF') || strcmpi(drug, 'mmf')
            col = [0, 159, 115]/255; 
        elseif strcmpi(drug, 'keta')
            col = [214, 93, 0]/255; 
        else
            col = [0.2, 0.2, 0.2];
        end
        
        aw = results.(drug).metrics.awake_skew;
        an = results.(drug).metrics.anesth_skew;
        rec = results.(drug).metrics.rec_skew;
        
        % Plot State Transitions
        subplot(2, 4, s);
        boxplot([aw, an, rec], 'Labels', {'Awake', 'Anesth', 'Recov'});
        title(sprintf('%s Skewness', upper(drug)), 'Color', col);
        ylabel('Signal Skewness'); 
        ylim([g_min, g_max]); xlim([0.5, 3.5]);
    end
    
    %% Plot 4th Column: Cross-Day Awake Baseline Control
    subplot(2, 4, 4);
    aw_iso = results.isoflurane.metrics.awake_skew;
    aw_mmf = results.MMF.metrics.awake_skew;
    aw_keta = results.keta.metrics.awake_skew;
    
    % FIX: Vertical concatenation with a grouping array to handle unequal neuron counts
    aw_data = [aw_iso; aw_mmf; aw_keta];
    aw_groups = [ones(length(aw_iso), 1); 2 * ones(length(aw_mmf), 1); 3 * ones(length(aw_keta), 1)];
    
    boxplot(aw_data, aw_groups, 'Labels', {'Iso-Day', 'MMF-Day', 'Keta-Day'});
    title('Awake Baselines Across Days', 'Color', 'k', 'FontWeight', 'bold');
    ylabel('Signal Skewness'); 
    ylim([g_min, g_max]); xlim([0.5, 3.5]);
    
    %% ROW 2: Single-Neuron Scatter Tracking (Awake vs Anesthesia)
    for s = 1:num_sessions
        drug = sessions{s};
        
        if strcmpi(drug, 'isoflurane') || strcmpi(drug, 'iso')
            col = [0, 114, 177]/255; 
        elseif strcmpi(drug, 'MMF') || strcmpi(drug, 'mmf')
            col = [0, 159, 115]/255; 
        elseif strcmpi(drug, 'keta')
            col = [214, 93, 0]/255; 
        else
            col = [0.2, 0.2, 0.2];
        end
        
        aw = results.(drug).metrics.awake_skew;
        an = results.(drug).metrics.anesth_skew;
        
        subplot(2, 4, s + 4);
        scatter(aw, an, 15, col, 'filled', 'MarkerFaceAlpha', 0.15);
        hold on; 
        plot([g_min g_max], [g_min g_max], 'k--', 'LineWidth', 1.5); % Unity Line
        hold off;
        
        title(sprintf('%s: Awake vs Anesth', upper(drug)), 'Color', col);
        xlabel('Awake Skewness'); 
        ylabel('Anesthesia Skewness');
        xlim([g_min, g_max]); ylim([g_min, g_max]); 
        grid on; axis square;
    end
    
    drawnow;
end