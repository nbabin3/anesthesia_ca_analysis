% plot_thermodynamics.m
function plot_thermodynamics(results, sessions)
    % PLOT_THERMODYNAMICS - Renders Energy PDFs and Specific Heat bar graphs
    
    num_sessions = length(sessions);
    
    % Colors for consistency: Awake (Gray), Anesth (Blue/Orange/Green), Rec (Purple)
    c_aw  = [0.5, 0.5, 0.5];
    c_rec = [0.6, 0.4, 0.8];
    c_drugs = [0.0, 0.45, 0.74;  % Isoflurane (Blue)
               0.85, 0.33, 0.10; % MMF (Orange)
               0.47, 0.67, 0.19];% Keta (Green)

    % =========================================================================
    % FIGURE 1: Energy Landscapes (Probability Distributions)
    % =========================================================================
    fig1 = figure('Name', 'Thermodynamic Energy Landscapes', 'Color', 'w', 'Position', [100, 100, 500 * num_sessions, 400]);
    
    for s = 1:num_sessions
        drug = sessions{s};
        if ~isfield(results, drug) || ~isfield(results.(drug), 'thermo')
            continue; 
        end
        
        subplot(1, num_sessions, s);
        hold on;
        
        % Extract Data
        bins_aw = results.(drug).thermo.awake.bins;
        pdf_aw  = results.(drug).thermo.awake.pdf_E;
        
        bins_an = results.(drug).thermo.anesth.bins;
        pdf_an  = results.(drug).thermo.anesth.pdf_E;
        
        bins_rec = results.(drug).thermo.recovery.bins;
        pdf_rec  = results.(drug).thermo.recovery.pdf_E;
        
        % Plot using bar charts to accurately display discrete energy histograms
        bar(bins_aw, pdf_aw, 1, 'FaceColor', c_aw, 'FaceAlpha', 0.4, 'EdgeColor', 'none');
        bar(bins_an, pdf_an, 1, 'FaceColor', c_drugs(s,:), 'FaceAlpha', 0.5, 'EdgeColor', 'none');
        bar(bins_rec, pdf_rec, 1, 'FaceColor', c_rec, 'FaceAlpha', 0.4, 'EdgeColor', 'none');
        
        % Formatting
        title(sprintf('Energy Landscape: %s', upper(drug)));
        xlabel('Network Energy State (E)');
        ylabel('Probability Density');
        legend({'Awake', upper(drug), 'Recovery (6h)'}, 'Location', 'northwest', 'Box', 'off');
        set(gca, 'TickDir', 'out', 'Box', 'off', 'FontSize', 11);
        hold off;
    end
    
    % =========================================================================
    % FIGURE 2: Specific Heat (System Variance)
    % =========================================================================
    fig2 = figure('Name', 'Specific Heat Capacity', 'Color', 'w', 'Position', [150, 150, 800, 500]);
    
    % Aggregate Specific Heat values into a Matrix (Rows = Drugs, Cols = States)
    C_matrix = zeros(num_sessions, 3);
    drug_labels = cell(1, num_sessions);
    
    for s = 1:num_sessions
        drug = sessions{s};
        drug_labels{s} = upper(drug);
        if isfield(results, drug) && isfield(results.(drug), 'thermo')
            C_matrix(s, 1) = results.(drug).thermo.awake.C;
            C_matrix(s, 2) = results.(drug).thermo.anesth.C;
            C_matrix(s, 3) = results.(drug).thermo.recovery.C;
        end
    end
    
    % --- THE FIX: Handle single-session dimension collapsing ---
    if num_sessions == 1
        C_matrix = [C_matrix; 0, 0, 0]; % Pad with a dummy row
    end
    
    % Plot Grouped Bar Chart
    b = bar(C_matrix, 'grouped', 'EdgeColor', 'none');
    
    % Apply Colors
    b(1).FaceColor = c_aw;
    b(2).FaceColor = [0.2, 0.6, 0.8]; % Generic distinct color for the Anesthesia bar
    b(3).FaceColor = c_rec;
    
    % Formatting
    if num_sessions == 1
        xlim([0.5, 1.5]); % Hide the dummy row
    end
    
    set(gca, 'XTick', 1:num_sessions, 'XTickLabel', drug_labels, 'TickDir', 'out', 'Box', 'off', 'FontSize', 12);
    ylabel('Specific Heat (Variance of Energy / N)');
    title('Thermodynamic Phase Transitions via Specific Heat');
    legend({'Awake', 'Anesthesia', 'Recovery'}, 'Location', 'northeast', 'Box', 'off');
end