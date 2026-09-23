% plot_firing_rates.m
function plot_firing_rates(results, sessions)
    % PLOT_FIRING_RATES - Visualizes estimated calcium transient event rates 
    % across state transitions and compares empirical vs. simulated rates.
    
    num_sessions = length(sessions);
    
    % Initialize Figure 1: State Transitions (Empirical vs Empirical)
    fig1 = figure('Name', 'Neural Firing Rates: State Transitions', 'Position', [100, 100, 1000, 400 * num_sessions]);
    
    % Initialize Figure 2: Model Accuracy (Empirical vs Simulated)
    fig2 = figure('Name', 'Neural Firing Rates: Empirical vs Simulated', 'Position', [150, 150, 1500, 400 * num_sessions]);
    
    for s = 1:num_sessions
        drug = sessions{s};
        
        % Set color-coding
        if strcmpi(drug, 'isoflurane') || strcmpi(drug, 'iso')
            col = [0, 114, 177]/255; % Blue
        elseif strcmpi(drug, 'keta')
            col = [0, 159, 115]/255; % Green
        elseif strcmpi(drug, 'MMF') || strcmpi(drug, 'mmf')
            col = [214, 93, 0]/255;  % Orange
        else
            col = [0.2, 0.2, 0.2];
        end
        
        % -----------------------------------------------------------------
        % 1. Extract Empirical Firing Rates
        % -----------------------------------------------------------------
        rate_aw  = results.(drug).rates.awake;
        rate_an  = results.(drug).rates.anesth;
        rate_rec = results.(drug).rates.recovery;
        
        n_cells = length(rate_aw);
        
        % Calculate global axis limits for Figure 1
        max_rate_emp = max([rate_aw; rate_an; rate_rec], [], 'all');
        if isempty(max_rate_emp) || isnan(max_rate_emp) || max_rate_emp == 0
            max_rate_emp = 1; 
        else
            max_rate_emp = max_rate_emp * 1.1; 
        end
        
        % -----------------------------------------------------------------
        % FIGURE 1: State Transitions (Awake vs Anesth, Awake vs Recov)
        % -----------------------------------------------------------------
        figure(fig1);
        
        % Plot 1A: Awake vs Anesthesia
        subplot(num_sessions, 2, (s-1)*2 + 1);
        scatter(rate_aw, rate_an, 15, col, 'filled', 'MarkerFaceAlpha', 0.4);
        hold on; plot([0, max_rate_emp], [0, max_rate_emp], 'k--', 'LineWidth', 1.5); hold off;
        
        title(sprintf('%s: Awake vs Anesth', upper(drug)), 'Color', col);
        xlabel('Awake Event Rate (Hz)'); 
        ylabel('Anesthesia Event Rate (Hz)');
        xlim([0, max_rate_emp]); ylim([0, max_rate_emp]);
        grid on; axis square;
        
        if n_cells > 2
            r_val = corr(rate_aw, rate_an);
            legend(sprintf('r = %.2f (n = %d)', r_val, n_cells), 'Location', 'best', 'Box', 'off');
        end
        
        % Plot 1B: Awake vs Recovery
        subplot(num_sessions, 2, (s-1)*2 + 2);
        scatter(rate_aw, rate_rec, 15, col, 'filled', 'MarkerFaceAlpha', 0.4);
        hold on; plot([0, max_rate_emp], [0, max_rate_emp], 'k--', 'LineWidth', 1.5); hold off;
        
        title(sprintf('%s: Awake vs Recov (6h)', upper(drug)), 'Color', col);
        xlabel('Awake Event Rate (Hz)'); 
        ylabel('Recovery Event Rate (Hz)');
        xlim([0, max_rate_emp]); ylim([0, max_rate_emp]);
        grid on; axis square;
        
        if n_cells > 2
            r_val = corr(rate_aw, rate_rec);
            legend(sprintf('r = %.2f (n = %d)', r_val, n_cells), 'Location', 'best', 'Box', 'off');
        end
        
        % -----------------------------------------------------------------
        % FIGURE 2: Empirical vs Simulated (Model Fit)
        % -----------------------------------------------------------------
        % Check if simulated rates exist in the struct before plotting
        if isfield(results.(drug).ising.rates, 'sim_awake')
            
            rate_sim_aw  = results.(drug).ising.rates.sim_awake;
            rate_sim_an  = results.(drug).ising.rates.sim_anesth;
            rate_sim_rec = results.(drug).ising.rates.sim_recovery;
            
            % Calculate global axis limits encompassing both empirical and simulated
            max_rate_sim = max([rate_aw; rate_an; rate_rec; rate_sim_aw; rate_sim_an; rate_sim_rec], [], 'all');
            if isempty(max_rate_sim) || isnan(max_rate_sim) || max_rate_sim == 0
                max_rate_sim = 1; 
            else
                max_rate_sim = max_rate_sim * 1.1; 
            end
            
            figure(fig2);
            
            % Plot 2A: Awake (Empirical vs Simulated)
            subplot(num_sessions, 3, (s-1)*3 + 1);
            scatter(rate_aw, rate_sim_aw, 15, col, 'filled', 'MarkerFaceAlpha', 0.5);
            hold on; plot([0, max_rate_sim], [0, max_rate_sim], 'k--', 'LineWidth', 1.5); hold off;
            
            title(sprintf('%s AWAKE', upper(drug)), 'Color', col);
            xlabel('Empirical Rate (Hz)'); ylabel('Simulated Rate (Hz)');
            xlim([0, max_rate_sim]); ylim([0, max_rate_sim]);
            grid on; axis square;
            if n_cells > 2
                r_val_aw = corr(rate_aw, rate_sim_aw);
                legend(sprintf('r = %.2f', r_val_aw), 'Location', 'best', 'Box', 'off');
            end
            
            % Plot 2B: Anesthesia (Empirical vs Simulated)
            subplot(num_sessions, 3, (s-1)*3 + 2);
            scatter(rate_an, rate_sim_an, 15, col, 'filled', 'MarkerFaceAlpha', 0.5);
            hold on; plot([0, max_rate_sim], [0, max_rate_sim], 'k--', 'LineWidth', 1.5); hold off;
            
            title(sprintf('%s ANESTHESIA', upper(drug)), 'Color', col);
            xlabel('Empirical Rate (Hz)'); ylabel('Simulated Rate (Hz)');
            xlim([0, max_rate_sim]); ylim([0, max_rate_sim]);
            grid on; axis square;
            if n_cells > 2
                r_val_an = corr(rate_an, rate_sim_an);
                legend(sprintf('r = %.2f', r_val_an), 'Location', 'best', 'Box', 'off');
            end
            
            % Plot 2C: Recovery (Empirical vs Simulated)
            subplot(num_sessions, 3, (s-1)*3 + 3);
            scatter(rate_rec, rate_sim_rec, 15, col, 'filled', 'MarkerFaceAlpha', 0.5);
            hold on; plot([0, max_rate_sim], [0, max_rate_sim], 'k--', 'LineWidth', 1.5); hold off;
            
            title(sprintf('%s RECOVERY', upper(drug)), 'Color', col);
            xlabel('Empirical Rate (Hz)'); ylabel('Simulated Rate (Hz)');
            xlim([0, max_rate_sim]); ylim([0, max_rate_sim]);
            grid on; axis square;
            if n_cells > 2
                r_val_rec = corr(rate_rec, rate_sim_rec);
                legend(sprintf('r = %.2f', r_val_rec), 'Location', 'best', 'Box', 'off');
            end
            
        else
            fprintf('  [!] Simulated rates not found in results.%s.rates. Skipping empirical vs simulated plots.\n', drug);
        end
    end
    
    drawnow;
end