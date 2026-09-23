% plot_state_scatter.m
function plot_state_scatter(results, sessions)
    num_sessions = length(sessions);
    
    % Initialize Two Separate Figures
    fig_R = figure('Name', 'State Transitions (Pearson R)', 'Position', [50, 50, 1400, 1200]);
    fig_Z = figure('Name', 'State Transitions (Fisher Z)', 'Position', [100, 100, 1400, 1200]);
    
    % OPTIMIZATION 1: Pre-allocate axes handles to prevent window-switching lag
    ax_R = gobjects(num_sessions, 3);
    ax_Z = gobjects(num_sessions, 3);
    
    for s = 1:num_sessions
        for col = 1:3
            plot_idx = (s-1)*3 + col;
            ax_R(s, col) = subplot(num_sessions, 3, plot_idx, 'Parent', fig_R);
            ax_Z(s, col) = subplot(num_sessions, 3, plot_idx, 'Parent', fig_Z);
        end
    end
    
    for s = 1:num_sessions
        drug = sessions{s};
        
        if strcmpi(drug, 'isoflurane') || strcmpi(drug, 'iso')
            col = [0, 114, 177]/255; % Blue
        elseif strcmpi(drug, 'keta')
            col = [0, 159, 115]/255; % Green
        elseif strcmpi(drug, 'MMF') || strcmpi(drug, 'mmf')
            col = [214, 93, 0]/255;  % Orange
        else
            col = [0.2, 0.2, 0.2];
        end
        
        Z_aw  = results.(drug).Z_awake;
        Z_an  = results.(drug).Z_anesth;
        Z_rec = results.(drug).Z_recovery;
        
        % OPTIMIZATION 2: Extract upper triangle FIRST to halve math operations
        mask = triu(true(size(Z_aw)), 1);
        z_aw = Z_aw(mask); 
        z_an = Z_an(mask); 
        z_rec = Z_rec(mask);
        
        % Compute tanh ONLY on the 1D vectors
        r_aw = tanh(z_aw); 
        r_an = tanh(z_an); 
        r_rec = tanh(z_rec);
        
        valid_aw_an = ~isnan(r_aw) & ~isnan(r_an);
        valid_aw_rec = ~isnan(r_aw) & ~isnan(r_rec);
        valid_an_rec = ~isnan(r_an) & ~isnan(r_rec); 
        
        %% ==========================================
        %% FIGURE 1: PEARSON R SCATTERS
        %% ==========================================
        % 1. Awake vs. Anesthesia (R)
        curr_ax = ax_R(s, 1);
        scatter(curr_ax, r_aw(valid_aw_an), r_an(valid_aw_an), 10, col, 'filled', 'MarkerFaceAlpha', 0.1);
        hold(curr_ax, 'on'); plot(curr_ax, [-1 1], [-1 1], 'k--', 'LineWidth', 1.5); hold(curr_ax, 'off');
        title(curr_ax, sprintf('%s: Awake vs Anesth', upper(drug)), 'Color', col);
        xlabel(curr_ax, 'Awake (R)'); ylabel(curr_ax, 'Anesthesia (R)');
        xlim(curr_ax, [-1 1]); ylim(curr_ax, [-1 1]); grid(curr_ax, 'on'); axis(curr_ax, 'square');
        if sum(valid_aw_an) > 2
            legend(curr_ax, sprintf('r = %.2f', corr(r_aw(valid_aw_an), r_an(valid_aw_an))), 'Location', 'best');
        end
        
        % 2. Awake vs. Recovery (R)
        curr_ax = ax_R(s, 2);
        scatter(curr_ax, r_aw(valid_aw_rec), r_rec(valid_aw_rec), 10, col, 'filled', 'MarkerFaceAlpha', 0.1);
        hold(curr_ax, 'on'); plot(curr_ax, [-1 1], [-1 1], 'k--', 'LineWidth', 1.5); hold(curr_ax, 'off');
        title(curr_ax, sprintf('%s: Awake vs Recov', upper(drug)), 'Color', col);
        xlabel(curr_ax, 'Awake (R)'); ylabel(curr_ax, 'Recovery (R)');
        xlim(curr_ax, [-1 1]); ylim(curr_ax, [-1 1]); grid(curr_ax, 'on'); axis(curr_ax, 'square');
        if sum(valid_aw_rec) > 2
            legend(curr_ax, sprintf('r = %.2f', corr(r_aw(valid_aw_rec), r_rec(valid_aw_rec))), 'Location', 'best');
        end
        
        % 3. Anesthesia vs. Recovery (R)
        curr_ax = ax_R(s, 3);
        scatter(curr_ax, r_an(valid_an_rec), r_rec(valid_an_rec), 10, col, 'filled', 'MarkerFaceAlpha', 0.1);
        hold(curr_ax, 'on'); plot(curr_ax, [-1 1], [-1 1], 'k--', 'LineWidth', 1.5); hold(curr_ax, 'off');
        title(curr_ax, sprintf('%s: Anesth vs Recov', upper(drug)), 'Color', col);
        xlabel(curr_ax, 'Anesthesia (R)'); ylabel(curr_ax, 'Recovery (R)');
        xlim(curr_ax, [-1 1]); ylim(curr_ax, [-1 1]); grid(curr_ax, 'on'); axis(curr_ax, 'square');
        if sum(valid_an_rec) > 2
            legend(curr_ax, sprintf('r = %.2f', corr(r_an(valid_an_rec), r_rec(valid_an_rec))), 'Location', 'best');
        end
        
        %% ==========================================
        %% FIGURE 2: FISHER Z SCATTERS
        %% ==========================================
        % Calculate global Z limits for this specific drug to keep the row visually uniform
        all_z = [z_aw(valid_aw_an); z_an(valid_aw_an); z_rec(valid_aw_rec)];
        z_min = min(all_z) - 0.5; z_max = max(all_z) + 0.5;
        if isempty(z_min) || isnan(z_min), z_min = -1; z_max = 1; end
        
        % 1. Awake vs. Anesthesia (Z)
        curr_ax = ax_Z(s, 1);
        scatter(curr_ax, z_aw(valid_aw_an), z_an(valid_aw_an), 10, col, 'filled', 'MarkerFaceAlpha', 0.1);
        hold(curr_ax, 'on'); plot(curr_ax, [z_min z_max], [z_min z_max], 'k--', 'LineWidth', 1.5); hold(curr_ax, 'off');
        title(curr_ax, sprintf('%s: Awake vs Anesth (Z)', upper(drug)), 'Color', col);
        xlabel(curr_ax, 'Awake (Z)'); ylabel(curr_ax, 'Anesthesia (Z)');
        xlim(curr_ax, [z_min z_max]); ylim(curr_ax, [z_min z_max]); grid(curr_ax, 'on'); axis(curr_ax, 'square');
        if sum(valid_aw_an) > 2
            legend(curr_ax, sprintf('r = %.2f', corr(z_aw(valid_aw_an), z_an(valid_aw_an))), 'Location', 'best');
        end
        
        % 2. Awake vs. Recovery (Z)
        curr_ax = ax_Z(s, 2);
        scatter(curr_ax, z_aw(valid_aw_rec), z_rec(valid_aw_rec), 10, col, 'filled', 'MarkerFaceAlpha', 0.1);
        hold(curr_ax, 'on'); plot(curr_ax, [z_min z_max], [z_min z_max], 'k--', 'LineWidth', 1.5); hold(curr_ax, 'off');
        title(curr_ax, sprintf('%s: Awake vs Recov (Z)', upper(drug)), 'Color', col);
        xlabel(curr_ax, 'Awake (Z)'); ylabel(curr_ax, 'Recovery (Z)');
        xlim(curr_ax, [z_min z_max]); ylim(curr_ax, [z_min z_max]); grid(curr_ax, 'on'); axis(curr_ax, 'square');
        if sum(valid_aw_rec) > 2
            legend(curr_ax, sprintf('r = %.2f', corr(z_aw(valid_aw_rec), z_rec(valid_aw_rec))), 'Location', 'best');
        end
        
        % 3. Anesthesia vs. Recovery (Z)
        curr_ax = ax_Z(s, 3);
        scatter(curr_ax, z_an(valid_an_rec), z_rec(valid_an_rec), 10, col, 'filled', 'MarkerFaceAlpha', 0.1);
        hold(curr_ax, 'on'); plot(curr_ax, [z_min z_max], [z_min z_max], 'k--', 'LineWidth', 1.5); hold(curr_ax, 'off');
        title(curr_ax, sprintf('%s: Anesth vs Recov (Z)', upper(drug)), 'Color', col);
        xlabel(curr_ax, 'Anesthesia (Z)'); ylabel(curr_ax, 'Recovery (Z)');
        xlim(curr_ax, [z_min z_max]); ylim(curr_ax, [z_min z_max]); grid(curr_ax, 'on'); axis(curr_ax, 'square');
        if sum(valid_an_rec) > 2
            legend(curr_ax, sprintf('r = %.2f', corr(z_an(valid_an_rec), z_rec(valid_an_rec))), 'Location', 'best');
        end
    end
    
    % Force MATLAB to flush the graphics queue and render all plots at once
    drawnow;
end