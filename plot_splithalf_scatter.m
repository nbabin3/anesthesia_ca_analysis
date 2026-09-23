% plot_splithalf_scatter.m
function plot_splithalf_scatter(results, sessions)
    num_sessions = length(sessions);
    state_titles = {'Awake', 'Anesthesia', 'Recovery (6h)'};
    
    fig_R = figure('Name', 'Split-Half Reliability (Pearson R)', 'Position', [50, 50, 1400, 1200]);
    fig_Z = figure('Name', 'Split-Half Reliability (Fisher Z)', 'Position', [100, 100, 1400, 1200]);
    
    ax_R = gobjects(num_sessions, 3);
    ax_Z = gobjects(num_sessions, 3);
    
    for s = 1:num_sessions
        for st = 1:3
            plot_idx = (s - 1) * 3 + st;
            ax_R(s, st) = subplot(num_sessions, 3, plot_idx, 'Parent', fig_R);
            ax_Z(s, st) = subplot(num_sessions, 3, plot_idx, 'Parent', fig_Z);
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
        
        % 1. Pull pre-calculated Split-Half Z-Matrices
        Z_matrices = {
            results.(drug).splithalf.Z_aw_1,  results.(drug).splithalf.Z_aw_2;
            results.(drug).splithalf.Z_an_1,  results.(drug).splithalf.Z_an_2;
            results.(drug).splithalf.Z_rec_1, results.(drug).splithalf.Z_rec_2
        };
        
        for st = 1:3
            Z1 = Z_matrices{st, 1};
            Z2 = Z_matrices{st, 2};
            
            mask = triu(true(size(Z1)), 1);
            z1_v = Z1(mask); 
            z2_v = Z2(mask);
            
            r1_v = tanh(z1_v); 
            r2_v = tanh(z2_v);
            
            valid_idx = ~isnan(r1_v) & ~isnan(r2_v);
            r1_v = r1_v(valid_idx); r2_v = r2_v(valid_idx);
            z1_v = z1_v(valid_idx); z2_v = z2_v(valid_idx);
            
            curr_ax_R = ax_R(s, st);
            curr_ax_Z = ax_Z(s, st);
            
            % -- R Scatter --
            scatter(curr_ax_R, r1_v, r2_v, 10, col, 'filled', 'MarkerFaceAlpha', 0.1);
            hold(curr_ax_R, 'on'); plot(curr_ax_R, [-1 1], [-1 1], 'k--', 'LineWidth', 1.5); hold(curr_ax_R, 'off');
            title(curr_ax_R, sprintf('%s %s Split-Half', upper(drug), state_titles{st}), 'Color', col);
            xlabel(curr_ax_R, '1st Half (R)'); ylabel(curr_ax_R, '2nd Half (R)');
            xlim(curr_ax_R, [-1 1]); ylim(curr_ax_R, [-1 1]); grid(curr_ax_R, 'on'); axis(curr_ax_R, 'square');
            if numel(r1_v) > 2, legend(curr_ax_R, sprintf('r = %.2f', corr(r1_v, r2_v)), 'Location', 'best'); end
            
            % -- Z Scatter --
            scatter(curr_ax_Z, z1_v, z2_v, 10, col, 'filled', 'MarkerFaceAlpha', 0.1);
            z_min = min([z1_v; z2_v]) - 0.5; z_max = max([z1_v; z2_v]) + 0.5;
            if isempty(z_min) || isnan(z_min), z_min = -1; z_max = 1; end
            hold(curr_ax_Z, 'on'); plot(curr_ax_Z, [z_min z_max], [z_min z_max], 'k--', 'LineWidth', 1.5); hold(curr_ax_Z, 'off');
            title(curr_ax_Z, sprintf('%s %s Split-Half (Z)', upper(drug), state_titles{st}), 'Color', col);
            xlabel(curr_ax_Z, '1st Half (Z)'); ylabel(curr_ax_Z, '2nd Half (Z)');
            xlim(curr_ax_Z, [z_min z_max]); ylim(curr_ax_Z, [z_min z_max]); grid(curr_ax_Z, 'on'); axis(curr_ax_Z, 'square');
            if numel(z1_v) > 2, legend(curr_ax_Z, sprintf('r = %.2f', corr(z1_v, z2_v)), 'Location', 'best'); end
        end
    end
    drawnow;
end