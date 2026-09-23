% plot_avalanche_scaling.m
function plot_avalanche_scaling(results, sessions)
    % PLOT_AVALANCHE_SCALING - Visualizes avalanche size vs duration scaling
    % and calculates the scaling exponent (chi) via log-log regression.
    
    num_sessions = length(sessions);
    figure('Name', 'Avalanche Scaling (Size vs. Duration)', 'Position', [100, 100, 1500, 400 * num_sessions]);
    
    states = {'awake', 'anesth', 'recovery'};
    state_titles = {'Awake', 'Anesthesia', 'Recovery (6h)'};
    
    for s = 1:num_sessions
        drug = sessions{s};
        
        % Maintain exact PDF colors
        if strcmpi(drug, 'isoflurane') || strcmpi(drug, 'iso')
            col = [0, 114, 177]/255; % Blue
        elseif strcmpi(drug, 'MMF') || strcmpi(drug, 'mmf')
            col = [0, 159, 115]/255; % Green
        elseif strcmpi(drug, 'keta')
            col = [214, 93, 0]/255;  % Orange
        else
            col = [0.2, 0.2, 0.2];
        end
        
        for st = 1:3
            state = states{st};
            sizes = results.(drug).avalanches.(state).sizes;
            durations = results.(drug).avalanches.(state).durations;
            
            subplot(num_sessions, 3, (s-1)*3 + st);
            
            if isempty(sizes) || isempty(durations) || length(unique(durations)) < 2
                title(sprintf('%s: %s (No Scaling)', upper(drug), state_titles{st}), 'Color', col);
                continue;
            end
            
            % 1. Scatter plot of all raw avalanches
            scatter(durations, sizes, 15, col, 'filled', 'MarkerFaceAlpha', 0.2);
            hold on;
            
            % 2. Calculate Mean Size <S> for each unique duration L
            unique_durations = unique(durations);
            mean_sizes = zeros(size(unique_durations));
            for i = 1:length(unique_durations)
                mean_sizes(i) = mean(sizes(durations == unique_durations(i)));
            end
            
            % 3. Plot the raw mean points (Capek et al. method)
            plot(unique_durations, mean_sizes, 'o', 'Color', 'k', 'MarkerSize', 5, 'MarkerFaceColor', 'k');
            
            % 4. Calculate the scaling exponent (chi) via log-log linear regression
            log_L = log10(unique_durations);
            log_S = log10(mean_sizes);
            
            % Linear fit: log(S) = chi * log(L) + c
            p = polyfit(log_L, log_S, 1);
            chi = p(1); % The slope is the scaling exponent
            
            % Generate points for the regression line
            fit_L = linspace(min(unique_durations), max(unique_durations), 100);
            fit_S = 10.^(polyval(p, log10(fit_L)));
            
            % Plot the regression line
            plot(fit_L, fit_S, 'k-', 'LineWidth', 2);
            hold off;
            
            % 5. Log-Log Scaling & Formatting
            set(gca, 'XScale', 'log', 'YScale', 'log');
            
            title(sprintf('%s: %s', upper(drug), state_titles{st}), 'Color', col);
            xlabel('Duration L (bins)');
            ylabel('Size S (spikes)');
            
            % Add legend displaying the calculated exponent
            legend('Raw Avalanches', '<S> per L', sprintf('\\chi = %.2f', chi), 'Location', 'northwest');
            
            grid on;
            axis square;
        end
    end
    drawnow;
end