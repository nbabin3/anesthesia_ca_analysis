classdef plot_utils
% PLOT_UTILS - Shared styling, colormaps, and scatter helpers for anesthesia_ca_analysis.

    methods (Static)
        function col = drug_color(drug)
            % Consistent colorblind-friendly palette across all figures
            switch lower(char(drug))
                case {'isoflurane', 'iso'}
                    col = [0, 114, 177] / 255;   % Blue
                case 'mmf'
                    col = [0, 159, 115] / 255;   % Green
                case 'keta'
                    col = [214, 93, 0] / 255;    % Orange
                otherwise
                    col = [0.2, 0.2, 0.2];
            end
        end

        function cmap = rwb_cmap(n)
            % Blue-White-Red diverging colormap centered on 0
            if nargin < 1 || isempty(n), n = 256; end
            half = max(2, floor(n / 2));
            b2w = [linspace(0, 1, half)', linspace(0, 1, half)', ones(half, 1)];
            w2r = [ones(half, 1), linspace(1, 0, half)', linspace(1, 0, half)'];
            cmap = [b2w; w2r];
        end

        function valid = active_sessions(results, sessions)
            valid = sessions(cellfun(@(d) isfield(results, d), sessions));
        end

        function scatter_unity(ax, x, y, col, ttl, xl, yl, lims, alpha_val, show_n)
            if nargin < 9 || isempty(alpha_val), alpha_val = 0.25; end
            if nargin < 10 || isempty(show_n), show_n = false; end

            x = x(:); y = y(:);
            ok = isfinite(x) & isfinite(y);
            x = x(ok); y = y(ok);

            scatter(ax, x, y, 12, col, 'filled', 'MarkerFaceAlpha', alpha_val);
            hold(ax, 'on');
            plot(ax, lims, lims, 'k--', 'LineWidth', 1.5);
            hold(ax, 'off');

            title(ax, ttl, 'Color', col);
            xlabel(ax, xl); ylabel(ax, yl);
            xlim(ax, lims); ylim(ax, lims);
            grid(ax, 'on'); axis(ax, 'square');

            if numel(x) > 2
                r_val = corr(x, y);
                if show_n
                    lbl = sprintf('r = %.2f (n = %d)', r_val, numel(x));
                else
                    lbl = sprintf('r = %.2f', r_val);
                end
                legend(ax, lbl, 'Location', 'best', 'Box', 'off');
            end
        end
    end
end
