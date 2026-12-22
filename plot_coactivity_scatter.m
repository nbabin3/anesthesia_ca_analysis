function plot_coactivity_scatter(results, sessions, mode)
% PLOT_COACTIVITY_SCATTER - Pairwise coactivity scatter plots (Pearson R & Fisher Z).
%   mode : 'state' (Awake vs Anesth vs Recov, default) | 'splithalf' (1st vs 2nd half)

    if nargin < 3 || isempty(mode), mode = 'state'; end
    sessions = plot_utils.active_sessions(results, sessions);
    if isempty(sessions), return; end
    num_sessions = numel(sessions);

    if strcmpi(mode, 'splithalf')
        fig_R = figure('Name', 'Split-Half Reliability (Pearson R)', 'Position', [50, 50, 1400, 380 * num_sessions]);
        fig_Z = figure('Name', 'Split-Half Reliability (Fisher Z)',  'Position', [100, 100, 1400, 380 * num_sessions]);
    else
        fig_R = figure('Name', 'State Transitions (Pearson R)', 'Position', [50, 50, 1400, 380 * num_sessions]);
        fig_Z = figure('Name', 'State Transitions (Fisher Z)',  'Position', [100, 100, 1400, 380 * num_sessions]);
    end

    for s = 1:num_sessions
        drug = sessions{s};
        col  = plot_utils.drug_color(drug);

        if strcmpi(mode, 'splithalf')
            sh = results.(drug).splithalf;
            pairs = {
                sh.Z_aw_1,  sh.Z_aw_2,  'Awake Split-Half',        '1st Half', '2nd Half';
                sh.Z_an_1,  sh.Z_an_2,  'Anesthesia Split-Half',   '1st Half', '2nd Half';
                sh.Z_rec_1, sh.Z_rec_2, 'Recovery (6h) Split-Half','1st Half', '2nd Half'
            };
        else
            pairs = {
                results.(drug).Z_awake,  results.(drug).Z_anesth,   'Awake vs Anesth',  'Awake',      'Anesthesia';
                results.(drug).Z_awake,  results.(drug).Z_recovery, 'Awake vs Recov',   'Awake',      'Recovery';
                results.(drug).Z_anesth, results.(drug).Z_recovery, 'Anesth vs Recov',  'Anesthesia', 'Recovery'
            };
        end

        for c = 1:3
            Z1 = pairs{c, 1}; Z2 = pairs{c, 2};
            mask = triu(true(size(Z1)), 1);
            z1 = Z1(mask); z2 = Z2(mask);
            r1 = tanh(z1); r2 = tanh(z2);

            valid = isfinite(z1) & isfinite(z2);
            z1 = z1(valid); z2 = z2(valid);
            r1 = r1(valid); r2 = r2(valid);

            z_lims = [min([z1; z2]) - 0.5, max([z1; z2]) + 0.5];
            if isempty(z_lims) || any(~isfinite(z_lims)), z_lims = [-1, 1]; end

            idx = (s - 1) * 3 + c;
            axR = subplot(num_sessions, 3, idx, 'Parent', fig_R);
            plot_utils.scatter_unity(axR, r1, r2, col, sprintf('%s: %s', upper(drug), pairs{c, 3}), ...
                [pairs{c, 4} ' (R)'], [pairs{c, 5} ' (R)'], [-1, 1], 0.1, false);

            axZ = subplot(num_sessions, 3, idx, 'Parent', fig_Z);
            plot_utils.scatter_unity(axZ, z1, z2, col, sprintf('%s: %s (Z)', upper(drug), pairs{c, 3}), ...
                [pairs{c, 4} ' (Z)'], [pairs{c, 5} ' (Z)'], z_lims, 0.1, false);
        end
    end
    drawnow;
end
