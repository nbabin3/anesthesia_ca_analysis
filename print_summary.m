function print_summary(results, sessions)
% PRINT_SUMMARY - Prints compact model validation and summary statistics per drug and state.

    sessions = plot_utils.active_sessions(results, sessions);
    states = {'awake', 'anesth', 'recovery'};
    state_labels = {'AWAKE', 'DEEP ANESTHESIA', 'RECOVERY (6h)'};

    for s = 1:numel(sessions)
        drug = sessions{s};
        res  = results.(drug);

        fprintf('\n============================================================\n');
        fprintf(' DRUG: %s (N = %d neurons)\n', upper(drug), res.N);
        fprintf('============================================================\n');

        for st = 1:3
            k = states{st};
            fprintf('  [%s]\n', state_labels{st});

            if isfield(res, 'ising') && isfield(res.ising, k)
                fprintf('    Ising      : fc = %.4f | fc_indep = %.4f | lambda = %.3f | beta = %.2f\n', ...
                    res.ising.(k).fc, res.validation.(k).R_ee_mm, ...
                    res.ising.(k).params.lambda, res.ising.(k).params.beta);
            end
            if isfield(res, 'ising_tree') && isfield(res.ising_tree, k)
                fprintf('    Tree-Ising : fc = %.4f\n', res.ising_tree.(k).fc);
            end
            if isfield(res, 'rbm') && isfield(res.rbm, k)
                fprintf('    RBM        : fc = %.4f | Joint Err = %.5f | Rate Err = %.5f\n', ...
                    res.rbm.(k).fc, res.rbm.(k).mae_J, res.rbm.(k).mae_rate);
            end
            if isfield(res, 'thermo') && isfield(res.thermo, k)
                fprintf('    Thermo     : Specific Heat C = %.4f\n', res.thermo.(k).C);
            end
            if isfield(res, 'ddc') && isfield(res.ddc, k)
                fprintf('    DDC        : R^2 = %.4f | MSE = %.4f\n', res.ddc.(k).R2, res.ddc.(k).MSE);
            end
            if isfield(res, 'avalanches') && isfield(res.avalanches, k)
                fprintf('    Avalanches : count = %d | theta = %.2f\n', ...
                    numel(res.avalanches.(k).sizes), res.avalanches.(k).theta);
            end
        end
    end
end