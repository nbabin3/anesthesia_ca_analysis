function print_summary(results, sessions)
% PRINT_SUMMARY - Prints compact model validation, criticality, and thermodynamic summary.

    sessions = plot_utils.active_sessions(results, sessions);
    states = {'awake', 'anesth', 'recovery'};
    state_labels = {'AWAKE', 'DEEP ANESTHESIA', 'RECOVERY (6h)'};

    for s = 1:numel(sessions)
        drug = sessions{s};
        res  = results.(drug);

        fprintf('\n================================================================================\n');
        fprintf(' DRUG: %s (N = %d neurons)\n', upper(drug), res.N);
        fprintf('================================================================================\n');

        for st = 1:3
            k = states{st};
            fprintf('  [%s]\n', state_labels{st});

            if isfield(res, 'ising') && isfield(res.ising, k)
                isg = res.ising.(k);
                p   = isg.params;
                fprintf('    Ising (PLM): fc = %.4f | fc_cov = %.4f | fc_indep = %.4f | JS(P_K) = %.4f | L1=%.3f L2=%.3f (edges=%.1f%%, N_act=%d)\n', ...
                    isg.fc, isg.fc_cov, res.validation.(k).R_ee_mm, isg.js_pk, ...
                    p.lambda_L1, p.lambda_L2, 100 * p.edge_density, p.n_active);
            end
            if isfield(res, 'ising_tree') && isfield(res.ising_tree, k)
                tr = res.ising_tree.(k);
                fprintf('    Tree-Ising : fc = %.4f | fc_cov = %.4f | JS(P_K) = %.4f\n', ...
                    tr.fc, tr.fc_cov, tr.js_pk);
            end
            if isfield(res, 'rbm') && isfield(res.rbm, k)
                rb = res.rbm.(k);
                fprintf('    RBM (PCD)  : fc = %.4f | fc_cov = %.4f | JS(P_K) = %.4f | Rate Err = %.4f\n', ...
                    rb.fc, rb.fc_cov, rb.js_pk, rb.mae_rate);
            end
            if isfield(res, 'thermo') && isfield(res.thermo, k)
                th = res.thermo.(k);
                fprintf('    Thermo PLM : C = %.4f (C_indep = %.4f, delta_C = %+.4f)\n', ...
                    th.C, th.C_indep, th.delta_C);
            end
            if isfield(res, 'thermo_tree') && isfield(res.thermo_tree, k)
                tt = res.thermo_tree.(k);
                fprintf('    Thermo Tree: C_emp = %.4f | C_ex(T=1) = %.4f | C_ind = %.4f | dC = %+.4f | T* = %.2f (T*_ex = %.2f)\n', ...
                    tt.C, tt.C_exact_T1, tt.C_indep, tt.delta_C, tt.T_star, tt.T_star_excess);
            end
            if isfield(res, 'ddc') && isfield(res.ddc, k)
                dp = res.ddc.(k).params;
                fprintf('    DDC (CV)   : Held-Out R^2 = %.4f (cross-gain %+.4f) | MSE = %.4f | tau = %.2fs\n', ...
                    res.ddc.(k).R2, dp.R2_gain, res.ddc.(k).MSE, dp.tau);
            end
            if isfield(res, 'avalanches') && isfield(res.avalanches, k)
                av = res.avalanches.(k);
                if isfield(av, 'stats')
                    st_a = av.stats;
                    fprintf('    Avalanches : n = %d (th=%.2f) | chi = %.2f | tau = %.2f | alpha = %.2f | DCC = %.2f | sigma = %.3f (cont=%.3f)\n', ...
                        st_a.count, av.theta, st_a.chi, st_a.tau, st_a.alpha, st_a.DCC, ...
                        st_a.branching_sigma, st_a.branching_sigma_cont);
                else
                    fprintf('    Avalanches : n = %d | theta = %.2f\n', numel(av.sizes), av.theta);
                end
            end
        end
    end
end