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
                fprintf('    Ising (PLM): fc = %.4f | fc_cov = %.4f | fc_indep = %.4f | JS(P_K) = %.4f | K=%d L2=%.3f (edges=%.1f%%, N_act=%d)\n', ...
                    isg.fc, isg.fc_cov, res.validation.(k).R_ee_mm, isg.js_pk, ...
                    p.top_K, p.lambda_L2, 100 * p.edge_density, p.n_active);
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
                fprintf('    Thermo PLM : C = %.4f (C_ind = %.4f, dC = %+.4f)\n', ...
                    th.C, th.C_indep, th.delta_C);
            end
            if isfield(res, 'thermo_tree') && isfield(res.thermo_tree, k)
                tt = res.thermo_tree.(k);
                if isfinite(tt.T_star_excess)
                    tex_str = sprintf('%.2f', tt.T_star_excess);
                else
                    tex_str = 'N/A';
                end
                fprintf('    Thermo Tree: C_emp = %.4f | C_ex(T=1) = %.4f | C_ind = %.4f | dC = %+.4f | T* = %.2f (T*_ex = %s)\n', ...
                    tt.C, tt.C_exact_T1, tt.C_indep, tt.delta_C, tt.T_star, tex_str);
            end
            if isfield(res, 'thermo_rbm') && isfield(res.thermo_rbm, k)
                trb = res.thermo_rbm.(k);
                fprintf('    Thermo RBM : C = %.4f (C_ind = %.4f, dC = %+.4f)\n', ...
                    trb.C, trb.C_indep, trb.delta_C);
            end
            if isfield(res, 'ddc') && isfield(res.ddc, k)
                dp = res.ddc.(k).params;
                fprintf('    Directed   : Held-Out R^2 = %.4f (self=%.4f, cross-gain=%+.4f) | MSE = %.4f\n', ...
                    res.ddc.(k).R2, dp.R2_self, dp.R2_gain, res.ddc.(k).MSE);
            end
            if isfield(res, 'avalanches') && isfield(res.avalanches, k)
                av = res.avalanches.(k);
                if isfield(av, 'stats')
                    sa = av.stats;
                    fprintf('    Avalanches : n=%d (th=%.2f) | chi=%.2f | tau=%.2f(xm=%g) | alpha=%.2f(xm=%g) | DCC=%.2f | sig=%.3f(%.0fms) cont=%.3f(%.0fms)\n', ...
                        sa.count, av.theta, sa.chi, sa.tau, sa.tau_xmin, sa.alpha, sa.alpha_xmin, ...
                        sa.DCC, sa.branching_sigma, sa.tau_mr_ms, sa.branching_sigma_cont, sa.tau_mr_cont_ms);
                else
                    fprintf('    Avalanches : n = %d | theta = %.2f\n', numel(av.sizes), av.theta);
                end
            end
        end
    end
end