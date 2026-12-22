function metrics = evaluate_binary_model(events_sim, events_emp)
% EVALUATE_BINARY_MODEL - Standardized validation metrics for binary {0, 1}
% generative neural network models (Ising, Tree-Ising, RBM).
%
% Outputs (struct):
%   fc       : Pearson r between raw simulated and empirical pairwise P(x_i=1, x_j=1)
%   fc_indep : Pearson r between independent null m_i*m_j and empirical P(x_i=1, x_j=1)
%   fc_cov   : Pearson r between connected pairwise covariances C_ij = P_ij - m_i*m_j
%   js_pk    : Jensen-Shannon divergence (bits) of population synchrony P(K = sum_i x_i)
%   mae_J    : Relative MAE of off-diagonal joint probabilities
%   mae_rate : Relative MAE of per-neuron firing rates
%   sim_prob, emp_prob : N x N joint firing probability matrices

    if min(events_sim(:)) < 0, events_sim = (events_sim + 1) / 2; end
    if min(events_emp(:)) < 0, events_emp = (events_emp + 1) / 2; end

    events_sim = double(events_sim > 0);
    events_emp = double(events_emp > 0);

    [N, T_sim] = size(events_sim);
    T_emp      = size(events_emp, 2);
    tri_idx    = triu(true(N), 1);

    m_sim    = mean(events_sim, 2);
    m_emp    = mean(events_emp, 2);
    sim_prob = (events_sim * events_sim') / T_sim;
    emp_prob = (events_emp * events_emp') / T_emp;

    % Connected covariances C_ij = <x_i x_j> - <x_i><x_j>
    cov_sim = sim_prob - (m_sim * m_sim');
    cov_emp = emp_prob - (m_emp * m_emp');
    ind_emp = m_emp * m_emp';

    p_sim_v = sim_prob(tri_idx);
    p_emp_v = emp_prob(tri_idx);
    c_sim_v = cov_sim(tri_idx);
    c_emp_v = cov_emp(tri_idx);

    metrics.fc       = safe_corr(p_sim_v, p_emp_v);
    metrics.fc_indep = safe_corr(ind_emp(tri_idx), p_emp_v);
    metrics.fc_cov   = safe_corr(c_sim_v, c_emp_v);
    metrics.mae_J    = mean(abs(p_sim_v - p_emp_v)) / max(mean(p_emp_v), eps);
    metrics.mae_rate = mean(abs(m_sim - m_emp)) / max(mean(m_emp), eps);

    % Population synchrony distribution P(K = sum_i x_i) -> JS divergence in bits
    K_sim = round(sum(events_sim, 1));
    K_emp = round(sum(events_emp, 1));
    K_max = max([K_sim, K_emp, 1]);
    edges = -0.5:1:(K_max + 0.5);

    pk_sim = histcounts(K_sim, edges, 'Normalization', 'probability');
    pk_emp = histcounts(K_emp, edges, 'Normalization', 'probability');
    pk_mid = 0.5 * (pk_sim + pk_emp);

    kl_s = sum(pk_sim(pk_sim > 0) .* log2(pk_sim(pk_sim > 0) ./ pk_mid(pk_sim > 0)));
    kl_e = sum(pk_emp(pk_emp > 0) .* log2(pk_emp(pk_emp > 0) ./ pk_mid(pk_emp > 0)));
    metrics.js_pk = 0.5 * (kl_s + kl_e);

    metrics.sim_prob = sim_prob;
    metrics.emp_prob = emp_prob;
end

function r = safe_corr(a, b)
    if std(a) < 1e-12 || std(b) < 1e-12
        r = 0;
    else
        r = corr(a(:), b(:), 'Type', 'Pearson');
    end
end
