function [ev_binned, spikes_fine, diag_info] = simulate_snn(W_sparse, W_lat, I_base, params, duration_sec, bin_size)
% SIMULATE_SNN - Simulates a sparse recurrent Leaky Integrate-and-Fire (LIF)
% spiking neural network with low-rank Ornstein-Uhlenbeck latent assembly drive.
%
% Dynamics (dt = 10 ms):
%   tau_m * dV/dt = -V + I_base + g_rec * (W_sparse * r) + g_lat * (W_lat * z) + noise
%   r(t+dt) = exp(-dt/tau_syn) * r(t) + s(t)
%   z(t+dt) = exp(-dt/tau_lat) * z(t) + sqrt(1 - exp(-2*dt/tau_lat)) * xi(t)
%
% Inputs:
%   W_sparse     : N x N sparse recurrent connectivity matrix (spectral radius ~ 1)
%   W_lat        : N x M low-rank assembly projection matrix (unit-norm columns)
%   I_base       : N x 1 per-neuron baseline excitability current
%   params       : Struct with fields .g_rec, .g_lat, .tau_lat, .sigma_noise
%                  (optional: .dt, .tau_m, .tau_syn, .tau_ref, .burn_in_sec)
%   duration_sec : Simulated duration to record in seconds (e.g. 166.6)
%   bin_size     : Output bin width in seconds to match Ca2+ evaluation (default: 0.1)

    if nargin < 6 || isempty(bin_size), bin_size = 0.1; end

    dt          = get_p(params, 'dt', 0.010);
    tau_m       = get_p(params, 'tau_m', 0.025);
    tau_syn     = get_p(params, 'tau_syn', 0.040);
    tau_ref     = get_p(params, 'tau_ref', 0.020);
    burn_in_sec = get_p(params, 'burn_in_sec', 5.0);

    g_rec       = get_p(params, 'g_rec', 0.4);
    g_lat       = get_p(params, 'g_lat', 0.4);
    tau_lat     = max(get_p(params, 'tau_lat', 0.15), dt);
    sigma_noise = get_p(params, 'sigma_noise', 0.35);

    N = numel(I_base);
    M = size(W_lat, 2);
    I_base = I_base(:);

    if ~issparse(W_sparse)
        W_sparse = sparse(W_sparse);
    end

    n_burn  = round(burn_in_sec / dt);
    n_rec   = max(10, round(duration_sec / dt));
    n_total = n_burn + n_rec;
    ref_steps = max(1, round(tau_ref / dt));

    alpha_v   = dt / tau_m;
    decay_syn = exp(-dt / tau_syn);
    decay_lat = exp(-dt / tau_lat);
    noise_lat = sqrt(max(1 - decay_lat^2, 0));
    noise_v   = sigma_noise * sqrt(alpha_v);

    V       = 0.2 * rand(N, 1);
    r       = zeros(N, 1);
    z       = zeros(M, 1);
    ref_cnt = zeros(N, 1);

    spikes_fine = false(N, n_rec);

    for t = 1:n_total
        % Ornstein-Uhlenbeck latent assembly drive
        if M > 0 && g_lat > 0
            z = decay_lat * z + noise_lat * randn(M, 1);
            I_lat = g_lat * (W_lat * z);
        else
            I_lat = 0;
        end

        % Sparse recurrent synaptic current
        if g_rec > 0 && nnz(W_sparse) > 0
            I_rec = g_rec * (W_sparse * r);
        else
            I_rec = 0;
        end

        % LIF membrane update with refractory period
        active_m = (ref_cnt == 0);
        V(active_m) = V(active_m) + alpha_v * (-V(active_m) + I_base(active_m) + ...
                      idx_add(I_rec, active_m) + idx_add(I_lat, active_m)) + ...
                      noise_v * randn(sum(active_m), 1);

        % Spike detection and reset
        spiked = (V >= 1.0) & active_m;
        V(spiked) = 0.0;
        ref_cnt = max(ref_cnt - 1, 0);
        ref_cnt(spiked) = ref_steps;

        % Soft lower floor to prevent extreme hyperpolarization drift
        V(V < -3.0) = -3.0;

        % Exponential synaptic trace update
        r = decay_syn * r + double(spiked);

        if t > n_burn
            spikes_fine(:, t - n_burn) = spiked;
        end
    end

    % Bin fine spikes to match empirical Ca2+ resolution
    fps_sim   = round(1 / dt);
    ev_binned = rebin_data(double(spikes_fine), fps_sim, bin_size, 'binary');

    if nargout >= 3
        diag_info = struct('dt', dt, 'fps_sim', fps_sim, ...
                           'mean_rate_hz', mean(sum(spikes_fine, 2) / duration_sec));
    end
end

function out = idx_add(vec, mask)
    if isscalar(vec)
        out = vec;
    else
        out = vec(mask);
    end
end

function v = get_p(s, field, default_val)
    if isfield(s, field) && ~isempty(s.(field))
        v = s.(field);
    else
        v = default_val;
    end
end
