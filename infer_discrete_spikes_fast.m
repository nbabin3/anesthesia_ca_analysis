function [approximations, spike_times] = infer_discrete_spikes_fast(spike_prob, sampling_rate, smoothing, varargin)
    % INFER_DISCRETE_SPIKES_FAST - local-update reimplementation of
    % cascade2p's infer_discrete_spikes (utils_discrete_spikes.py).
    %
    % WHY THE ORIGINAL IS SLOW (not a Python-vs-MATLAB issue):
    %   1. fill_up_APs() calls a FULL-ARRAY gaussian_filter and recomputes
    %      the FULL L1 error after every single candidate spike -- O(L)
    %      work just to test adding one spike.
    %   2. systematic_exploration() builds an explicit L x L matrix of
    %      pre-smoothed single-spike kernels and tests relocating every
    %      spike to every one of the L positions in the chunk -- O(L^2)
    %      time AND memory, per chunk, per neuron.
    % A line-for-line MATLAB port keeps both of these scalings. Since the
    % Gaussian kernel has negligible mass beyond ~4*sigma, this version
    % replaces every "add/remove/relocate a spike" operation with a LOCAL
    % update (touch only a small window) and tracks the L1 error
    % incrementally instead of summing over the whole trace each time.
    % That turns per-chunk cost from O(L^2) into roughly O(L*sigma) for
    % fill/prune passes and O(n_spikes * radius) for relocation, which is
    % the actual source of any speedup -- porting to MATLAB without this
    % change will not make it meaningfully faster.
    %
    % NOT A BYTE-IDENTICAL PORT. Same greedy accept/reject Monte Carlo
    % structure and the same target spike count (from the probability
    % mass), but relocation search is windowed rather than exhaustive, and
    % RNG draws won't line up with the Python version. VALIDATE against
    % cascade2p's infer_discrete_spikes on a handful of neurons (spike
    % count, L1 reconstruction error) before trusting this in your full
    % pipeline.
    %
    % INPUTS
    %   spike_prob    : N x T matrix of CASCADE continuous spike probabilities
    %   sampling_rate : Hz (matches the CASCADE model's config)
    %   smoothing     : seconds (matches the CASCADE model's config)
    %
    % NAME-VALUE OPTIONS
    %   'SearchRadius' : half-width (frames) of the local window searched
    %                    when relocating a spike (default: max(6*hw, 20),
    %                    hw = kernel half-width). Larger = closer to the
    %                    original's exhaustive search, slower. If your
    %                    validation run shows worse reconstruction than
    %                    the reference, widen this first.
    %
    % OUTPUTS
    %   approximations : N x T smoothed reconstruction (NaN where input was NaN)
    %   spike_times    : 1 x N cell array of inferred spike frame indices (1-based)

    p = inputParser;
    addParameter(p, 'SearchRadius', []);
    parse(p, varargin{:});
    radius_opt = p.Results.SearchRadius;

    smoothing_frames = smoothing * sampling_rate;
    hw = max(1, ceil(4 * smoothing_frames));
    kx = (-hw:hw);
    kernel = exp(-0.5 * (kx / smoothing_frames) .^ 2);
    kernel = kernel / sum(kernel);

    if isempty(radius_opt)
        radius = max(hw * 6, 20);
    else
        radius = radius_opt;
    end

    [N, T] = size(spike_prob);
    approximations = nan(N, T);
    spike_times = cell(1, N);

    for n = 1:N
        trace = spike_prob(n, :);
        nnan_idx = ~isnan(trace);
        if ~any(nnan_idx)
            spike_times{n} = [];
            continue
        end

        prob = trace(nnan_idx);
        L = numel(prob);
        first_valid = find(nnan_idx, 1, 'first');

        % --- divide_and_conquer: find active chunks, no toolbox needed ---
        support = prob > (0.03 / smoothing_frames);
        dil = conv(double(support), ones(1, 2 * hw + 1), 'same') > 0;
        edges = diff([0, dil, 0]);
        starts = find(edges == 1);
        ends   = find(edges == -1) - 1;

        approx = zeros(1, L);
        all_spikes = [];

        for k = 1:numel(starts)
            idx = starts(k):ends(k);
            [approx_chunk, spikes_chunk] = process_chunk(prob(idx), hw, kernel, radius);
            approx(idx) = approx_chunk;
            all_spikes = [all_spikes, (idx(1) - 1) + spikes_chunk]; %#ok<AGROW>
        end

        approximations(n, nnan_idx) = approx;
        spike_times{n} = sort(all_spikes) + (first_valid - 1);
    end
end

% ------------------------------------------------------------------
function [approx, spike_locs] = process_chunk(prob, hw, kernel, radius)
    L = numel(prob);
    approx = zeros(1, L);
    spike_locs = [];
    nb_spikes = sum(prob);

    [spike_locs, approx] = fill_up_local(prob, hw, kernel, nb_spikes, spike_locs, approx);
    [spike_locs, approx] = systematic_local(prob, hw, kernel, spike_locs, approx, radius);

    for jj = 1:5
        [spike_locs, approx] = prune_local(prob, hw, kernel, spike_locs, approx);
        nb_spikes = sum(prob) - sum(approx);
        [spike_locs, approx] = fill_up_local(prob, hw, kernel, nb_spikes, spike_locs, approx);
    end
    [spike_locs, approx] = systematic_local(prob, hw, kernel, spike_locs, approx, radius);
end

% ------------------------------------------------------------------
function [spike_locs, approx] = fill_up_local(prob, hw, kernel, nb_spikes, spike_locs, approx)
    L = numel(prob);
    if nb_spikes <= 0
        return
    end
    max_iter = max(1, round(nb_spikes * 20));
    recompute_every = max(1, ceil(nb_spikes / 10));
    cum_dist = [];
    counter = 0;

    while sum(approx) < nb_spikes && counter < max_iter
        if mod(counter, recompute_every) == 0
            resid = exp(prob - approx) - 1;
            cum_dist = cumsum(resid);
            denom = cum_dist(end);
            if denom == 0
                denom = eps;
            end
            cum_dist = cum_dist / denom;
        end
        [~, loc] = min(abs(cum_dist - rand()));

        err_delta = spike_err_delta(approx, prob, loc, hw, kernel, 1);
        if err_delta <= 0
            approx = commit_spike(approx, loc, hw, kernel, 1);
            spike_locs(end + 1) = loc; %#ok<AGROW>
        end
        counter = counter + 1;
    end
end

% ------------------------------------------------------------------
function [spike_locs, approx] = systematic_local(prob, hw, kernel, spike_locs, approx, radius)
    L = numel(prob);
    for si = 1:numel(spike_locs)
        old_loc = spike_locs(si);
        approx = commit_spike(approx, old_loc, hw, kernel, -1);   % pull it out

        candidates = max(1, old_loc - radius):min(L, old_loc + radius);
        deltas = zeros(size(candidates));
        for cj = 1:numel(candidates)
            deltas(cj) = spike_err_delta(approx, prob, candidates(cj), hw, kernel, 1);
        end
        [~, best_ix] = min(deltas);
        best_loc = candidates(best_ix);

        approx = commit_spike(approx, best_loc, hw, kernel, 1);
        spike_locs(si) = best_loc;
    end
end

% ------------------------------------------------------------------
function [spike_locs, approx] = prune_local(prob, hw, kernel, spike_locs, approx)
    keep = true(size(spike_locs));
    for si = 1:numel(spike_locs)
        d = spike_err_delta(approx, prob, spike_locs(si), hw, kernel, -1);
        if d < 0
            approx = commit_spike(approx, spike_locs(si), hw, kernel, -1);
            keep(si) = false;
        end
    end
    spike_locs = spike_locs(keep);
end

% ------------------------------------------------------------------
function err_delta = spike_err_delta(approx, prob, center, hw, kernel, sign_val)
    % L1 error change from adding (sign_val=+1) or removing (sign_val=-1)
    % a kernel-shaped spike at `center`, touching only a local window.
    L = numel(approx);
    lo = max(1, center - hw);
    hi = min(L, center + hw);
    k_lo = lo - (center - hw) + 1;
    k_hi = k_lo + (hi - lo);

    seg_before = approx(lo:hi);
    seg_after  = seg_before + sign_val * kernel(k_lo:k_hi);

    err_delta = sum(abs(prob(lo:hi) - seg_after)) - sum(abs(prob(lo:hi) - seg_before));
end

% ------------------------------------------------------------------
function approx = commit_spike(approx, center, hw, kernel, sign_val)
    L = numel(approx);
    lo = max(1, center - hw);
    hi = min(L, center + hw);
    k_lo = lo - (center - hw) + 1;
    k_hi = k_lo + (hi - lo);
    approx(lo:hi) = approx(lo:hi) + sign_val * kernel(k_lo:k_hi);
end