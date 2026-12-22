function [events, aux] = extract_events(traces, method, opts)
% EXTRACT_EVENTS - Unified binary event/spike extraction from calcium or CASCADE traces.
%
% Inputs:
%   traces : N_cells x N_frames matrix (CASCADE probabilities, raw F, or z-scored F)
%   method : 'cascade_peaks' (default) | 'cascade_discrete' | 'zscore_peaks' | 'oasis'
%   opts   : Optional struct of method-specific parameters:
%              cascade_peaks    : .height (exp(-1)), .distance (10), .prominence (exp(-1))
%              cascade_discrete : .frame_rate (30), .smoothing (0.050)
%              zscore_peaks     : .threshold (1.0)
%              oasis            : .frame_rate (30), .k_thr (1.96)
%
% Outputs:
%   events : N_cells x N_frames binary {0, 1} event matrix
%   aux    : Optional struct with method-specific auxiliary outputs (e.g. OASIS denoised traces)

    if nargin < 2 || isempty(method), method = 'cascade_peaks'; end
    if nargin < 3 || isempty(opts), opts = struct(); end

    [N_cells, N_frames] = size(traces);
    events = zeros(N_cells, N_frames);
    aux = struct();

    switch lower(method)
        case 'cascade_peaks'
            h = get_opt(opts, 'height', exp(-1));
            d = get_opt(opts, 'distance', 10);
            p = get_opt(opts, 'prominence', exp(-1));

            w_state = warning('off', 'signal:findpeaks:largeMinPeakHeight');
            cleanup = onCleanup(@() warning(w_state));
            for i = 1:N_cells
                tr = traces(i, :);
                if max(tr, [], 'omitnan') >= h
                    [~, locs] = findpeaks(tr, ...
                        'MinPeakHeight', h, 'MinPeakDistance', d, 'MinPeakProminence', p);
                    events(i, locs) = 1;
                end
            end

        case 'zscore_peaks'
            thr = get_opt(opts, 'threshold', 1.0);
            traces = traces - mean(traces, 2);

            w_state = warning('off', 'signal:findpeaks:largeMinPeakHeight');
            cleanup = onCleanup(@() warning(w_state));
            for i = 1:N_cells
                tr = traces(i, :);
                if max(tr, [], 'omitnan') >= thr
                    [~, locs] = findpeaks(tr, 'MinPeakHeight', thr);
                    events(i, locs) = 1;
                end
            end

        case 'cascade_discrete'
            fps = get_opt(opts, 'frame_rate', 30);
            sm  = get_opt(opts, 'smoothing', 0.050);
            [approx, spike_times] = infer_discrete_spikes_fast(traces, fps, sm);
            for i = 1:N_cells
                st = spike_times{i};
                if ~isempty(st)
                    events(i, st(st >= 1 & st <= N_frames)) = 1;
                end
            end
            aux.approximations = approx;
            aux.spike_times = spike_times;

        case 'oasis'
            fps   = get_opt(opts, 'frame_rate', 30);
            k_thr = get_opt(opts, 'k_thr', 1.96);
            C_denoised = zeros(N_cells, N_frames);

            for i = 1:N_cells
                y = double(traces(i, :))';
                [c, s] = deconvolveCa(y, 'ar1', 'optimize_b', true, 'optimize_pars', true);
                C_denoised(i, :) = c';
                mad_noise = 1.4826 * median(abs(y - median(y)));
                events(i, s' > k_thr * mad_noise) = 1;
            end
            window_size = max(5, round(5 * fps));
            aux.C_denoised = C_denoised;
            aux.C_smoothed = smoothdata(C_denoised, 2, 'gaussian', window_size);

        otherwise
            error('extract_events: Unknown method "%s".', method);
    end
end

function val = get_opt(s, field, default_val)
    if isfield(s, field) && ~isempty(s.(field))
        val = s.(field);
    else
        val = default_val;
    end
end
