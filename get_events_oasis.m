% get_events_oasis.m
function [events_binary, C_smoothed, C_denoised] = get_events_oasis(F_matrix, frame_rate)
    % GET_EVENTS_OASIS - Transient Extraction (Josselyn et al., 2024)
    % 
    % Inputs:
    %   F_matrix   : N_cells x T raw/neuropil-corrected calcium matrix
    %   frame_rate : Sampling rate in Hz (default: 30)
    
    if nargin < 2 || isempty(frame_rate), frame_rate = 30; end
    
    [N_cells, T_frames] = size(F_matrix);
    
    events_binary = zeros(N_cells, T_frames);
    C_denoised = zeros(N_cells, T_frames);

    k_thr = 1.96;    % dynamic noise threshold
    
    fprintf('   SESSION EVENT AND SPIKE EXTRACTION...\n')
    fprintf('       -> 1. Running OASIS Deconvolution to extract denoised traces...\n');
    
    % Step 1: Extract the 'c' denoised trace for all cells
    for i = 1:N_cells

        % Calcium trace for cell i
        y = double(F_matrix(i, :))'; 

        % Denoised caclium trace (c) and inferred spike vector (s)
        [c, s] = deconvolveCa(y, 'ar1', 'optimize_b', true, 'optimize_pars', true);

        C_denoised(i, :) = c';
        

        % Calculate local noise (median absolute deviation) and threshold 's' directly
        mad_noise = 1.4826 * median(abs(y - median(y)));    % scale 1.4826 for std
        dynamic_threshold = k_thr * mad_noise;              % K_THR = 2.0

        events_binary(i, s' > dynamic_threshold) = 1;

    end 

    % Step 2: Gaussian Smoothing (Sigma = 1 second)
    fprintf('       -> 2. Applying 1-second Gaussian smoothing to denoised traces...\n');
    sigma_frames = frame_rate;
    window_size = max(5, round(5 * sigma_frames));
    C_smoothed = smoothdata(C_denoised, 2, 'gaussian', window_size);
    
    % ****************************************************
    % JOSSELYN METHOD, EVENT EXTRACTION ONLY (NOT FIRING):
    % 
    % % Step 3: Pooled Standard Deviation Thresholding[cite: 8]
    % fprintf('  -> 3. Extracting transients via peak detection...\n');
    % % Pool all cells and timepoints to calculate the global session standard deviation[cite: 8]
    % pooled_std = std(C_smoothed(:)); 
    % c = 2;
    % 
    % for i = 1:N_cells
    % 
    %     if max(C_smoothed(i, :)) < pooled_std
    %         continue
    %     end
    % 
    %     % Find peaks whose height exceeds 1 standard deviation of the pooled fluorescence[cite: 8]
    %     [~, locs] = findpeaks(C_smoothed(i, :), 'MinPeakHeight', c*pooled_std);
    %     events_binary(i, locs) = 1;
    % end
end