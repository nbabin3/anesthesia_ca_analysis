function rebinned = rebin_data(data, fps, bin_size, method)
% REBIN_DATA - Temporally downsamples N_cells x N_frames data into time bins.
%   method : 'binary' (default), 'sum', or 'mean'

    if nargin < 3 || isempty(bin_size), bin_size = 1; end
    if nargin < 4 || isempty(method), method = 'binary'; end

    frames_per_bin = max(1, round(fps * bin_size));
    [N_cells, N_frames] = size(data);
    num_bins = floor(N_frames / frames_per_bin);

    if num_bins < 1
        error('rebin_data: Recording length (%d frames) is shorter than one bin (%d frames).', ...
            N_frames, frames_per_bin);
    end

    data_reshaped = reshape(data(:, 1:(num_bins * frames_per_bin)), N_cells, frames_per_bin, num_bins);

    switch lower(method)
        case 'sum'
            rebinned_3d = sum(data_reshaped, 2);
        case 'binary'
            rebinned_3d = double(any(data_reshaped > 0, 2));
        otherwise
            rebinned_3d = mean(data_reshaped, 2);
    end

    rebinned = reshape(rebinned_3d, N_cells, num_bins);
end