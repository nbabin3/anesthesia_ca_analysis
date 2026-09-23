% rebin_data.m
function rebinned = rebin_data(data, fps, bin_size, method)
    % REBIN_DATA - Temporally downsamples data into specified time bins
    
    if nargin < 3 || isempty(bin_size), bin_size = 1; end
    if nargin < 4 || isempty(method), method = 'binary'; end

    frames_per_bin = round(fps * bin_size);
    [N_cells, N_frames] = size(data);
    
    num_bins = floor(N_frames / frames_per_bin);
    
    data_trunc = data(:, 1:(num_bins * frames_per_bin));
    data_reshaped = reshape(data_trunc, N_cells, frames_per_bin, num_bins);
    
    % Apply the downsampling math along the frame dimension (dim 2)
    if strcmpi(method, 'sum')
        rebinned_3d = sum(data_reshaped, 2);
    elseif strcmpi(method, 'binary')
        % Cap the summed bin at 1 to preserve the {0, 1} Ising constraint
        rebinned_3d = double(sum(data_reshaped, 2) > 0);
    else
        rebinned_3d = mean(data_reshaped, 2);
    end
    
    rebinned = reshape(rebinned_3d, N_cells, num_bins);
end