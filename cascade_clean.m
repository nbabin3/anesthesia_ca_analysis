% get_events_scipy.m
function mask = cascade_clean(F_cascade, ev, thresh)
    % CASCADE_CLEAN - Returns a binary mask for the neurons with the most
    % reliable spike-extractions
    %
    % Inputs:
    %   F_cascade   (N x T)     : Cascade-extracted spiking probabilities
    %   ev          (N x T)     : Binarized extracted spikes
    %   thresh      (z-score)   : ceiling cutoff for valid neurons
    
    rates = mean(ev, 2);

    % estimate the neuron reliability
    x = (zscore(rates) + zscore(F_cascade)) / 2;

    % throw away least reliable neurons
    mask = x < thresh;

end