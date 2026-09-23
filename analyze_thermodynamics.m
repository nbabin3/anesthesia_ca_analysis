% analyze_thermodynamics.m
function [E_time_series, specific_heat, energy_pdf, energy_bins, energy_bin_edges] = analyze_thermodynamics(S_matrix, J, h)
    % Calculates the Hamiltonian Energy and Specific Heat for a given state matrix
    % Inputs:
    %   S_matrix : N_cells x T matrix of spins {-1, 1} (Empirical or Simulated)
    %   J        : N_cells x N_cells functional connectivity matrix
    %   h        : N_cells x 1 bias vector
    
    N = size(S_matrix, 1);
    T = size(S_matrix, 2);
    
    % 1. Calculate Hamiltonian Energy for every time bin
    % E_h = 1xT vector of bias energies
    E_h = -(h' * S_matrix); 
    
    % E_J = 1xT vector of interaction energies
    % (S .* (J*S) multiplies each spin by its local field, sum adds them up)
    % We multiply by 0.5 because J is symmetric and we don't want to double-count
    E_J = -0.5 * sum(S_matrix .* (J * S_matrix), 1); 
    
    % Total Energy over time
    E_time_series = E_h + E_J;
    
    % 2. Calculate Specific Heat (Variance of Energy normalized by N)
    specific_heat = var(E_time_series) / N;
    
    % 3. Calculate the Probability Distribution of Energies (The Landscape)
    % num_bins = 100;
    
    % dynamically calculate optimal bin count using the Freedman-Diaconis rule
    iqr_E = iqr(E_time_series);
    if iqr_E > 0
        bin_width = 2 * iqr_E / (T^(1/3));
        num_bins = ceil((max(E_time_series) - min(E_time_series)) / bin_width);
        
        % bound the bins to ensure smooth plotting without oscillation artifacts
        num_bins = min(50, max(15, num_bins));
    else
        num_bins = 15; % fallback for highly invariant trapped states
    end
    
    [counts, edges] = histcounts(E_time_series, num_bins, 'Normalization', 'pdf');
    
    % Get the center of each bin for plotting
    energy_bins = edges(1:end-1) + diff(edges)/2;
    energy_pdf = counts;
    energy_bin_edges = edges;
end