% ephys_analysis_master.m
% Master script to load, bin, and analyze Formozov 2022 SUA electrophysiology data

%% 1. Configuration and Data Loading
% Define the target bin size to match your calcium imaging temporal resolution
% Calcium at 30 Hz = ~33.3 ms per frame. 
bin_size_ms = 33; 

% Set the path to the Spike Matrices directory
data_dir = '/Users/nilesbabin/Documents/Research/lab work/Leow Lab/anesthesia/Anesthesia_CA1/Anesthesia/electrophysiology/SUA/Isoflurane/1407/Spike Matrices'; 

fprintf('Loading split electrophysiology matrices...\n');

% Load the three separate matrices (Awake, Anesthesia, Recovery)[cite: 12]
% Using dynamic field extraction to bypass variable name uncertainty
m1 = load(fullfile(data_dir, 'Matrix1.mat'));
f1 = fieldnames(m1);
spikes_baseline = m1.(f1{1});

m2 = load(fullfile(data_dir, 'Matrix2.mat'));
f2 = fieldnames(m2);
spikes_anesthesia = m2.(f2{1});

m3 = load(fullfile(data_dir, 'Matrix3.mat'));
f3 = fieldnames(m3);
spikes_recovery = m3.(f3{1});

%% 2. Temporal Binning
fprintf('Binning 1 ms spike matrices into %d ms windows...\n', bin_size_ms);

ev_awake    = bin_spike_matrix(spikes_baseline, bin_size_ms);
ev_anesth   = bin_spike_matrix(spikes_anesthesia, bin_size_ms);
ev_recovery = bin_spike_matrix(spikes_recovery, bin_size_ms);

%% 3. First-Order Statistics (Ground Truth Firing Rates)
% Use these outputs to validate your OASIS SNR threshold
fprintf('\n--- Empirical Firing Rates (Hz) ---\n');

% Calculate spikes per second based on the binned frames
rate_aw  = mean(ev_awake, 2) * (1000 / bin_size_ms);
rate_an  = mean(ev_anesth, 2) * (1000 / bin_size_ms);
rate_rec = mean(ev_recovery, 2) * (1000 / bin_size_ms);

fprintf('Awake      : %.3f Hz avg\n', mean(rate_aw));
fprintf('Anesthesia : %.3f Hz avg\n', mean(rate_an));
fprintf('Recovery   : %.3f Hz avg\n', mean(rate_rec));

%% 4. RBM Training
num_hidden = 20;
max_iter = 500;
learning_rate = 0.05;

fprintf('\n--- Training RBMs ---\n');
[W_aw, a_aw, b_aw, ~]    = analyze_rbm(ev_awake, num_hidden, max_iter, learning_rate);
[W_an, a_an, b_an, ~]    = analyze_rbm(ev_anesth, num_hidden, max_iter, learning_rate);
[W_rec, a_rec, b_rec, ~] = analyze_rbm(ev_recovery, num_hidden, max_iter, learning_rate);

%% 5. Thermodynamic Analysis
fprintf('\n--- Calculating Thermodynamics ---\n');
% To use analyze_thermodynamics with an RBM, we approximate the pairwise 
% functional connectivity (J) by taking the inner product of the weight matrix.
J_aw  = W_aw * W_aw';   J_aw(logical(eye(size(J_aw)))) = 0;
J_an  = W_an * W_an';   J_an(logical(eye(size(J_an)))) = 0;
J_rec = W_rec * W_rec'; J_rec(logical(eye(size(J_rec)))) = 0;

results = struct();

% Explicitly set to 'isoflurane' to trigger the correct color in the plotting script
sessions = {'isoflurane'}; 

[~, C_aw, pdf_aw, bins_aw, ~]    = analyze_thermodynamics(ev_awake, J_aw, a_aw);
[~, C_an, pdf_an, bins_an, ~]    = analyze_thermodynamics(ev_anesth, J_an, a_an);
[~, C_rec, pdf_rec, bins_rec, ~] = analyze_thermodynamics(ev_recovery, J_rec, a_rec);

% Store in results struct for plot_thermodynamics
results.isoflurane.thermo.awake.C = C_aw;
results.isoflurane.thermo.awake.pdf_E = pdf_aw;
results.isoflurane.thermo.awake.bins = bins_aw;

results.isoflurane.thermo.anesth.C = C_an;
results.isoflurane.thermo.anesth.pdf_E = pdf_an;
results.isoflurane.thermo.anesth.bins = bins_an;

results.isoflurane.thermo.recovery.C = C_rec;
results.isoflurane.thermo.recovery.pdf_E = pdf_rec;
results.isoflurane.thermo.recovery.bins = bins_rec;

plot_thermodynamics(results, sessions);

%% --- SUB-FUNCTIONS ---
function binned_matrix = bin_spike_matrix(spike_matrix, bin_size)
    % BIN_SPIKE_MATRIX - Downsamples 1 ms ephys data to specified windows
    
    [N_cells, T_ms] = size(spike_matrix);
    num_bins = floor(T_ms / bin_size);
    
    % Truncate the end of the recording to make it evenly divisible
    spike_matrix = spike_matrix(:, 1:(num_bins * bin_size));
    
    % Reshape into a 3D matrix (N_cells x bin_size x num_bins) and sum
    reshaped_matrix = reshape(spike_matrix, N_cells, bin_size, num_bins);
    summed_bins = squeeze(sum(reshaped_matrix, 2));
    
    % Binarize: If 1 or more spikes occurred in the 33ms window, cap it at 1
    % This enforces the {0, 1} constraint required by the RBM and Ising models.
    binned_matrix = double(summed_bins > 0);
end