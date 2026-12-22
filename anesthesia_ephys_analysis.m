% anesthesia_ephys_analysis.m
% Master script to load, bin, and analyze Formozov et al. (2022) SUA ephys data.

%% 1. Configuration
bin_size_ms   = 33; % Match ~30 Hz Ca2+ imaging resolution
data_dir      = '/Users/nilesbabin/Documents/Research/lab work/Leow Lab/anesthesia/Anesthesia_CA1/Anesthesia/electrophysiology/SUA/Isoflurane/1407/Spike Matrices';
drug          = 'isoflurane';
num_hidden    = 20;
max_epochs    = 150;
learning_rate = 0.01;

states     = {'awake', 'anesth', 'recovery'};
mat_files  = {'Matrix1.mat', 'Matrix2.mat', 'Matrix3.mat'};

results = struct();
fprintf('Loading and binning 1 ms SUA spike matrices (%d ms windows)...\n', bin_size_ms);

%% 2. Per-State Binning, Firing Rates, RBM & Exact RBM Free-Energy Thermodynamics
for st = 1:3
    sname = states{st};
    raw   = load(fullfile(data_dir, mat_files{st}));
    fn    = fieldnames(raw);
    ev    = rebin_data(raw.(fn{1}), 1000, bin_size_ms / 1000, 'binary');

    rates = mean(ev, 2) * (1000 / bin_size_ms);
    fprintf('  %-10s: %.3f Hz avg (N=%d, T=%d bins)\n', upper(sname), mean(rates), size(ev, 1), size(ev, 2));

    [W, a, b, H] = analyze_rbm(ev, num_hidden, max_epochs, learning_rate);

    % Exact RBM marginalized free energy F(v) = -a'*v - sum_k log(1 + exp(b_k + W(:,k)'*v))
    [E, C, pdf_E, bins_E, edges_E] = analyze_thermodynamics(ev, W, a, b, 'rbm');

    results.(drug).events.(sname) = ev;
    results.(drug).rates.(sname)  = rates;
    results.(drug).rbm.(sname)    = struct('W', W, 'a', a, 'b', b, 'H_probs', H);
    results.(drug).thermo.(sname) = struct('E', E, 'C', C, 'pdf_E', pdf_E, 'bins', bins_E, 'edges', edges_E);
end

%% 3. Visualize Thermodynamics
plot_thermodynamics(results, {drug});