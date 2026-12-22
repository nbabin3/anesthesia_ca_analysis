# anesthesia_ca_analysis

Network, statistical-mechanics, criticality, and directed-connectivity analysis pipeline for hippocampal CA1 calcium imaging and SUA electrophysiology during anesthesia transitions (Formozov et al., 2022, [doi:10.1038/s41597-022-01244-2](https://doi.org/10.1038/s41597-022-01244-2)).

## Quick Start

1. Download the dataset from [doi:10.12751/g-node.lkx6kk](https://doi.org/10.12751/g-node.lkx6kk) using DataLad (subdirectories under `Anesthesia_CA1/Anesthesia/calcium_imaging_transition_state/concatenated/`).
2. Extract CASCADE spike probabilities (Python):
   ```bash
   python3 get_events_cascade.py --mouse-id 8235 --sessions isoflurane MMF keta
   ```
3. Configure paths and model toggles in `cfg` at the top of `anesthesia_analysis.m`, then run `anesthesia_analysis` in MATLAB. Results are saved to `results_mouse_<id>.mat` in the mouse directory.
4. For single-unit electrophysiology comparison, run `anesthesia_ephys_analysis.m`.

## Repository Structure

| Module | Role |
|---|---|
| `anesthesia_analysis.m` | Master calcium imaging pipeline (awake, anesthesia, 6h recovery across drugs) |
| `anesthesia_ephys_analysis.m` | Companion SUA electrophysiology pipeline (binning, centered PCD RBM, exact RBM thermodynamics) |
| `get_events_cascade.py` | CLI Python script for CASCADE spike probability extraction |
| `preprocess_traces.m` | Loads Suite2p `.npy` files, filters ROIs, removes flatlines, subtracts neuropil |
| `extract_session_frames.m` | Parses metadata CSV and intersects Analysis & Quiet periods |
| `extract_events.m` | Unified event extractor (`cascade_peaks`, `cascade_discrete`, `zscore_peaks`, `oasis`) |
| `infer_discrete_spikes_fast.m` | Local-update MATLAB port of CASCADE discrete spike inference |
| `rebin_data.m` | Temporal downsampling (`binary`, `sum`, `mean`) |
| `evaluate_binary_model.m` | Standardized model evaluation (`fc`, `fc_indep`, connected `fc_cov`, `JS(P_K)`, rate/joint MAE) |
| `analyze_coactivity.m` | Pearson correlation and Fisher-Z connectivity |
| `analyze_avalanches.m` | Capek et al. (2023) avalanches with integer floor, weighted $\chi$, MLE $(\tau, \alpha)$, DCC, and Wilting-Priesemann branching ratio $\hat{\sigma}$ |
| `analyze_ising_model.m` / `simulate_ising_mcmc.m` | L2-regularized symmetric Pseudolikelihood Maximization (PLM) Ising model (L-BFGS + blocked CV) + incremental Glauber MCMC |
| `analyze_tree_ising.m` | Exact minimax-entropy Tree Ising model (Lynn et al., 2025) + exact ancestral sampling |
| `analyze_rbm.m` | Centered mini-batch PCD-5 RBM with momentum, sparse hidden init, and parallel-chain MCMC |
| `analyze_thermodynamics.m` | Ising (`{-1,1}` / `{0,1}`) & exact RBM free-energy landscapes, interaction specific heat $\Delta C$, and exact $O(N)$ Tree BP temperature sweeps $C(T)$ & $T^*$ |
| `analyze_ddc.m` | Per-neuron z-scored, Savitzky-Golay, ridge-regularized, cross-validated Nonlinear DDC (Chen et al., 2022) |
| `sort_network_hierarchy.m` / `align_rois_across_sessions.m` | Ward hierarchical ordering and cross-session ROI alignment |
| `plot_*.m`, `plot_utils.m`, `print_summary.m` | Standardized plotting suite and comprehensive text summary report |