# anesthesia_ca_analysis

Multi-mouse statistical-mechanics, criticality, directed-connectivity, and hybrid LIF Spiking Neural Network (SNN) analysis pipeline for hippocampal CA1 calcium imaging and SUA electrophysiology during anesthesia transitions (Formozov et al., 2022, [doi:10.1038/s41597-022-01244-2](https://doi.org/10.1038/s41597-022-01244-2)).

## Quick Start

1. Clone the DataLad dataset from [doi:10.12751/g-node.lkx6kk](https://doi.org/10.12751/g-node.lkx6kk). Both Python (`get_events_cascade.py`) and MATLAB (`anesthesia_analysis.m`) **automatically detect git-annex phantom symlinks and run `datalad get`** on only the required Suite2p `.npy` files (`F`, `Fneu`, `iscell`, `stat`) and metadata CSV—never downloading huge raw imaging videos.
2. Extract CASCADE spike probabilities (auto-fetches phantom `.npy` files and skips already-processed sessions unless `--force` is passed):
   ```bash
   # Single mouse
   python3 get_events_cascade.py --mouse-id 8235

   # Full cohort auto-discovery (fetches phantom files automatically)
   python3 get_events_cascade.py --all-mice
   ```
   *(Optional: pass `--datalad-cmd /path/to/datalad` if DataLad is in a custom environment, or `--drop-after` to drop fetched `.npy` files afterward.)*
3. Run `anesthesia_analysis` in MATLAB after setting `cfg.mode` at the top of `anesthesia_analysis.m`:
   - **Single mouse**: `cfg.mode = 'single'; cfg.mouse_ids = {'8235'};`
   - **Full cohort**: `cfg.mode = 'cohort'; cfg.mouse_ids = {};` (auto-discovers all mice present in `meta_recordings_transition_state.csv` and on disk; set `cfg.datalad_drop_after = true` to reclaim disk space after each mouse is cached).
4. For single-unit electrophysiology comparison, run `anesthesia_ephys_analysis.m`.

## Systematic Caching & Output Layout

Every run computes a deterministic 12-character SHA-256 fingerprint (`param_hash`) over all analysis-affecting parameters in `cfg`. Prior runs with identical parameters are loaded automatically unless `cfg.force_recompute = true`.

```text
<output_dir>/
  mice/
    mouse_<id>_<hash>.mat          # Full per-mouse results + metadata
    mouse_<id>_<hash>_meta.json    # Human-readable parameter & timestamp sidecar
  cohort/
    cohort_<hash>.mat              # Tidy table, pooled C(T) curves, LME results
    cohort_summary_<hash>.csv      # Analysis-ready CSV (mouse_id x drug x state)
  snn/
    snn_<hash>.mat                 # Cohort biophysical priors + per-mouse tuned SNNs
    snn_summary_<hash>.csv         # SNN benchmark & drug-perturbation parameters
```

## Repository Structure

| Module | Role |
|---|---|
| `anesthesia_analysis.m` | Master single-mouse / multi-mouse cohort orchestrator |
| `run_mouse_analysis.m` | Parameter-cached per-mouse analytical runner |
| `cache_utils.m` | SHA-256 parameter fingerprinting, cache I/O, and mouse discovery |
| `aggregate_cohort_results.m` | Tidy cohort table builder, pooled $C(T)$ curves, and `fitlme` mixed-effects stats |
| `anesthesia_ephys_analysis.m` | Companion SUA electrophysiology pipeline (binning, RBM, exact RBM thermodynamics) |
| `get_events_cascade.py` | Multi-mouse CLI CASCADE probability extractor (skips completed sessions) |
| `preprocess_traces.m` / `extract_session_frames.m` / `rebin_data.m` | Suite2p loading, neuropil subtraction, Analysis/Quiet clipping, and temporal rebinning |
| `extract_events.m` / `infer_discrete_spikes_fast.m` | Unified event extraction (`cascade_peaks`, `cascade_discrete`, `zscore_peaks`, `oasis`) |
| `evaluate_binary_model.m` | Standardized `fc`, `fc_indep`, connected `fc_cov`, `JS(P_K)`, and rate/joint error metrics |
| `analyze_ising_model.m` / `simulate_ising_mcmc.m` | Top-$K$ MI + MST constrained symmetric PLM Ising model (blocked CV) + incremental Glauber MCMC |
| `analyze_tree_ising.m` | Exact minimax-entropy Tree Ising model (Lynn et al., 2025) + exact ancestral sampling |
| `analyze_rbm.m` | SVD-initialized Adam Centered PCD-5 RBM + equilibrium bias calibration + parallel MCMC |
| `analyze_thermodynamics.m` | PLM Ising, Tree-Ising, and exact RBM free-energy landscapes, true $\Delta C$, and exact $O(N)$ BP $C(T)$ sweeps |
| `analyze_ddc.m` | Causal multi-lag Ridge VAR directed connectivity (`lagged_var` on 30 Hz CASCADE, plus optional legacy `ddc`) |
| `analyze_avalanches.m` | Capek avalanches with integer floor, KS-optimal discrete MLE $(\tau, \alpha)$, DCC, and profile-LS branching ratio $\hat{\sigma}$ / $\tau_{\text{MR}}$ |
| `simulate_snn.m` / `tune_cohort_snn.m` | Hybrid Sparse Recurrent + Low-Rank OU-Latent LIF SNN blending cohort pooled priors with individualized Empirical-Bayes tuning |
| `plot_*.m`, `plot_utils.m`, `print_summary.m` | Standardized single-mouse, cohort (`plot_cohort_summary`), and SNN (`plot_snn_results`) plotting suite |