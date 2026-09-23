README.md

This pipeline analyzes the data collected by Formozov et al. (2022): https://doi.org/10.1038/s41597-022-01244-2.

The main execution script is anesthesia_analysis.m


1. Download the data from https://doi.org/10.12751/g-node.lkx6kk

2. The pipeline is currently set to analyze the mice in the subdirectories of 
        
    Anesthesia_CA1/Anesthesia/calcium_imaging_transition_state/concatenated/...


3. Use Datalad to download the relevant mouse subdirectories. 

4. First, use get_events_cascade.py to extract spiking probabilities from downloaded traces.

5. Use anesthesia_analysis.m to run all analyses. Results will be saved to the mouse subdirectory with the traces.