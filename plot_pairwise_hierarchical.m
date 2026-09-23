% plot_pairwise_hierarchical.m
function plot_pairwise_hierarchical(results)
    figure('Name', 'Pairwise Hierarchical Structure', 'Position', [150, 150, 1200, 600]);

    col_iso = [0, 114, 177]/255; col_mmf = [0, 159, 115]/255; col_keta = [214, 93, 0]/255;
    
    c1 = [0, 0.2, 0.8]; c2 = [1, 1, 1]; c3 = [0.8, 0, 0];
    cmap = [linspace(c1(1),c2(1),128)', linspace(c1(2),c2(2),128)', linspace(c1(3),c2(3),128)'; ...
            linspace(c2(1),c3(1),128)', linspace(c2(2),c3(2),128)', linspace(c2(3),c3(3),128)'];
    

    % --- Row 1: Isoflurane vs MMF ---
    Z_iso_mmf = results.comparisons.iso_vs_mmf.Z_iso_anesth;
    Z_mmf = results.comparisons.iso_vs_mmf.Z_mmf_anesth;
    iso_sort_idx_1 = sort_network_hierarchy(Z_iso_mmf);

    subplot(2,2,1); imagesc(Z_iso_mmf(iso_sort_idx_1, iso_sort_idx_1)); 
    title('Isoflurane (Self-Sorted)', 'Color', col_iso); clim([-1 1]); ylabel('Iso vs MMF', 'FontWeight', 'bold');
    
    ax2 = subplot(2,2,2); imagesc(Z_mmf(iso_sort_idx_1, iso_sort_idx_1)); 
    title('MMF (Isoflurane-Sorted)', 'Color', col_mmf); clim([-1 1]); colorbar(ax2);

    % --- Row 2: Isoflurane vs Ketamine ---
    Z_iso_keta = results.comparisons.iso_vs_keta.Z_iso_anesth;
    Z_keta = results.comparisons.iso_vs_keta.Z_keta_anesth;
    iso_sort_idx_2 = sort_network_hierarchy(Z_iso_keta);

    subplot(2,2,3); imagesc(Z_iso_keta(iso_sort_idx_2, iso_sort_idx_2)); 
    title('Isoflurane (Self-Sorted)', 'Color', col_iso); clim([-1 1]); ylabel('Iso vs Keta', 'FontWeight', 'bold');
    
    ax4 = subplot(2,2,4); imagesc(Z_keta(iso_sort_idx_2, iso_sort_idx_2)); 
    title('Ketamine (Isoflurane-Sorted)', 'Color', col_keta); clim([-1 1]); colorbar(ax4);
    
    colormap(cmap);
end