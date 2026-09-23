% plot_pairwise_comparisons.m
function plot_pairwise_comparisons(results)
    figure('Name', 'Pairwise Network Coactivity', 'Position', [100, 100, 1400, 600]);
    
    col_iso = [0, 114, 177]/255; col_mmf = [0, 159, 115]/255; col_keta = [214, 93, 0]/255;
    
    % Custom Blue-White-Red diverging colormap
    c1 = [0, 0.2, 0.8]; c2 = [1, 1, 1]; c3 = [0.8, 0, 0];
    cmap = [linspace(c1(1),c2(1),128)', linspace(c1(2),c2(2),128)', linspace(c1(3),c2(3),128)'; ...
            linspace(c2(1),c3(1),128)', linspace(c2(2),c3(2),128)', linspace(c2(3),c3(3),128)'];

    % --- Row 1: Isoflurane vs MMF ---
    Z1 = results.comparisons.iso_vs_mmf.Z_iso_awake;
    Z2 = results.comparisons.iso_vs_mmf.Z_iso_anesth;
    Z3 = results.comparisons.iso_vs_mmf.Z_mmf_awake;
    Z4 = results.comparisons.iso_vs_mmf.Z_mmf_anesth;

    subplot(2,4,1); imagesc(Z1); title('Iso-Day: Awake', 'Color', col_iso); clim([-1 1]); ylabel('Iso vs MMF', 'FontWeight', 'bold');
    subplot(2,4,2); imagesc(Z2); title('Iso-Day: Isoflurane', 'Color', col_iso); clim([-1 1]);
    subplot(2,4,3); imagesc(Z3); title('MMF-Day: Awake', 'Color', col_mmf); clim([-1 1]);
    ax4 = subplot(2,4,4); imagesc(Z4); title('MMF-Day: MMF', 'Color', col_mmf); clim([-1 1]); colorbar(ax4);

    % --- Row 2: Isoflurane vs Ketamine ---
    Z5 = results.comparisons.iso_vs_keta.Z_iso_awake;
    Z6 = results.comparisons.iso_vs_keta.Z_iso_anesth;
    Z7 = results.comparisons.iso_vs_keta.Z_keta_awake;
    Z8 = results.comparisons.iso_vs_keta.Z_keta_anesth;

    subplot(2,4,5); imagesc(Z5); title('Iso-Day: Awake', 'Color', col_iso); clim([-1 1]); ylabel('Iso vs Keta', 'FontWeight', 'bold');
    subplot(2,4,6); imagesc(Z6); title('Iso-Day: Isoflurane', 'Color', col_iso); clim([-1 1]);
    subplot(2,4,7); imagesc(Z7); title('Keta-Day: Awake', 'Color', col_keta); clim([-1 1]);
    ax8 = subplot(2,4,8); imagesc(Z8); title('Keta-Day: Ketamine', 'Color', col_keta); clim([-1 1]); colorbar(ax8);
    
    colormap(cmap);
end