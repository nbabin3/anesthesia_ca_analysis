% analyze_coactivity.m
function [R, Z] = analyze_coactivity(F_clean)
    % Calculates Pearson correlation and Fisher-corrected matrices
    R = corrcoef(F_clean'); 
    
    R(R >= 1) = 0.9999;
    R(R <= -1) = -0.9999;
    Z = atanh(R); 
    
    % Linear indexing avoids allocating an NxN logical matrix
    Z(1:size(Z,1)+1:numel(Z)) = NaN; 
end