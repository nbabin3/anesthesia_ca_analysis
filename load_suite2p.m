% load_suite2p.m
function [F, Fneu, iscell] = load_suite2p(suite2p_dir)
    % Reads Suite2p .npy outputs
    
    F_path = fullfile(suite2p_dir, 'F.npy');
    Fneu_path = fullfile(suite2p_dir, 'Fneu.npy');
    iscell_path = fullfile(suite2p_dir, 'iscell.npy');
    
    if ~isfile(F_path) || ~isfile(Fneu_path) || ~isfile(iscell_path)
        error('Required .npy files are missing in %s', suite2p_dir);
    end
    
    F = readNPY(F_path);
    Fneu = readNPY(Fneu_path);
    iscell = readNPY(iscell_path);
end