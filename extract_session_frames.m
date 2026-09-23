% extract_session_frames.m
function [frames_awake, frames_anesth, frames_recovery] = extract_session_frames(T, mouse_id, drug_condition)
    % Extracts session frames using strict intersection of Analysis and Quiet periods.
    
    if isnumeric(T.Mouse)
        mouse_mask = (T.Mouse == str2double(mouse_id));
    else
        mouse_mask = strcmp(string(T.Mouse), string(mouse_id));
    end
    T_mouse = T(mouse_mask, :);
    
    if strcmpi(drug_condition, 'isoflurane') || strcmpi(drug_condition, 'iso')
        csv_cond = 'iso';
        rec_cond = 'rec360';    
    elseif strcmpi(drug_condition, 'MMF') || strcmpi(drug_condition, 'mmf')
        csv_cond = 'mmf';
        rec_cond = 'post360';   
    elseif strcmpi(drug_condition, 'keta')
        csv_cond = 'keta';
        rec_cond = 'keta360';   
    end
    
    % Find exact rows 
    drug_idx = find(strcmpi(string(T_mouse.Condition), csv_cond));
    rec_idx = find(strcmpi(string(T_mouse.Condition), rec_cond));
    
    if isempty(rec_idx)
        error('Could not find the 6-hour recovery label "%s" for Mouse %s.', rec_cond, mouse_id);
    end
    
    awake_idx = drug_idx - 1;
    
    % Extract bounded windows using the Python-equivalent logic
    frames_awake    = get_clipped_window(T_mouse(awake_idx, :));
    frames_anesth   = get_clipped_window(T_mouse(drug_idx, :));
    frames_recovery = get_clipped_window(T_mouse(rec_idx, :));
    
    fprintf('  -> Extracted Bounds | Awake: [%d, %d] | %s: [%d, %d] | Recovery (6h): [%d, %d]\n', ...
        frames_awake(1), frames_awake(2), upper(csv_cond), frames_anesth(1), frames_anesth(2), frames_recovery(1), frames_recovery(2));
end

% --- SUB-FUNCTION: Crap and Intersect Windows ---
function bounds = get_clipped_window(row)
    max_frames = 5000;
    
    % Safely extract strings
    ap_str = string(row.("Analysis period"));
    qp_str = string(row.("Quiet periods"));
    rec_len = row.("Recording length");
    start_frame = row.("Starting frame"); % Base 0 from python/suite2p
    
    % Parse ranges (returns empty if NaN or missing)
    ap = parse_range(ap_str);
    qp = parse_range(qp_str);
    
    a0 = 0; 
    b0 = min(max_frames, rec_len); % Default fallback
    
    % 1. Intersect Analysis and Quiet periods
    if ~isempty(ap) && ~isempty(qp)
        a = max(ap(1), qp(1));
        b = min(ap(2), qp(2));
        if b > a
            a0 = a; b0 = b;
        else
            a0 = ap(1); b0 = ap(2); % Fallback to just AP if they don't cleanly intersect
        end
    % 2. Only Quiet periods exist
    elseif ~isempty(qp)
        a0 = qp(1);
        b0 = min(qp(2), qp(1) + max_frames);
    % 3. Only Analysis periods exist
    elseif ~isempty(ap)
        a0 = ap(1);
        b0 = ap(2);
    end
    
    % Apply to global concatenated timeline (Adding 1 for MATLAB 1-based indexing)
    global_start = start_frame + a0 + 1;
    global_end = start_frame + b0; 
    
    % Enforce the 300-frame minimum failsafe
    if (global_end - global_start) < 300
        warning('Clipped window for condition %s is less than 300 frames. Analysis may be unstable.', string(row.Condition));
    end
    
    bounds = [global_start, global_end];
end

% --- SUB-FUNCTION: Parse CSV Strings ---
function rng = parse_range(str_val)
    rng = [];
    if ismissing(str_val) || str_val == "NaN" || str_val == ""
        return;
    end
    
    parts = split(str_val, ',');
    if length(parts) == 2
        rng = [str2double(parts(1)), str2double(parts(2))];
    end
end