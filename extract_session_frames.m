function [frames_awake, frames_anesth, frames_recovery] = extract_session_frames(T, mouse_id, drug_condition)
% EXTRACT_SESSION_FRAMES - Extracts 1-based frame bounds for awake, anesthesia,
% and 6-hour recovery windows using intersection of Analysis and Quiet periods.

    if isnumeric(T.Mouse)
        mouse_mask = (T.Mouse == str2double(mouse_id));
    else
        mouse_mask = strcmp(string(T.Mouse), string(mouse_id));
    end
    T_mouse = T(mouse_mask, :);

    switch lower(char(drug_condition))
        case {'isoflurane', 'iso'}
            csv_cond = 'iso';  rec_cond = 'rec360';
        case 'mmf'
            csv_cond = 'mmf';  rec_cond = 'post360';
        case 'keta'
            csv_cond = 'keta'; rec_cond = 'keta360';
        otherwise
            error('Unsupported drug condition "%s".', string(drug_condition));
    end

    drug_idx = find(strcmpi(string(T_mouse.Condition), csv_cond), 1);
    rec_idx  = find(strcmpi(string(T_mouse.Condition), rec_cond), 1);

    if isempty(drug_idx) || drug_idx < 2
        error('Could not find "%s" (or preceding awake row) for Mouse %s.', csv_cond, mouse_id);
    end
    if isempty(rec_idx)
        error('Could not find 6-hour recovery label "%s" for Mouse %s.', rec_cond, mouse_id);
    end

    frames_awake    = get_clipped_window(T_mouse(drug_idx - 1, :));
    frames_anesth   = get_clipped_window(T_mouse(drug_idx, :));
    frames_recovery = get_clipped_window(T_mouse(rec_idx, :));

    fprintf('  -> Extracted Bounds | Awake: [%d, %d] | %s: [%d, %d] | Recovery (6h): [%d, %d]\n', ...
        frames_awake(1), frames_awake(2), upper(csv_cond), ...
        frames_anesth(1), frames_anesth(2), frames_recovery(1), frames_recovery(2));
end

function bounds = get_clipped_window(row)
    max_frames  = 5000;
    ap          = parse_range(string(row.("Analysis period")));
    qp          = parse_range(string(row.("Quiet periods")));
    rec_len     = row.("Recording length");
    start_frame = row.("Starting frame"); % 0-based from Suite2p/Python

    if ~isempty(ap) && ~isempty(qp)
        a = max(ap(1), qp(1));
        b = min(ap(2), qp(2));
        if b > a
            a0 = a; b0 = b;
        else
            a0 = ap(1); b0 = ap(2);
        end
    elseif ~isempty(qp)
        a0 = qp(1);
        b0 = min(qp(2), qp(1) + max_frames);
    elseif ~isempty(ap)
        a0 = ap(1);
        b0 = ap(2);
    else
        a0 = 0;
        b0 = min(max_frames, rec_len);
    end

    global_start = start_frame + a0 + 1;
    global_end   = start_frame + b0;

    if (global_end - global_start) < 300
        warning('Clipped window for condition %s is < 300 frames (%d). Analysis may be unstable.', ...
            string(row.Condition), global_end - global_start + 1);
    end
    bounds = [global_start, global_end];
end

function rng = parse_range(str_val)
    rng = [];
    if ismissing(str_val) || str_val == "NaN" || str_val == ""
        return;
    end
    parts = split(str_val, ',');
    if numel(parts) == 2
        rng = [str2double(parts(1)), str2double(parts(2))];
    end
end