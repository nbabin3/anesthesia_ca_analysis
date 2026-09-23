% simulate_ddc_network.m
function x_sim = simulate_ddc_network(W, T_frames, frame_rate, init, threshold, noise_std, tau)
    % Simulates continuous calcium dynamics using Euler integration

    % 1. Define independent defaults first
    if nargin < 5 || isempty(threshold), threshold = 0; end
    if nargin < 6 || isempty(noise_std), noise_std = 0.1; end
    if nargin < 7 || isempty(tau), tau = 0.4; end
    
    % 2. Define dependent defaults last
    if nargin < 4 || isempty(init)
        init = noise_std * randn(size(W, 1), 1) * sqrt(1/frame_rate); 
    end

    fprintf('       --> Simulating traces given DDC prediction of W...\n');

    N_cells = size(W, 1);
    dt = 1 / frame_rate;
    x_sim = zeros(N_cells, T_frames);
    
    x_sim(:, 1) = init;
    
    for t = 1:(T_frames - 1)
        R_x = max(x_sim(:, t) - threshold, 0);  % ReLU
        
        % Deterministic flow featuring explicit tau leak term
        dx = ((-x_sim(:, t) + W * R_x) / tau) * dt;
        
        stochastic_noise = noise_std * randn(N_cells, 1) * sqrt(dt);
        
        x_sim(:, t+1) = x_sim(:, t) + dx + stochastic_noise;
        
        % Hard biological bound: Calcium cannot drop below absolute zero
        % x_sim(x_sim(:, t+1) < 0, t+1) = 0; 
    end
end