%% hadamard_spontaneous_impact.m
%
% How does spontaneous activity increase the number of Hadamard patterns
% needed for reliable connectivity detection?
%
% PROBLEM
%   Spontaneous events are indistinguishable from evoked responses.
%   They add variance to the response estimate that does NOT average down
%   like Gaussian noise — it has the same temporal shape as real responses,
%   so matched filtering does not reject it.
%
%   Effective noise per pattern = sqrt(sigma_meas^2 + sigma_spont^2)
%   where sigma_spont depends on spontaneous rate, event amplitude,
%   and response window length.
%
% RESULT
%   N_required scales as (sigma_eff / sigma_meas)^2 * N_no_spont
%   — more spontaneous activity -> more patterns needed, quadratically.
%
% PARAMETERS TO SWEEP
%   spont_rate_hz   : spontaneous firing rate (Hz) — main variable
%   spont_amplitude : mean amplitude of spontaneous event (dF/F units)
%   T_post          : response window (s)
%   fps             : frame rate

clear; close all; clc;

%% ── PARAMETERS ───────────────────────────────────────────────────────────────
img_dims          = [160, 800];
block_size_coarse = 64;   % px
block_size_fine   = 16;   % px
D_max_px    = 40;
shift_seed  = 42;
fps         = 500;
noise_sigma = 1.0;         % measurement noise per frame (normalised)
conn_thresh = 0.1;         % weakest connection to detect
alpha       = 0.01;        % false positive rate

% Spontaneous rate sweep (Hz) — the main variable
spont_rates = [0 0.01 0.05 0.1 0.2 0.5 1.0 2.0 5.0];

% Spontaneous event amplitude (same units as noise_sigma)
% 1.0 = event is same amplitude as 1 frame of noise
% typical range: 0.5 (weak) to 5.0 (strong)
spont_amplitude = 2.0;

% Kernels
kern_names  = {'voltage','psp','calcium_fast','calcium_slow'};
kern_labels = {'Voltage','PSP','Calcium fast','Calcium slow'};
kern_colors = [0.84 0.38 0.12;
               0.18 0.63 0.35;
               0.40 0.60 1.00;
               0.12 0.28 0.70];
kern_params = [0.001 0.005 0.05;
               0.010 0.100 0.50;
               0.050 0.400 2.00;
               0.080 0.800 3.00];

% Pattern counts to sweep for spatial analysis
n_sweep = [16 32 64 96 128 192 256 384 512];

%% ── BUILD KERNELS ────────────────────────────────────────────────────────────
dt      = 1/fps;
kernels = cell(1, numel(kern_names));
T_eff_0 = zeros(1, numel(kern_names));   % T_eff without spontaneous activity

for ki = 1:numel(kern_names)
    t     = 0:dt:kern_params(ki,3);
    k_raw = (1-exp(-t/kern_params(ki,1))) .* exp(-t/kern_params(ki,2));
    kernels{ki}  = k_raw / norm(k_raw);   % normalised for projection
    T_eff_0(ki)  = sum(k_raw)^2 / sum(k_raw.^2);   % effective timepoints
end

%% ── HADAMARD MATRICES ────────────────────────────────────────────────────────
fprintf('Building Hadamard system...\n');
[~, scale_info, ~] = hadamard_multiscale_optimised( ...
    img_dims, block_size_coarse, block_size_fine, [], D_max_px, shift_seed);
n_scales   = numel(scale_info);
n_blocks_s = cellfun(@(s) s.n_blocks, scale_info);
fprintf('  %d scales: %s px\n\n', n_scales, num2str(cellfun(@(s) s.block_size, scale_info)));

% Reconstruction error vs N (spatial, independent of spontaneous activity)
% Reconstruction error per scale
recon_err = nan(n_scales, numel(n_sweep));
for s = 1:n_scales
    si_s = scale_info{s};
    H_o  = double(si_s.H_exp);
    H_sh = double(si_s.H_exp_shift_eff);
    nb   = si_s.n_blocks;
    for k = 1:numel(n_sweep)
        N = n_sweep(k);
        M = [H_o(1:min(N,size(H_o,1)),:); H_sh(1:min(N,size(H_sh,1)),:)];
        Mp = pinv(M);
        recon_err(s,k) = max(abs(Mp*M - eye(nb)), [], 'all');
    end
end
fprintf('Spatial conditioning per scale:\n');
for s = 1:n_scales
    n_ok = n_sweep(find(recon_err(s,:) < 0.1, 1));
    if isempty(n_ok), n_ok_str = '>512'; else, n_ok_str = num2str(n_ok); end
    fprintf('  %d px (%d blocks): spatial OK at N=%s\n', ...
            scale_info{s}.block_size, n_blocks_s(s), n_ok_str);
end
fprintf('\n');

%% ── SPONTANEOUS NOISE MODEL ──────────────────────────────────────────────────
% For each response window, spontaneous events contribute extra variance.
%
% Expected number of spontaneous events in window T_post:
%   lambda = spont_rate * T_post
%
% Each event has amplitude A_spont and the same kernel shape as evoked.
% When projected through the matched filter, a spontaneous event at time t0
% contributes amplitude A_spont * overlap(kernel, kernel_shifted_by_t0).
%
% For simplicity (and conservatively): assume spontaneous events can occur
% anywhere in the window and contribute their full amplitude to the estimate.
% Variance from spontaneous activity per trial:
%   sigma_spont^2 = lambda * (A_spont * ||kernel||)^2
%                 = spont_rate * T_post * A_spont^2
% (Poisson process: variance = mean * amplitude^2, kernel is normalised so
%  each event contributes A_spont^2 to the variance of the amplitude estimate)
%
% Effective noise:
%   sigma_eff^2 = sigma_meas^2 / T_eff + sigma_spont^2
%
% Required patterns:
%   N_required = (z * sigma_eff / conn_thresh)^2

z = norminv(1 - alpha/2);
N_baseline = ceil((z * noise_sigma / conn_thresh)^2);
fprintf('Baseline (no spont, scalar): N = %d\n\n', N_baseline);

% Compute sigma_spont and N_required for each kernel x spont_rate
% Results: n_kern x n_spont_rates
N_req   = zeros(numel(kern_names), numel(spont_rates));
T_eff_s = zeros(numel(kern_names), numel(spont_rates));   % effective T_eff with spont
noise_inflation = zeros(numel(kern_names), numel(spont_rates));

for ki = 1:numel(kern_names)
    T_post = kern_params(ki,3);
    for si_idx = 1:numel(spont_rates)
        r = spont_rates(si_idx);
        lambda = r * T_post;   % expected events in window

        % Variance of matched filter estimate
        sigma_meas_sq  = noise_sigma^2 / T_eff_0(ki);  % measurement noise after MF
        sigma_spont_sq = lambda * spont_amplitude^2;    % spontaneous contribution

        sigma_eff = sqrt(sigma_meas_sq + sigma_spont_sq);

        N_req(ki, si_idx) = ceil((z * sigma_eff / conn_thresh)^2);

        % Effective T_eff degraded by spontaneous activity
        T_eff_s(ki, si_idx) = noise_sigma^2 / sigma_eff^2;

        % Inflation factor vs no-spont case
        noise_inflation(ki, si_idx) = sigma_eff / sqrt(sigma_meas_sq);
    end
end

%% ── PRINT TABLE ──────────────────────────────────────────────────────────────
fprintf('=== Patterns required vs spontaneous rate ===\n');
fprintf('(spont_amplitude = %.1f, conn_thresh = %.2f)\n\n', ...
        spont_amplitude, conn_thresh);

for ki = 1:numel(kern_names)
    fprintf('%s:\n', kern_labels{ki});
    fprintf('  %-10s  %-12s  %-12s  %-12s\n', ...
            'Rate(Hz)', 'N_patterns', 'vs_no_spont', 'T_eff_eff');
    fprintf('  %s\n', repmat('-',1,50));
    for si_idx = 1:numel(spont_rates)
        fprintf('  %-10.3f  %-12d  %-12.1fx  %-12.1f\n', ...
                spont_rates(si_idx), N_req(ki,si_idx), ...
                N_req(ki,si_idx)/N_req(ki,1), T_eff_s(ki,si_idx));
    end
    fprintf('\n');
end

%% ── FIGURES ──────────────────────────────────────────────────────────────────

% Figure 1: patterns required vs spont rate, all kernels
figure('Name','Spontaneous activity impact','Units','normalized', ...
       'Position',[0.03 0.08 0.92 0.80]);

subplot(2,3,1);
for ki = 1:numel(kern_names)
    semilogy(spont_rates, N_req(ki,:), 'o-', 'Color', kern_colors(ki,:), ...
             'LineWidth',2,'MarkerSize',5,'MarkerFaceColor',kern_colors(ki,:), ...
             'DisplayName', kern_labels{ki}); hold on;
end
yline(N_baseline,'k--','LineWidth',1,'HandleVisibility','off');
text(spont_rates(2), N_baseline*1.3,'scalar baseline','FontSize',7,'Color',[0.4 0.4 0.4]);
xlabel('Spontaneous rate (Hz)');
ylabel('Patterns needed (log)');
title('Patterns required vs spont rate','FontWeight','normal');
legend('Location','northwest','FontSize',8);
grid on; box on;

% Figure 2: noise inflation factor vs spont rate
subplot(2,3,2);
for ki = 1:numel(kern_names)
    plot(spont_rates, noise_inflation(ki,:), 'o-', 'Color', kern_colors(ki,:), ...
         'LineWidth',2,'MarkerSize',5,'MarkerFaceColor',kern_colors(ki,:), ...
         'DisplayName', kern_labels{ki}); hold on;
end
yline(1,'k--','LineWidth',0.8,'Alpha',0.5,'HandleVisibility','off');
xlabel('Spontaneous rate (Hz)');
ylabel('Noise inflation factor');
title('Effective noise inflation from spontaneous activity','FontWeight','normal');
legend('Location','northwest','FontSize',8);
grid on; box on;

% Figure 3: effective T_eff degradation
subplot(2,3,3);
for ki = 1:numel(kern_names)
    plot(spont_rates, T_eff_s(ki,:)/T_eff_0(ki)*100, 'o-', ...
         'Color', kern_colors(ki,:), 'LineWidth',2,'MarkerSize',5, ...
         'MarkerFaceColor',kern_colors(ki,:),'DisplayName',kern_labels{ki}); hold on;
end
yline(100,'k--','LineWidth',0.8,'Alpha',0.5,'HandleVisibility','off');
yline(50,'k:','LineWidth',0.8,'Alpha',0.4,'HandleVisibility','off');
text(spont_rates(end)*0.5, 52,'50% of no-spont gain','FontSize',7,'Color',[0.5 0.5 0.5]);
xlabel('Spontaneous rate (Hz)');
ylabel('% of zero-spont T_{eff} retained');
title('Temporal gain degradation from spontaneous activity','FontWeight','normal');
legend('Location','southwest','FontSize',8);
ylim([0 110]); grid on; box on;

% Figure 4: patterns required vs spont rate, sweep of spont_amplitude
spont_amps  = [0.5 1.0 2.0 5.0];
amp_colors  = [0.7 0.7 0.7; 0.5 0.5 0.8; 0.2 0.4 0.8; 0.1 0.1 0.6];

subplot(2,3,4);
ki_ref = 1;   % voltage — most sensitive to spont (shortest window)
for ai = 1:numel(spont_amps)
    A = spont_amps(ai);
    T_post = kern_params(ki_ref,3);
    N_amp  = zeros(size(spont_rates));
    for si_idx = 1:numel(spont_rates)
        lambda = spont_rates(si_idx) * T_post;
        sigma_meas_sq  = noise_sigma^2 / T_eff_0(ki_ref);
        sigma_spont_sq = lambda * A^2;
        sigma_eff = sqrt(sigma_meas_sq + sigma_spont_sq);
        N_amp(si_idx) = ceil((z * sigma_eff / conn_thresh)^2);
    end
    semilogy(spont_rates, N_amp, 'o-', 'Color', amp_colors(ai,:), ...
             'LineWidth',2,'MarkerSize',5,'MarkerFaceColor',amp_colors(ai,:), ...
             'DisplayName', sprintf('A=%.1f', A)); hold on;
end
xlabel('Spontaneous rate (Hz)');
ylabel('Patterns needed (log)');
title(sprintf('Voltage kernel — effect of event amplitude'),'FontWeight','normal');
lg = legend('Location','northwest','FontSize',8);
title(lg,'Spont amplitude');
grid on; box on;

subplot(2,3,5);
ki_ref = 4;   % calcium slow — longest window, most spontaneous events
for ai = 1:numel(spont_amps)
    A = spont_amps(ai);
    T_post = kern_params(ki_ref,3);
    N_amp  = zeros(size(spont_rates));
    for si_idx = 1:numel(spont_rates)
        lambda = spont_rates(si_idx) * T_post;
        sigma_meas_sq  = noise_sigma^2 / T_eff_0(ki_ref);
        sigma_spont_sq = lambda * A^2;
        sigma_eff = sqrt(sigma_meas_sq + sigma_spont_sq);
        N_amp(si_idx) = ceil((z * sigma_eff / conn_thresh)^2);
    end
    semilogy(spont_rates, N_amp, 'o-', 'Color', amp_colors(ai,:), ...
             'LineWidth',2,'MarkerSize',5,'MarkerFaceColor',amp_colors(ai,:), ...
             'DisplayName', sprintf('A=%.1f', A)); hold on;
end
xlabel('Spontaneous rate (Hz)');
ylabel('Patterns needed (log)');
title('Calcium slow kernel — effect of event amplitude','FontWeight','normal');
lg = legend('Location','northwest','FontSize',8);
title(lg,'Spont amplitude');
grid on; box on;

% Figure 6: breakeven — at what spont rate does matched filter stop helping?
% Matched filter helps when N_matched(spont) < N_scalar(no_spont)
subplot(2,3,6);
for ki = 1:numel(kern_names)
    % matched filter with spont vs scalar with no spont
    ratio = N_req(ki,:) / N_baseline;
    plot(spont_rates, ratio, 'o-', 'Color', kern_colors(ki,:), ...
         'LineWidth',2,'MarkerSize',5,'MarkerFaceColor',kern_colors(ki,:), ...
         'DisplayName', kern_labels{ki}); hold on;
end
yline(1,'k--','LineWidth',1.5,'Alpha',0.7,'HandleVisibility','off');
text(spont_rates(end)*0.3, 1.05,'matched filter no longer helps','FontSize',7, ...
     'Color',[0.4 0.4 0.4]);
xlabel('Spontaneous rate (Hz)');
ylabel('N_{matched+spont} / N_{scalar baseline}');
title('Break-even: matched filter vs scalar baseline','FontWeight','normal');
legend('Location','northwest','FontSize',8);
ylim([0 3]); grid on; box on;

sgtitle(sprintf('%d Hz  |  spont amp=%.1f  |  threshold=%.2f  |  %d scales (%d-%d px)', ...
        fps, spont_amplitude, conn_thresh, n_scales, block_size_fine, block_size_coarse), ...
        'FontWeight','normal');