%% hadamard_temporal_reduction.m
%
% How many fewer Hadamard patterns are needed when you also exploit
% the temporal shape of the response (matched filter)?
%
% TWO STRATEGIES
%   Hadamard + scalar    — standard: summarise each pattern's response
%                          as mean dF/F in post-stim window
%
%   Hadamard + matched   — project each pattern's response trace onto
%                          a known kernel shape; SNR gain = sqrt(T_eff)
%
% COMBINED GAIN
%   N_matched = N_scalar / T_eff
%   where T_eff = sum(kernel^2) / noise_variance
%
% REQUIRES
%   hadamard_multiscale_optimised.m on MATLAB path

clear; close all; clc;

%% ── PARAMETERS ───────────────────────────────────────────────────────────────
img_dims          = [160, 800];
block_size_coarse = 64;   % px — coarsest scale
block_size_fine   = 16;   % px — finest scale (soma size)
D_max_px          = 40;
shift_seed        = 42;
fps               = 500;
noise_sigma       = 1.0;  % normalised — results are ratios
conn_thresh       = 0.1;
alpha             = 0.01;

n_sweep = [16 32 64 96 128 192 256 384 512];

%% ── STEP 1: Hadamard matrices (all scales) ───────────────────────────────────
fprintf('Building multiscale Hadamard system...\n');
[~, scale_info, ~] = hadamard_multiscale_optimised( ...
    img_dims, block_size_coarse, block_size_fine, [], D_max_px, shift_seed);
n_scales = numel(scale_info);
fprintf('  %d scales: %s px\n\n', n_scales, ...
        num2str(cellfun(@(s) s.block_size, scale_info)));

%% ── STEP 2: Kernels ──────────────────────────────────────────────────────────
dt = 1/fps;

kern_names  = {'voltage','psp','calcium_fast','calcium_slow'};
kern_labels = {'Voltage (Voltron)','PSP (iGluSnFR)','Calcium fast','Calcium slow (RCaMP)'};
kern_colors = [0.84 0.38 0.12;
               0.18 0.63 0.35;
               0.40 0.60 1.00;
               0.12 0.28 0.70];

% rise_s, decay_s, T_post_s
kern_params = [0.001 0.005 0.05;   % voltage
               0.010 0.100 0.50;   % psp
               0.050 0.400 2.00;   % calcium fast
               0.080 0.800 3.00];  % calcium slow

kernels = cell(1, numel(kern_names));
T_eff   = zeros(1, numel(kern_names));
for ki = 1:numel(kern_names)
    t     = 0 : dt : kern_params(ki,3);
    k_raw = (1 - exp(-t/kern_params(ki,1))) .* exp(-t/kern_params(ki,2));
    % T_eff = matched filter SNR gain vs scalar mean over same window.
    % = sum(k_raw.^2) / mean(k_raw)^2 / numel(k_raw)
    % Equivalently: ratio of matched-filter variance to mean-filter variance.
    % Do NOT use the normalised kernel — normalisation sets sum(k^2)=1 always.
    T_window  = numel(k_raw);
    T_eff(ki) = (sum(k_raw).^2) / (sum(k_raw.^2) * T_window) * T_window;
    % Simplifies to: T_eff = sum(k_raw)^2 / sum(k_raw^2)
    % This is the "effective number of independent samples" the matched filter
    % extracts relative to averaging all frames equally.
    T_eff(ki) = sum(k_raw)^2 / sum(k_raw.^2);
    kernels{ki} = k_raw / norm(k_raw);   % store normalised for projection use
end

fprintf('Temporal gain (T_eff) per kernel at %d Hz:\n', fps);
for ki = 1:numel(kern_names)
    fprintf('  %-24s  T_eff = %7.1f  ->  %.0fx fewer patterns\n', ...
            kern_labels{ki}, T_eff(ki), T_eff(ki));
end
fprintf('\n');

%% ── STEP 3: Reconstruction error vs N, per scale ────────────────────────────
% For each scale compute recon error as we add patterns from that scale only
recon_err   = nan(n_scales, numel(n_sweep));
n_blocks_s  = cellfun(@(s) s.n_blocks, scale_info);

for s = 1:n_scales
    si_s        = scale_info{s};
    H_o         = double(si_s.H_exp);
    H_sh        = double(si_s.H_exp_shift_eff);
    n_pat_o     = size(H_o,  1);
    n_pat_sh    = size(H_sh, 1);
    nb          = si_s.n_blocks;
    for k = 1:numel(n_sweep)
        N   = n_sweep(k);
        n_o = min(N, n_pat_o);
        n_s = min(N, n_pat_sh);
        M   = [H_o(1:n_o,:); H_sh(1:n_s,:)];
        Mp  = pinv(M);
        recon_err(s,k) = max(abs(Mp*M - eye(nb)), [], 'all');
    end
end

%% ── STEP 4: Required patterns ────────────────────────────────────────────────
z            = norminv(1 - alpha/2);
N_scalar_det = ceil((z * noise_sigma / conn_thresh)^2);
fprintf('Scalar baseline (detection): N = %d patterns needed\n', N_scalar_det);
fprintf('Spatial conditioning threshold per scale:\n');
for s = 1:n_scales
    n_ok = n_sweep(find(recon_err(s,:) < 0.1, 1));
    if isempty(n_ok), n_ok_str = '>512'; else, n_ok_str = num2str(n_ok); end
    fprintf('  Scale %d (%d px, %d blocks): spatial OK at N=%s\n', ...
            s, scale_info{s}.block_size, n_blocks_s(s), n_ok_str);
end
fprintf('\n');

%% ── FIGURE 1: kernels ────────────────────────────────────────────────────────
figure('Name','Response kernels','Units','normalized','Position',[0.02 0.55 0.44 0.38]);
for ki = 1:numel(kern_names)
    t_ms = (0:numel(kernels{ki})-1) * dt * 1000;
    plot(t_ms, kernels{ki}, 'LineWidth', 2, 'Color', kern_colors(ki,:), ...
         'DisplayName', kern_labels{ki}); hold on;
end
xlabel('Time after stim (ms)'); ylabel('Kernel (normalised)');
title('Matched filter kernels', 'FontWeight', 'normal');
legend('Location','northeast','FontSize',8);
xlim([0 200]);   % show first 200ms for all kernels
grid on; box on;

%% ── FIGURE 2: spatial conditioning + temporal gain ──────────────────────────
figure('Name','Spatial + temporal gains','Units','normalized', ...
       'Position',[0.48 0.55 0.50 0.38]);

subplot(1,2,1);
scale_colors = lines(n_scales);
for s = 1:n_scales
    semilogy(n_sweep, recon_err(s,:), 'o-', 'Color', scale_colors(s,:), ...
             'LineWidth',2,'MarkerSize',5,'MarkerFaceColor',scale_colors(s,:), ...
             'DisplayName', sprintf('%d px (%d blocks)', ...
             scale_info{s}.block_size, n_blocks_s(s))); hold on;
end
yline(0.1,'k--','LineWidth',0.9,'Alpha',0.5,'HandleVisibility','off');
text(n_sweep(2), 0.12,'acceptable','FontSize',7,'Color',[0.4 0.4 0.4]);
xlabel('N patterns (joint Hadamard)');
ylabel('Reconstruction error');
title('Spatial conditioning per scale','FontWeight','normal');
legend('Location','northeast','FontSize',7);
grid on; box on;

subplot(1,2,2);
b = bar(T_eff,'EdgeColor','none');
b.FaceColor = 'flat';  b.CData = kern_colors;
set(gca,'XTick',1:numel(kern_names),'XTickLabel',kern_labels,'XTickLabelRotation',20);
ylabel('T_{eff}'); 
title(sprintf('Temporal gain  |  %d Hz', fps),'FontWeight','normal');
for ki = 1:numel(kern_names)
    text(ki, T_eff(ki)+max(T_eff)*0.02, sprintf('%.0fx', T_eff(ki)), ...
         'HorizontalAlignment','center','FontSize',9,'FontWeight','bold');
end
grid on; box on;

%% ── FIGURE 3: N_required as continuous function of N patterns ────────────────
%
% Instead of a hard spatial threshold, incorporate recon_err directly into
% the effective noise.  Reconstruction error e means the recovered signal
% has extra variance:
%
%   sigma_eff^2 = sigma_meas^2/T_eff  +  (e * conn_thresh)^2
%
%   N_required(N) = (z * sigma_eff(N) / conn_thresh)^2
%
% Self-consistency: we want the N where N_required(N) <= N.
% Plot N_required vs N — crossing the diagonal y=x gives the solution.

n_kern = numel(kern_names);
% N_required(strategy, scale, sweep_idx)
%   strategy 1 = scalar, strategies 2..n_kern+1 = matched kernels
N_req_curve = nan(n_kern+1, n_scales, numel(n_sweep));

for s = 1:n_scales
    for k = 1:numel(n_sweep)
        e = recon_err(s,k);   % reconstruction error at this N

        % Scalar: T_eff = 1, full reconstruction error penalty
        sig2 = noise_sigma^2 / 1 + (e * conn_thresh)^2;
        N_req_curve(1, s, k) = ceil((z * sqrt(sig2) / conn_thresh)^2);

        for ki = 1:n_kern
            sig2 = noise_sigma^2 / T_eff(ki) + (e * conn_thresh)^2;
            N_req_curve(ki+1, s, k) = ceil((z * sqrt(sig2) / conn_thresh)^2);
        end
    end
end

% Find self-consistent solution: smallest N where N_required(N) <= N
N_solution = nan(n_kern+1, n_scales);
for strat = 1:n_kern+1
    for s = 1:n_scales
        curve = squeeze(N_req_curve(strat, s, :))';
        idx   = find(curve <= n_sweep, 1);
        if ~isempty(idx), N_solution(strat, s) = n_sweep(idx); end
    end
end

scale_labels = arrayfun(@(s) sprintf('%dpx\n(%d blk)', ...
    scale_info{s}.block_size, n_blocks_s(s)), 1:n_scales, 'UniformOutput',false);
all_colors = [0.3 0.3 0.3; kern_colors];
lbl_entries = [{'Scalar'}, kern_labels];

figure('Name','Patterns required: continuous','Units','normalized', ...
       'Position',[0.02 0.06 0.95 0.78]);

% ── Top row: N_required vs N per scale, one subplot per scale ─────────────────
for s = 1:n_scales
    subplot(2, n_scales, s);
    % Diagonal y=x reference line
    plot(n_sweep, n_sweep, 'k:', 'LineWidth',1.2, 'DisplayName','y=x (self-consistent)');
    hold on;
    for strat = 1:n_kern+1
        curve = squeeze(N_req_curve(strat, s, :))';
        plot(n_sweep, curve, 'o-', 'Color', all_colors(strat,:), ...
             'LineWidth',1.5,'MarkerSize',4,'MarkerFaceColor',all_colors(strat,:), ...
             'DisplayName', lbl_entries{strat});
    end
    % Mark solution points
    for strat = 1:n_kern+1
        if ~isnan(N_solution(strat,s))
            n_sol = N_solution(strat,s);
            plot(n_sol, n_sol, 'x', 'Color', all_colors(strat,:), ...
                 'MarkerSize',10,'LineWidth',2,'HandleVisibility','off');
        end
    end
    xlabel('N patterns acquired'); ylabel('N patterns needed');
    title(sprintf('%d px  (%d blocks)', scale_info{s}.block_size, n_blocks_s(s)), ...
          'FontWeight','normal');
    if s == 1, legend('Location','northwest','FontSize',6); end
    xlim([n_sweep(1) n_sweep(end)]); ylim([0 N_scalar_det*1.5]);
    grid on; box on;
    yline(N_scalar_det,'k--','LineWidth',0.8,'Alpha',0.4,'HandleVisibility','off');
    text(n_sweep(1)*1.1, N_scalar_det*1.05,'scalar det. limit','FontSize',6, ...
         'Color',[0.4 0.4 0.4]);
end

% ── Bottom row: solution N per scale, bar chart ────────────────────────────────
subplot(2, 1, 2);
bar_data = N_solution';   % n_scales x n_strat
b = bar(bar_data, 'grouped', 'EdgeColor','none');
for i = 1:n_kern+1
    b(i).FaceColor = all_colors(i,:);
end
set(gca,'XTick',1:n_scales,'XTickLabel',scale_labels);
ylabel('Patterns needed (self-consistent solution)');
title({'Minimum patterns for reliable connectivity detection per scale'; ...
       'x marks = no solution found within sweep range'}, 'FontWeight','normal');
legend(lbl_entries,'Location','northwest','FontSize',8,'NumColumns',2);
% Mark unsolved as text
for strat = 1:n_kern+1
    for s = 1:n_scales
        if isnan(N_solution(strat,s))
            text(s + (strat - (n_kern+2)/2)*0.12, max(n_sweep)*0.05, ...
                 '>512','FontSize',6,'Color',all_colors(strat,:), ...
                 'HorizontalAlignment','center','Rotation',90);
        end
    end
end
grid on; box on;

sgtitle(sprintf('Hadamard imaging  |  %d Hz  |  %d-%d px blocks  |  %d scales', ...
        fps, block_size_fine, block_size_coarse, n_scales),'FontWeight','normal');

%% ── Print summary ────────────────────────────────────────────────────────────
fprintf('\n=== Self-consistent N required per strategy per scale ===\n');
fprintf('%-26s', 'Kernel');
for s = 1:n_scales
    fprintf('  %-12s', sprintf('%dpx', scale_info{s}.block_size));
end
fprintf('\n%s\n', repmat('-',1,26+14*n_scales));
for strat = 1:n_kern+1
    fprintf('%-26s', lbl_entries{strat});
    for s = 1:n_scales
        if isnan(N_solution(strat,s))
            fprintf('  %-12s', '>512');
        else
            fprintf('  %-12d', N_solution(strat,s));
        end
    end
    fprintf('\n');
end
fprintf('\nTemporal gain (T_eff) per kernel:\n');
for ki = 1:numel(kern_names)
    fprintf('  %-26s  %.0fx\n', kern_labels{ki}, T_eff(ki));
end