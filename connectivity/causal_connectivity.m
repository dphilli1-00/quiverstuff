function [C_causal, C_sym, lag_map, diagnostics] = causal_connectivity( ...
        F_blocks, fps, stim_pattern_times, scale_info_s, lag_range_ms)
% causal_connectivity
%
% Post-processing step for Hadamard imaging: recovers directed connectivity
% from reconstructed per-block traces by exploiting the causal constraint
% that synaptic responses must occur AFTER the stimulus, within a
% biologically plausible lag window.
%
% APPROACH
%   For each block pair (src, tgt):
%     1. Compute cross-correlation of their reconstructed traces at lags
%        spanning lag_range_ms
%     2. Accept a connection only if:
%          a. Peak correlation exceeds threshold (standard test)
%          b. Peak occurs at POSITIVE lag (tgt after src) — causal filter
%          c. Peak lag is within [min_lag, max_lag] — biological plausibility
%     3. Connection strength = peak cross-correlation at the accepted lag
%
% WHY THIS HELPS
%   Spontaneous co-activation produces symmetric cross-correlograms (no
%   preferred lag direction).  Synaptic connections produce asymmetric
%   correlograms (tgt consistently lags src by transmission delay).
%   By accepting only positive-lag peaks, we reject ~half the null
%   distribution — equivalent to halving alpha without more data.
%
%   Additionally, the lag constraint [min_lag, max_lag] bounds the
%   biologically plausible transmission window, further shrinking the
%   null distribution.
%
% USAGE
%   [C_causal, C_sym, lag_map, diagnostics] = causal_connectivity( ...
%       F_blocks, fps, stim_pattern_times, scale_info_s, lag_range_ms)
%
% INPUTS
%   F_blocks           - n_blocks x T matrix of reconstructed dF/F traces
%                        (output of H_pinv_joint * F_patterns)
%   fps                - frame rate (Hz)
%   stim_pattern_times - n_patterns x 1 vector of pattern onset times (s)
%                        used to epoch the traces for averaging
%                        pass [] to use the full continuous trace
%   scale_info_s       - scale_info{s} struct for the relevant scale
%                        used for spatial layout of blocks
%                        pass [] to skip spatial diagnostics
%   lag_range_ms       - [min_lag_ms, max_lag_ms] — biologically plausible
%                        transmission window, e.g. [1 50] for monosynaptic
%                        or [1 200] for polysynaptic
%                        default: [1 50]
%
% OUTPUTS
%   C_causal  - n_blocks x n_blocks directed connectivity matrix
%               C_causal(src, tgt) = peak cross-correlation at causal lag
%               asymmetric: C(i,j) ~= C(j,i) indicates directionality
%   C_sym     - symmetric version (max of C_causal and C_causal') for
%               comparison with undirected methods
%   lag_map   - n_blocks x n_blocks matrix of peak lag times (ms)
%               lag_map(src,tgt) = delay of tgt response after src stim
%   diagnostics - struct with fields:
%       .xcorr_full      n_blocks x n_blocks x n_lags full cross-correlogram
%       .null_thresh     99th percentile null threshold (from symmetric lags)
%       .n_causal        number of causal connections detected
%       .n_anticausal    number of anti-causal (spurious) connections
%       .causal_ratio    n_causal / (n_causal + n_anticausal)
%       .lag_distribution histogram of accepted lag times

%% ── Defaults ─────────────────────────────────────────────────────────────────
if nargin < 5 || isempty(lag_range_ms), lag_range_ms = [1 50]; end

n_blocks = size(F_blocks, 1);
T        = size(F_blocks, 2);
dt       = 1/fps;
dt_ms    = 1000/fps;

min_lag_fr = max(1,  round(lag_range_ms(1) / dt_ms));
max_lag_fr = round(lag_range_ms(2) / dt_ms);

fprintf('causal_connectivity: %d blocks, %d frames, %.0f Hz\n', n_blocks, T, fps);
fprintf('  Causal lag window: [%.1f, %.1f] ms  =  [%d, %d] frames\n', ...
        lag_range_ms(1), lag_range_ms(2), min_lag_fr, max_lag_fr);

%% ── 1. Z-score traces (remove mean, unit variance) ───────────────────────────
F_z = (F_blocks - mean(F_blocks, 2)) ./ (std(F_blocks, 0, 2) + 1e-9);

%% ── 2. Optionally epoch and average around stim onsets ───────────────────────
% If stim_pattern_times is provided, average the trace in the post-stim
% window across all patterns — improves SNR before computing xcorr.
if ~isempty(stim_pattern_times)
    T_post_fr = round(lag_range_ms(2) / dt_ms) + 10;   % frames after stim
    T_pre_fr  = min(round(50 / dt_ms), 10);             % frames before stim
    n_pat     = numel(stim_pattern_times);
    n_epoch_fr = T_pre_fr + T_post_fr;

    F_epoch = zeros(n_blocks, n_epoch_fr, n_pat);
    for p = 1:n_pat
        t0 = round(stim_pattern_times(p) * fps);
        i0 = t0 - T_pre_fr + 1;
        i1 = t0 + T_post_fr;
        if i0 < 1 || i1 > T, continue; end
        F_epoch(:,:,p) = F_z(:, i0:i1);
    end
    F_use = mean(F_epoch, 3);   % n_blocks x n_epoch_fr — stimulus-triggered avg
    fprintf('  Epoched around %d stim times, window [-%d, +%d] frames\n', ...
            n_pat, T_pre_fr, T_post_fr);
else
    F_use = F_z;
    fprintf('  Using full continuous trace (no epoching)\n');
end

n_use = size(F_use, 2);

%% ── 3. Compute pairwise cross-correlograms ────────────────────────────────────
% Lag range to compute: [-max_lag, +max_lag]
max_lag_compute = max_lag_fr + 5;   % a little extra for the null estimate
lags_fr  = -max_lag_compute : max_lag_compute;
n_lags   = numel(lags_fr);
lags_ms  = lags_fr * dt_ms;

fprintf('  Computing %d x %d cross-correlograms at %d lags...\n', ...
        n_blocks, n_blocks, n_lags);

xcorr_mat = zeros(n_blocks, n_blocks, n_lags, 'single');

for src = 1:n_blocks
    x = F_use(src,:);
    for tgt = 1:n_blocks
        if src == tgt, continue; end
        y = F_use(tgt,:);
        % Normalised cross-correlation
        xc = xcorr(y, x, max_lag_compute, 'coeff');
        xcorr_mat(src, tgt, :) = single(xc);
    end
end

%% ── 4. Null threshold from anti-causal lags ──────────────────────────────────
% Anti-causal lags (tgt before src, i.e. negative lags) should contain
% only noise + spontaneous correlations with no preferred direction.
% Their distribution gives the empirical null threshold.
anticausal_mask = lags_fr < -min_lag_fr;   % strictly before causal window
null_vals = xcorr_mat(:,:,anticausal_mask);
null_vals = null_vals(isfinite(null_vals) & null_vals ~= 0);
null_thresh = quantile(abs(null_vals(:)), 0.99);
fprintf('  Null threshold (99th pct anti-causal): %.4f\n', null_thresh);

%% ── 5. Extract causal connections ────────────────────────────────────────────
causal_mask = lags_fr >= min_lag_fr & lags_fr <= max_lag_fr;

C_causal = zeros(n_blocks, n_blocks);
lag_map  = nan(n_blocks, n_blocks);

for src = 1:n_blocks
    for tgt = 1:n_blocks
        if src == tgt, continue; end

        % Peak in causal window
        xc_causal   = squeeze(xcorr_mat(src, tgt, causal_mask));
        [peak_c, pi] = max(xc_causal);

        % Peak in anti-causal window (for comparison)
        xc_anti     = squeeze(xcorr_mat(src, tgt, anticausal_mask));
        peak_a      = max(xc_anti);

        % Accept connection if:
        %   1. Causal peak exceeds null threshold
        %   2. Causal peak > anti-causal peak (asymmetry test)
        if peak_c > null_thresh && peak_c > peak_a
            C_causal(src, tgt) = peak_c;
            causal_lags        = lags_ms(causal_mask);
            lag_map(src, tgt)  = causal_lags(pi);
        end
    end
end

% Symmetric version: max of both directions
C_sym = max(C_causal, C_causal');

%% ── 6. Diagnostics ───────────────────────────────────────────────────────────
% Count causal vs anti-causal detections (without asymmetry filter)
% to measure how much the causal filter helps
n_above_thresh_causal    = sum(sum( ...
    max(xcorr_mat(:,:,causal_mask),   [], 3) > null_thresh)) - n_blocks;
n_above_thresh_anticausal = sum(sum( ...
    max(xcorr_mat(:,:,anticausal_mask), [], 3) > null_thresh)) - n_blocks;

n_causal     = sum(C_causal(:) > 0);
causal_ratio = n_causal / max(n_above_thresh_causal, 1);

fprintf('  Connections above threshold (causal window):     %d\n', n_above_thresh_causal);
fprintf('  Connections above threshold (anti-causal window): %d\n', n_above_thresh_anticausal);
fprintf('  Accepted after asymmetry filter:                 %d\n', n_causal);
fprintf('  Causal:anti-causal ratio: %.2f  (>1 = more causal than chance)\n', ...
        n_above_thresh_causal / max(n_above_thresh_anticausal, 1));

% Lag distribution of accepted connections
accepted_lags = lag_map(~isnan(lag_map));

diagnostics.xcorr_full      = xcorr_mat;
diagnostics.null_thresh     = null_thresh;
diagnostics.n_causal        = n_causal;
diagnostics.n_anticausal    = n_above_thresh_anticausal;
diagnostics.causal_ratio    = n_above_thresh_causal / max(n_above_thresh_anticausal,1);
diagnostics.lag_distribution = accepted_lags;
diagnostics.lags_ms         = lags_ms;

%% ── 7. Figures ───────────────────────────────────────────────────────────────
figure('Name','Causal connectivity','Units','normalized', ...
       'Position',[0.03 0.06 0.92 0.82]);

% Connectivity matrices
subplot(2,4,1);
imagesc(C_sym);  colorbar; axis square;
title('Undirected connectivity C\_sym','FontWeight','normal');
xlabel('Block'); ylabel('Block');

subplot(2,4,2);
imagesc(C_causal);  colorbar; axis square;
title('Directed connectivity C\_causal','FontWeight','normal');
xlabel('Target block'); ylabel('Source block');

subplot(2,4,3);
imagesc(C_causal - C_causal');  colorbar; axis square;
title('Asymmetry (C - C'')','FontWeight','normal');
xlabel('Block'); ylabel('Block');

subplot(2,4,4);
imagesc(lag_map, [lag_range_ms(1) lag_range_ms(2)]);  colorbar; axis square;
title(sprintf('Lag map (ms)  [%.0f-%.0f ms]', lag_range_ms(1), lag_range_ms(2)), ...
      'FontWeight','normal');
xlabel('Target block'); ylabel('Source block');

% Example cross-correlogram — block pair with strongest connection
[~, best_idx] = max(C_causal(:));
[best_src, best_tgt] = ind2sub([n_blocks n_blocks], best_idx);
subplot(2,4,5:6);
xc_ex = squeeze(xcorr_mat(best_src, best_tgt, :));
plot(lags_ms, xc_ex, 'Color',[0.18 0.42 0.78],'LineWidth',1.5); hold on;
xregion(lag_range_ms(1), lag_range_ms(2), 'FaceAlpha',0.1,'FaceColor',[0.2 0.8 0.2]);
yline(null_thresh,  'r--','LineWidth',1,'DisplayName','null threshold');
yline(-null_thresh, 'r--','LineWidth',1,'HandleVisibility','off');
xline(0,'k--','LineWidth',0.8,'Alpha',0.5);
xlabel('Lag (ms)  [positive = target after source]');
ylabel('Cross-correlation');
title(sprintf('Example xcorr: block %d -> block %d  (peak r=%.3f at %.1f ms)', ...
      best_src, best_tgt, C_causal(best_src,best_tgt), lag_map(best_src,best_tgt)), ...
      'FontWeight','normal');
legend('xcorr','causal window','Location','northwest','FontSize',8);
grid on; box on;

% Lag distribution
subplot(2,4,7);
if ~isempty(accepted_lags)
    histogram(accepted_lags, 20, 'FaceColor',[0.18 0.42 0.78],'EdgeColor','none');
end
xlabel('Peak lag (ms)'); ylabel('Count');
title('Distribution of accepted connection lags','FontWeight','normal');
grid on; box on;

% Causal vs anti-causal bar
subplot(2,4,8);
bar([n_above_thresh_causal, n_above_thresh_anticausal, n_causal], ...
    'FaceColor','flat','CData',[0.2 0.6 0.2; 0.8 0.2 0.2; 0.18 0.42 0.78], ...
    'EdgeColor','none');
set(gca,'XTick',1:3,'XTickLabel',{'Causal','Anti-causal','Accepted'});
ylabel('N connections above threshold');
title({'Causal filter effectiveness'; ...
       sprintf('ratio=%.1fx', diagnostics.causal_ratio)}, 'FontWeight','normal');
grid on; box on;

sgtitle(sprintf('Causal connectivity  |  lag [%.0f-%.0f ms]  |  null thresh=%.4f', ...
        lag_range_ms(1), lag_range_ms(2), null_thresh), 'FontWeight','normal');

end