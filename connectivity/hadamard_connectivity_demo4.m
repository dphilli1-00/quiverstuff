%% hadamard_connectivity_demo.m
%
% End-to-end demo: simulate a neural network, apply Hadamard imaging,
% reconstruct per-block traces, recover connectivity with matched filter.
%
% KEY SHORTCUT: block measurements are computed directly from cell positions
% and PSF overlap — no pixel movie rendered.
%
%   F_patterns = H_exp * M_bc * F_cells
%
% where M_bc (n_blocks x n_cells) is the Gaussian PSF overlap of each
% cell into each block, computed analytically.

clear; close all; clc;

%% ── PARAMETERS ───────────────────────────────────────────────────────────────

% Network
p.N_cells      = 5;
p.conn_prob    = 0.15;
p.frac_excit   = 0.80;
p.w_excit_mean = .2;
p.w_inhib_mean = .3;
p.w_std_frac   = 0.20;
p.rng_seed     = 42;

% FOV
p.N_px_x = 400;
p.N_px_y = 80;

% Simulation
p.dt            = 0.001;   % s  (1 kHz)
p.r_spont       = 0.5;     % Hz spontaneous rate (0 = perfect sim stage 1)
p.tau_syn       = 0.25;
p.syn_delay_min = 0.04;
p.syn_delay_max = 0.18;
p.stim_dur      = 0.1;
p.stim_min_isi  = 3.0;     % s — baseline subtraction handles calcium memory
p.r_stim_max    = 30;

% Multiple repetitions — each Hadamard pattern is repeated n_reps times
% and epoch-averaged before the matched filter. Increases sim time by n_reps.
p.n_reps        = 20;

% Calcium indicator
p.tau_ca_rise  = 0.05;
p.tau_ca_decay = 1.20;
p.dF_F_max     = 2.5;
p.F_baseline   = 1.0;
p.noise_sigma  = 0.3;      % 0 = perfect sim stage 1
p.PSF_sigma_px = 2.5;

% Hadamard
h.block_size_coarse = 64;   % px
h.block_size_fine   = 16;   % px
h.D_max_px          = 40;   % px
h.shift_seed        = 42;
h.n_patterns        = [];

% Connectivity estimation
cfg.C_thresh     = 0.05;    % threshold on normalised C_reg_occ for cell-level plot
% Post-stim response window: skip first 40ms (pre-synaptic calcium),
% end at 180ms (monosynaptic only, excludes disynaptic >= 80ms+80ms)
cfg.post_start_s = 0.04;
cfg.post_end_s   = 0.50;

%% ── BUILD NETWORK ────────────────────────────────────────────────────────────
fprintf('=== Building network ===\n');
rng(p.rng_seed);
cell_x   = rand(p.N_cells,1) * p.N_px_x;
cell_y   = rand(p.N_cells,1) * p.N_px_y;
is_excit = rand(p.N_cells,1) < p.frac_excit;

W = zeros(p.N_cells);
for i = 1:p.N_cells
    for j = 1:p.N_cells
        if i ~= j && rand() < p.conn_prob
            if is_excit(i)
                W(i,j) =  p.w_excit_mean*(1+p.w_std_frac*randn());
            else
                W(i,j) = -p.w_inhib_mean*(1+p.w_std_frac*randn());
            end
        end
    end
end
% after W = zeros(p.N_cells):

D_s     = rand(p.N_cells).*(p.syn_delay_max-p.syn_delay_min)+p.syn_delay_min;
D_steps = round(D_s/p.dt);  D_steps(W==0)=0;
[pre_e,post_e] = find(W~=0);
w_e   = W(sub2ind(size(W),pre_e,post_e));
del_e = D_steps(sub2ind(size(W),pre_e,post_e));
n_edges = sum(W(:)~=0);
fprintf('Network: %d cells, %d edges (%.1f%% density)\n', ...
        p.N_cells, n_edges, 100*n_edges/(p.N_cells*(p.N_cells-1)));

%% ── HADAMARD MASKS ───────────────────────────────────────────────────────────
fprintf('\n=== Building Hadamard masks ===\n');
img_dims = [p.N_px_y, p.N_px_x];
[~, scale_info, corr_results] = hadamard_multiscale_optimised( ...
    img_dims, h.block_size_coarse, h.block_size_fine, [16 64 128], ...
    h.D_max_px, h.shift_seed);
n_scales = numel(scale_info);

% Assign each cell to its block at the finest scale
s_fine_pre = n_scales;
bs_pre     = scale_info{s_fine_pre}.block_size;
re_pre     = [1:bs_pre:p.N_px_y, p.N_px_y+1];
ce_pre     = [1:bs_pre:p.N_px_x, p.N_px_x+1];
nr_pre     = numel(re_pre)-1;  nc_pre = numel(ce_pre)-1;
cell_block_pre = zeros(p.N_cells,1);
for ci = 1:p.N_cells
    rb = min(nr_pre, max(1, ceil((cell_y(ci)-0.5)/bs_pre)));
    cb = min(nc_pre, max(1, ceil((cell_x(ci)-0.5)/bs_pre)));
    cell_block_pre(ci) = (rb-1)*nc_pre + cb;
end

% ── Small Hadamard over occupied blocks only ──────────────────────────────────
% Only blocks that contain cells need to be stimulated.
% With n_occ occupied blocks, the next power-of-2 Hadamard size gives
% far fewer patterns than the full 125-block design.
%   e.g. 18 occ blocks -> had_n=32 patterns  vs 128 for full grid
% This reduces total experiment time by ~4x.
occ_blocks_pre = unique(cell_block_pre);   % occupied block indices (1-based into full grid)
n_occ_pre      = numel(occ_blocks_pre);
% need at least 4x patterns vs occupied blocks for overdetermined system
had_n_occ      = 2^ceil(log2(max(n_occ_pre+1, 4*n_occ_pre)));

% Skip col 1 (all-ones) AND row 1 (all-ones) of Hadamard matrix
% This gives a balanced 50/50 design with no always-ON blocks
H_had_full     = hadamard(had_n_occ);              % had_n_occ x had_n_occ
H_occ_design   = (H_had_full(2:end, 2:n_occ_pre+1) + 1) / 2;  % skip row-1 and col-1
H_occ_design   = double(H_occ_design > 0);         % N_pulses x n_occ  (0/1, balanced)
N_pulses       = size(H_occ_design, 1);             % had_n_occ - 1

% Map each cell to its column index in H_occ_design
cell_occ_idx = zeros(p.N_cells, 1);
for ci = 1:p.N_cells
    cell_occ_idx(ci) = find(occ_blocks_pre == cell_block_pre(ci));
end

% stim_profile(cell, pattern) = 1 if cell's occupied block is ON
stim_profile = H_occ_design(:, cell_occ_idx)';   % N_cells x N_pulses (0/1)

% Repeat each pattern n_reps times for epoch averaging
pattern_seq = repmat((1:N_pulses)', p.n_reps, 1);   % n_trials x 1
n_trials    = numel(pattern_seq);
stim_onsets = (1:n_trials)' * p.stim_min_isi;
p.T         = ceil(stim_onsets(end) + p.stim_dur + 2);

fprintf('Occ blocks: %d  Hadamard size: %d  Patterns: %d  Reps: %d\n', ...
        n_occ_pre, had_n_occ, N_pulses, p.n_reps);
fprintf('Trials: %d  Duration: %.0f s  (%.1f min)\n', ...
        n_trials, p.T, p.T/60);

%% ── SIMULATE ─────────────────────────────────────────────────────────────────
fprintf('=== Simulating %.0f s (%d steps) ===\n', p.T, round(p.T/p.dt));
t   = 0:p.dt:p.T;
N_t = length(t);

F_traces  = zeros(p.N_cells, N_t, 'single');
spikes    = false(p.N_cells, N_t);
Ca_fast   = zeros(p.N_cells,1);
Ca_slow   = zeros(p.N_cells,1);
syn_in    = zeros(p.N_cells,1);
max_delay = max(D_steps(:))+2;
spike_buf = false(p.N_cells, max_delay);
af = exp(-p.dt/p.tau_ca_rise);
as = exp(-p.dt/p.tau_ca_decay);
ay = exp(-p.dt/p.tau_syn);

for ti = 1:N_t
    r_light = zeros(p.N_cells,1);
    for k = 1:n_trials
        pp = pattern_seq(k);
        if t(ti)>=stim_onsets(k) && t(ti)<stim_onsets(k)+p.stim_dur
            r_light = r_light + p.r_stim_max*stim_profile(:,pp);
        end
    end
    past_idx   = mod(ti-del_e-1, max_delay)+1;
    fired_past = spike_buf(sub2ind(size(spike_buf),pre_e,past_idx));
    syn_drive  = accumarray(post_e, w_e.*fired_past, [p.N_cells,1]);
    syn_in     = syn_in*ay + syn_drive;
    r_total    = p.r_spont + r_light + syn_in;
    fired      = rand(p.N_cells,1) < min(0.95,max(0,1-exp(-r_total*p.dt)));
    spike_buf(:,mod(ti-1,max_delay)+1) = fired;
    spikes(:,ti) = fired;
    Ca_fast = Ca_fast*af + fired;
    Ca_slow = Ca_slow*as + fired;
    Ca      = max(Ca_slow-Ca_fast, 0);
    F_traces(:,ti) = single(p.F_baseline + p.dF_F_max*Ca + p.noise_sigma*randn(p.N_cells,1));
end
fprintf('Done.\n');

%% ── DIRECT BLOCK MEASUREMENTS (no pixel movie) ───────────────────────────────
fprintf('\n=== Computing block measurements directly ===\n');

F_blocks_all = cell(1, n_scales);
M_bc_fine    = [];   % save finest-scale M_bc for diagnostics

for s = 1:n_scales
    si_s = scale_info{s};
    bs   = si_s.block_size;

    row_edges = [1:bs:p.N_px_y, p.N_px_y+1];
    col_edges = [1:bs:p.N_px_x, p.N_px_x+1];
    n_rows_b  = numel(row_edges)-1;
    n_cols_b  = numel(col_edges)-1;
    n_blocks  = n_rows_b * n_cols_b;

    sq2  = sqrt(2) * p.PSF_sigma_px;
    M_bc = zeros(n_blocks, p.N_cells);
    for r = 1:n_rows_b
        y0 = row_edges(r)-1;   y1 = row_edges(r+1)-1;
        for c_b = 1:n_cols_b
            x0   = col_edges(c_b)-1;   x1 = col_edges(c_b+1)-1;
            bidx = (r-1)*n_cols_b + c_b;
            ey = (erf((y1-cell_y)/sq2) - erf((y0-cell_y)/sq2))/2;
            ex = (erf((x1-cell_x)/sq2) - erf((x0-cell_x)/sq2))/2;
            M_bc(bidx,:) = (ex .* ey)';
        end
    end

    if s == n_scales
        M_bc_fine = M_bc;
    end

    H_o  = double(si_s.H_exp);
    F_cell_dff    = (double(F_traces) - p.F_baseline) / p.F_baseline;
    F_blocks_orig = H_o * M_bc * F_cell_dff;   % n_pat x T

    % Reconstruct block traces using original patterns
    F_blocks_all{s} = si_s.H_pinv * F_blocks_orig;   % n_blocks x T

    fprintf('Scale %d (%d px, %d blocks): patterns=%d\n', ...
            s, bs, n_blocks, size(H_o,1));
end

%% ── CONNECTIVITY VIA MATCHED FILTER (Hadamard design) ───────────────────────
% For each pattern pp, OFF blocks receive no direct drive.
% Synaptic responses in OFF blocks are revealed by epoch-averaging across reps.
% Matched filter exploits H orthogonality: C(:,j) = H_off' * R_off / n_off
fprintf('\n=== Running Hadamard matched-filter connectivity ===\n');

n_post_start = round(cfg.post_start_s / p.dt);
n_post_end   = round(cfg.post_end_s   / p.dt);

% Occupied blocks only (blocks that contain at least one cell)
occ_blocks = unique(cell_block_pre);
n_occ      = numel(occ_blocks);
fprintf('Occupied blocks: %d of %d  (max possible connections: %d)\n', ...
        n_occ, scale_info{n_scales}.n_blocks, n_occ*(n_occ-1));

% Fine-scale reconstruction
F_rec = F_blocks_all{n_scales};   % n_blocks x N_t
nb    = scale_info{n_scales}.n_blocks;

% H_occ_design is already in occupied-block space — use directly
occ_blocks  = occ_blocks_pre;
n_occ       = n_occ_pre;
H_occ       = H_occ_design;   % N_pulses x n_occ (balanced, 50/50)

fprintf('Occupied blocks: %d of %d  (max possible connections: %d)\n', ...
        n_occ, nb, n_occ*(n_occ-1));

% Per-trial responses — early/late differential to cancel calcium tail
% early window (40-90ms): captures direct stim response onset, pre-synaptic
% late window (post_start to post_end): captures synaptic response
% subtracting early from late cancels calcium tail contamination from prev trial
n_early_start = round(0.01 / p.dt);   % 10ms — definitely pre-synaptic
n_early_end   = round(0.03 / p.dt);   % 30ms — before earliest synapse (40ms)
n_late_start  = round(0.20 / p.dt);                       % 200ms
n_late_end    = round(cfg.post_end_s / p.dt);             % 500ms

R_occ_trials = zeros(n_trials, n_occ);
for k = 1:n_trials
    t0         = round(stim_onsets(k) / p.dt);
    early_idx  = t0+n_early_start : min(N_t, t0+n_early_end);
    late_idx   = t0+n_late_start  : min(N_t, t0+n_late_end);
    if isempty(early_idx) || isempty(late_idx), continue; end
    baseline = mean(F_rec(occ_blocks, early_idx), 2);   % early window as baseline
    resp     = mean(F_rec(occ_blocks, late_idx),  2) - baseline;
    pp = pattern_seq(k);
    resp(H_occ(pp,:)' == 1) = 0;   % mask ON blocks — directly driven
    R_occ_trials(k,:) = resp';
end

% Epoch average: for each pattern pp, average across its n_reps trials
R_occ = zeros(N_pulses, n_occ);
for pp = 1:N_pulses
    trial_idx    = find(pattern_seq == pp);
    R_occ(pp,:)  = mean(R_occ_trials(trial_idx,:), 1);
end

fprintf('R_occ range: [%.4f  %.4f]\n', min(R_occ(:)), max(R_occ(:)));

% Matched filter: for each target block j, use patterns where j is OFF
% No max(.,0) clipping — negative values = inhibitory connections
C_reg_occ = zeros(n_occ, n_occ);
for j = 1:n_occ
    off_rows = H_occ(:,j) == 0;
    H_sub    = H_occ(off_rows, :);
    r_sub    = R_occ(off_rows, j);
    C_reg_occ(:,j) = (H_sub' * r_sub) / sum(off_rows);
end

n_conn = sum(abs(C_reg_occ(:)) > 0);
fprintf('Connections detected (abs>0): %d\n', n_conn);

%% ── PERFORMANCE (block level, occupied blocks only) ─────────────────────────
% Ground truth: binary connection map (signed — excitatory and inhibitory)
W_block = zeros(nb, nb);
for i = 1:p.N_cells
    for j = 1:p.N_cells
        if i~=j && W(i,j)~=0
            W_block(cell_block_pre(i), cell_block_pre(j)) = 1;
        end
    end
end
W_block_occ = W_block(occ_blocks, occ_blocks);

% Distribution diagnostic — two-sided (excitatory=positive, inhibitory=negative)
tp_vals = C_reg_occ(logical(W_block_occ));
fp_vals = C_reg_occ(~logical(W_block_occ) & ~eye(n_occ,'logical'));
fprintf('\nDistribution check:\n');
fprintf('  Real connections:  mean=%.4f  std=%.4f  min=%.4f  max=%.4f\n', ...
        mean(tp_vals), std(tp_vals), min(tp_vals), max(tp_vals));
fprintf('  Noise connections: mean=%.4f  std=%.4f  min=%.4f  max=%.4f\n', ...
        mean(fp_vals), std(fp_vals), min(fp_vals), max(fp_vals));

% Auto threshold from null distribution — no ground truth needed
% Under H orthogonality, null ~ N(0, sigma_r/sqrt(n_off))
sigma_r    = std(R_occ(:));
n_off_avg  = round(N_pulses / 2);
null_std   = sigma_r / sqrt(n_off_avg);
thresh_auto = 3 * null_std;
fprintf('\nAuto threshold (3-sigma): %.4f  (null_std=%.4f  sigma_r=%.4f)\n', ...
        thresh_auto, null_std, sigma_r);

% Signal check on first known connected pair
if ~isempty(pre_e)
    oi_src = find(occ_blocks == cell_block_pre(pre_e(1)));
    oi_tgt = find(occ_blocks == cell_block_pre(post_e(1)));
    if ~isempty(oi_src) && ~isempty(oi_tgt)
        src_on  = H_occ(:,oi_src)==1 & H_occ(:,oi_tgt)==0;
        src_off = H_occ(:,oi_src)==0 & H_occ(:,oi_tgt)==0;
        fprintf('  Signal check cell%d->cell%d: src_ON=%.4f  src_OFF=%.4f  delta=%.4f\n', ...
            pre_e(1), post_e(1), ...
            mean(R_occ(src_on,oi_tgt)), mean(R_occ(src_off,oi_tgt)), ...
            mean(R_occ(src_on,oi_tgt)) - mean(R_occ(src_off,oi_tgt)));
    end
end

% Threshold sweep — two-sided (|C| > thresh detects both exc and inh)
fprintf('\nThreshold sweep (two-sided):\n');
best_f1 = 0; best_thresh = 0;
for thresh = [0 0.001 0.005 0.01 0.02 0.05 0.1 0.15 0.2 0.5]
    C_est_t = abs(C_reg_occ) > thresh;
    C_est_t(logical(eye(n_occ))) = 0;
    TP_t = sum(C_est_t(:) & W_block_occ(:));
    FP_t = sum(C_est_t(:) & ~W_block_occ(:));
    FN_t = sum(~C_est_t(:) & W_block_occ(:));
    P_t  = TP_t/max(TP_t+FP_t,1);
    R_t  = TP_t/max(TP_t+FN_t,1);
    F1_t = 2*P_t*R_t/max(P_t+R_t,eps);
    marker = '';
    if abs(thresh - thresh_auto) < 0.001, marker = ' <-- auto'; end
    fprintf('  thresh=%.3f  conn=%3d  TP=%2d FP=%3d FN=%2d  P=%.2f R=%.2f F1=%.2f%s\n', ...
            thresh, sum(C_est_t(:)), TP_t, FP_t, FN_t, P_t, R_t, F1_t, marker);
    if F1_t > best_f1
        best_f1 = F1_t; best_thresh = thresh;
    end
end

% Auto threshold results
C_est_auto = abs(C_reg_occ) > thresh_auto;
C_est_auto(logical(eye(n_occ))) = 0;
TP_a = sum(C_est_auto(:) & W_block_occ(:));
FP_a = sum(C_est_auto(:) & ~W_block_occ(:));
FN_a = sum(~C_est_auto(:) & W_block_occ(:));
P_a  = TP_a/max(TP_a+FP_a,1); R_a = TP_a/max(TP_a+FN_a,1);
F1_a = 2*P_a*R_a/max(P_a+R_a,eps);
fprintf('\n--- Auto threshold (%.4f) ---\n', thresh_auto);
fprintf('TP=%d  FP=%d  FN=%d  P=%.2f  R=%.2f  F1=%.2f\n', TP_a,FP_a,FN_a,P_a,R_a,F1_a);

% Final results at best threshold
C_est_occ = abs(C_reg_occ) > best_thresh;
C_est_occ(logical(eye(n_occ))) = 0;
TP = sum(C_est_occ(:) & W_block_occ(:));
FP = sum(C_est_occ(:) & ~W_block_occ(:));
FN = sum(~C_est_occ(:) & W_block_occ(:));
prec = TP/max(TP+FP,1); rec = TP/max(TP+FN,1);
f1   = 2*prec*rec/max(prec+rec,1e-9);
fprintf('\n--- Best results (thresh=%.3f) ---\n', best_thresh);
fprintf('TP=%d  FP=%d  FN=%d\n', TP, FP, FN);
fprintf('Precision=%.2f  Recall=%.2f  F1=%.2f\n', prec, rec, f1);

% Cell-level estimated connectivity for plotting (use best threshold)
C_est_full = zeros(nb, nb);
C_est_full(occ_blocks, occ_blocks) = C_est_occ;

% Map back to cell level for graph figure
C_cell = zeros(p.N_cells);
for i = 1:p.N_cells
    for j = 1:p.N_cells
        if i~=j
            oi = find(occ_blocks == cell_block_pre(i));
            oj = find(occ_blocks == cell_block_pre(j));
            if ~isempty(oi) && ~isempty(oj)
                C_cell(i,j) = C_reg_occ(oi, oj);
            end
        end
    end
end
C_cell_norm = C_cell / (max(C_cell(:))+eps);
C_est_cell  = C_cell_norm > cfg.C_thresh;

%% ── FIGURES ──────────────────────────────────────────────────────────────────
dark        = [0.07 0.07 0.10];
stim_colors = {[1.0 0.75 0.2],[0.3 0.9 0.5],[0.9 0.4 0.8],[0.4 0.85 1.0]};
t_ax        = (0:N_t-1)*p.dt;
dFF_show    = (double(F_traces)-p.F_baseline)/p.F_baseline;
[~, sort_idx] = sort(cell_x);

% ── Fig 1: Directed network layout ───────────────────────────────────────────
fig1 = figure('Name','Directed Network','Position',[20 740 880 280],'Color',dark);
ax1  = axes(fig1,'Color',dark,'XColor','w','YColor','w'); hold(ax1,'on');
for i=1:p.N_cells, for j=1:p.N_cells
    if W(i,j)~=0
        ecol=[0.35 0.65 1.0]*is_excit(i)+[1.0 0.35 0.35]*(1-is_excit(i));
        alph=min(0.8,abs(W(i,j))/p.w_excit_mean*0.4);
        line(ax1,[cell_x(i) cell_x(j)],[cell_y(i) cell_y(j)],'Color',[ecol alph],'LineWidth',0.7);
        mx=cell_x(i)*0.25+cell_x(j)*0.75; my=cell_y(i)*0.25+cell_y(j)*0.75;
        dxv=cell_x(j)-cell_x(i); dyv=cell_y(j)-cell_y(i); L=sqrt(dxv^2+dyv^2)+eps;
        ux=dxv/L; uy=dyv/L;
        fill(ax1,[mx+5*ux,mx-2*uy,mx+2*uy],[my+5*uy,my+2*ux,my-2*ux],ecol,'FaceAlpha',alph,'EdgeColor','none');
    end
end, end
scatter(ax1,cell_x(is_excit), cell_y(is_excit), 70,[0.3 0.6 1.0],'filled','MarkerEdgeColor','w','LineWidth',0.5);
scatter(ax1,cell_x(~is_excit),cell_y(~is_excit),70,[1.0 0.3 0.3],'filled','MarkerEdgeColor','w','LineWidth',0.5);
axis(ax1,[0 p.N_px_x 0 p.N_px_y]); grid(ax1,'on'); ax1.GridAlpha=0.08;
xlabel(ax1,'x (px)'); ylabel(ax1,'y (px)');
title(ax1,sprintf('Directed network  |  %d cells  |  %d edges',p.N_cells,n_edges),'Color','w','FontWeight','normal');

% ── Fig 2: Spike raster + dF/F traces ────────────────────────────────────────
fig2 = figure('Name','Raster & Fluorescence','Position',[20 160 880 560],'Color',dark);
% shade first 60s of stims only
visible_stims = stim_onsets(stim_onsets <= 60);
shade_stim = @(ax,ylims) arrayfun(@(k) patch(ax, ...
    [stim_onsets(k) stim_onsets(k)+p.stim_dur stim_onsets(k)+p.stim_dur stim_onsets(k)], ...
    [ylims(1) ylims(1) ylims(2) ylims(2)], ...
    stim_colors{mod(pattern_seq(k)-1,4)+1},'FaceAlpha',0.10,'EdgeColor','none'), ...
    find(stim_onsets <= 60)');

ax_rast = subplot(3,1,1,'Parent',fig2);
set(ax_rast,'Color',dark,'XColor','w','YColor','w'); hold(ax_rast,'on');
for ci=1:p.N_cells
    ci2=sort_idx(ci); spike_t=t_ax(spikes(ci2,:));
    col=[0.4 0.7 1.0]*is_excit(ci2)+[1.0 0.4 0.4]*(1-is_excit(ci2));
    plot(ax_rast,spike_t,ci*ones(size(spike_t)),'|','Color',col,'MarkerSize',3.5);
end
xlim(ax_rast,[0 min(60,p.T)]); ylim(ax_rast,[0 p.N_cells+1]);
shade_stim(ax_rast,[0 p.N_cells+1]);
ylabel(ax_rast,'Cell'); title(ax_rast,'Spike raster  (blue=E  red=I)','Color','w','FontWeight','normal');
set(ax_rast,'YTick',[],'Layer','top');

ax_dff = subplot(3,1,[2 3],'Parent',fig2);
set(ax_dff,'Color',dark,'XColor','w','YColor','w'); hold(ax_dff,'on');
n_show=min(10,p.N_cells); offset=3.5; cmap_tr=lines(n_show);
for ci=1:n_show
    ci2=sort_idx(ci);
    plot(ax_dff,t_ax,dFF_show(ci2,:)+(ci-1)*offset,'Color',cmap_tr(ci,:),'LineWidth',0.85);
    text(ax_dff,-0.5,(ci-1)*offset,sprintf('c%d',ci2),'Color',cmap_tr(ci,:),'FontSize',7,'HorizontalAlignment','right');
end
xlim(ax_dff,[0 min(60,p.T)]); ylim(ax_dff,[-1.5 n_show*offset+1]);
shade_stim(ax_dff,[-1.5 n_show*offset+1]);
xlabel(ax_dff,'Time (s)'); ylabel(ax_dff,'\DeltaF/F (stacked)');
title(ax_dff,sprintf('Fluorescence traces  (first %d cells)',n_show),'Color','w','FontWeight','normal');
set(fig2,'Color',dark);

% ── Fig 3: R_occ matrix (epoch-averaged response per pattern per occ block) ──
fig3 = figure('Name','Response Matrix','Position',[920 740 960 300],'Color',dark);
ax_H = subplot(1,2,1,'Parent',fig3);
imagesc(ax_H, H_occ); colormap(ax_H, hot); colorbar(ax_H);
xlabel(ax_H,'Occ block'); ylabel(ax_H,'Pattern');
title(ax_H,'H_{occ}  (illumination, balanced)','Color','w','FontWeight','normal');
set(ax_H,'Color',dark,'XColor','w','YColor','w');
ax_R = subplot(1,2,2,'Parent',fig3);
imagesc(ax_R, R_occ); colormap(ax_R, hot); colorbar(ax_R);
xlabel(ax_R,'Occ block'); ylabel(ax_R,'Pattern');
title(ax_R,sprintf('R_{occ}  (epoch-avg, %d reps, ON masked)',p.n_reps),'Color','w','FontWeight','normal');
set(ax_R,'Color',dark,'XColor','w','YColor','w');
set(fig3,'Color',dark);

% ── Fig 4: Recovered C matrix (occupied blocks) ──────────────────────────────
fig4 = figure('Name','Recovered C matrix','Position',[920 420 960 300],'Color',dark);
ax_C = subplot(1,2,1,'Parent',fig4);
imagesc(ax_C, C_reg_occ); colormap(ax_C, hot); colorbar(ax_C);
xlabel(ax_C,'Target occ block'); ylabel(ax_C,'Source occ block');
title(ax_C,'C_{reg}  (matched filter, continuous)','Color','w','FontWeight','normal');
set(ax_C,'Color',dark,'XColor','w','YColor','w');
ax_Cb = subplot(1,2,2,'Parent',fig4);
imagesc(ax_Cb, double(C_est_occ) + double(W_block_occ)*2);
colormap(ax_Cb,[dark; 0.9 0.3 0.3; 0.3 0.9 0.4; 0.9 0.8 0.2]);
colorbar(ax_Cb); caxis(ax_Cb,[0 3]);
xlabel(ax_Cb,'Target'); ylabel(ax_Cb,'Source');
title(ax_Cb,sprintf('Est vs GT  |  red=FP  green=FN  yellow=TP  (thresh=%.3f)',best_thresh), ...
      'Color','w','FontWeight','normal');
set(ax_Cb,'Color',dark,'XColor','w','YColor','w');
set(fig4,'Color',dark);

% ── Fig 5: Distribution overlap (TP vs FP values) ────────────────────────────
fig5 = figure('Name','Score Distribution','Position',[20 20 560 300],'Color',dark);
ax_d = axes(fig5,'Color',dark,'XColor','w','YColor','w'); hold(ax_d,'on');
edges = linspace(0, max([tp_vals(:);fp_vals(:)]+eps), 40);
histogram(ax_d, fp_vals, edges, 'FaceColor',[0.9 0.3 0.3],'FaceAlpha',0.6,'EdgeColor','none');
histogram(ax_d, tp_vals, edges, 'FaceColor',[0.3 0.9 0.4],'FaceAlpha',0.6,'EdgeColor','none');
xline(ax_d, best_thresh,'w--','LineWidth',1.2);
legend(ax_d,{'FP (noise)','TP (real)','threshold'},'TextColor','w','Color',dark,'EdgeColor','none');
xlabel(ax_d,'C_{reg} score'); ylabel(ax_d,'Count');
title(ax_d,sprintf('Score distribution  |  F1=%.2f  P=%.2f  R=%.2f',f1,prec,rec),'Color','w','FontWeight','normal');
set(fig5,'Color',dark);

% ── Fig 6: Ground truth vs estimated graph ───────────────────────────────────
fig6 = figure('Name','Graph Comparison','Position',[920 20 1200 460],'Color',dark);
ax_est = subplot(1,2,1,'Parent',fig6);
draw_graph(ax_est,cell_x,cell_y,C_est_cell,is_excit, ...
    sprintf('Estimated  |  P=%.2f  R=%.2f  F1=%.2f',prec,rec,f1),dark);
ax_gt = subplot(1,2,2,'Parent',fig6);
draw_graph(ax_gt,cell_x,cell_y,W~=0,is_excit, ...
    sprintf('Ground truth  |  %d edges',n_edges),dark);
set(fig6,'Color',dark);

fprintf('W matrix:\n'); disp(W)
fprintf('is_excit: '); disp(is_excit')

fprintf('\nDone.\n');

%% ── LOCAL FUNCTIONS ──────────────────────────────────────────────────────────

function draw_graph(ax, cx, cy, adj, is_e, title_str, dark)
    set(ax,'Color',dark,'XColor','w','YColor','w'); hold(ax,'on');
    N = length(cx);
    for i=1:N, for j=1:N
        if adj(i,j)
            if is_e(i), ec=[0.35 0.65 1.0]; else, ec=[1.0 0.35 0.35]; end
            line(ax,[cx(i) cx(j)],[cy(i) cy(j)],'Color',[ec 0.5],'LineWidth',0.8);
            mx=cx(i)*0.25+cx(j)*0.75; my=cy(i)*0.25+cy(j)*0.75;
            dxv=cx(j)-cx(i); dyv=cy(j)-cy(i); L=sqrt(dxv^2+dyv^2)+eps;
            ux=dxv/L; uy=dyv/L;
            fill(ax,[mx+5*ux,mx-2*uy,mx+2*uy],[my+5*uy,my+2*ux,my-2*ux],...
                ec,'FaceAlpha',0.7,'EdgeColor','none');
        end
    end, end
    scatter(ax,cx( is_e),cy( is_e),60,[0.3 0.6 1.0],'filled','MarkerEdgeColor','w','LineWidth',0.5);
    scatter(ax,cx(~is_e),cy(~is_e),60,[1.0 0.3 0.3],'filled','MarkerEdgeColor','w','LineWidth',0.5);
    axis(ax,[0 max(cx)+20 0 max(cy)+20]); grid(ax,'on'); ax.GridAlpha=0.08;
    xlabel(ax,'x (px)'); ylabel(ax,'y (px)');
    title(ax,title_str,'Color','w','FontWeight','normal');
end

% ── hadamard_multiscale_optimised (inline) ────────────────────────────────────
function [mask_stack, scale_info, corr_results] = hadamard_multiscale_optimised( ...
        img_dims, block_size_coarse, block_size_fine, n_patterns_per_scale, D_max_px, shift_seed)

assert(block_size_coarse >= block_size_fine);
ratio = block_size_coarse / block_size_fine;
assert(abs(log2(ratio)-round(log2(ratio)))<1e-9);
n_scales    = log2(ratio)+1;
block_sizes = block_size_coarse ./ (2.^(0:n_scales-1));

if nargin<4||isempty(n_patterns_per_scale), n_pat=repmat({[]},1,n_scales);
elseif isscalar(n_patterns_per_scale),      n_pat=repmat({n_patterns_per_scale},1,n_scales);
else
    assert(numel(n_patterns_per_scale)==n_scales);
    n_pat=num2cell(n_patterns_per_scale);
end
if nargin<5||isempty(D_max_px),   D_max_px=[];   end
if nargin<6||isempty(shift_seed), shift_seed=42; end

fprintf('=== hadamard_multiscale_optimised ===\n');
fprintf('img_dims : %d x %d px\n',img_dims(1),img_dims(2));
fprintf('Scales   : %s px\n',num2str(block_sizes,'%d  '));

scale_info=[]; corr_results=[]; all_stacks=cell(1,n_scales);

for s=1:n_scales
    bs=block_sizes(s);
    fprintf('-- Scale %d/%d (%d px) --\n',s,n_scales,bs);
    [ms_o,si,cr]   = had_build_scale(img_dims,bs,n_pat{s},D_max_px,[0 0],true);
    rng(shift_seed+s); dc=4;
    dy=floor(bs/2)+randi([-dc dc]); dx=floor(bs/2)+randi([-dc dc]);
    [ms_s,si_s,cr_s] = had_build_scale(img_dims,bs,n_pat{s},D_max_px,[dy dx],false);
    O          = had_overlap(si,si_s,img_dims);
    H_eff_shft = double(si_s.H_exp)*O;
    H_joint    = [double(si.H_exp); H_eff_shft];
    Hpj        = pinv(H_joint);
    chk = max(abs(Hpj*H_joint-eye(si.n_blocks)),[],'all');
    fprintf('Joint pinv check: %.2e  (single: %.2e)\n',chk, ...
            max(abs(si.H_pinv*double(si.H_exp)-eye(si.n_blocks)),[],'all'));
    offset=sum(cellfun(@(x)size(x,3),all_stacks(1:s-1)));
    si.pattern_range   =[offset+1,offset+si.n_patterns*2];
    si.block_map_shift =si_s.block_map;
    si.shift_yx        =[dy dx];
    si.H_exp_shift_eff =H_eff_shft;
    si.H_pinv_joint    =Hpj;
    si.corr_shift      =cr_s;
    all_stacks{s}=cat(3,ms_o,ms_s);
    scale_info{s}=si; corr_results{s}=cr;
end
mask_stack=cat(3,all_stacks{:});
fprintf('mask_stack: %d x %d x %d\n',img_dims(1),img_dims(2),size(mask_stack,3));
end

% ── had_build_scale ───────────────────────────────────────────────────────────
function [mask_stack,fine_info,corr_results] = had_build_scale( ...
        img_dims,block_size,n_patterns_target,D_max_px,shift_yx,use_greedy)

img_h=img_dims(1); img_w=img_dims(2);
sy=shift_yx(1); sx=shift_yx(2);
if nargin<6, use_greedy=true; end

if sy==0&&sx==0
    row_edges=[1:block_size:img_h,img_h+1];
    col_edges=[1:block_size:img_w,img_w+1];
else
    row_edges=unique([1,sy+1:block_size:img_h,img_h+1]);
    col_edges=unique([1,sx+1:block_size:img_w,img_w+1]);
end
n_rows_b=numel(row_edges)-1; n_cols_b=numel(col_edges)-1;
n_blocks=n_rows_b*n_cols_b;

block_map=zeros(img_h,img_w,'uint8');
block_rc=zeros(n_blocks,2); block_edges=zeros(n_blocks,4);
for r=1:n_rows_b, for c=1:n_cols_b
    b=(r-1)*n_cols_b+c;
    r1=row_edges(r); r2=row_edges(r+1)-1;
    c1=col_edges(c); c2=col_edges(c+1)-1;
    block_map(r1:r2,c1:c2)=b;
    block_rc(b,:)=[r,c]; block_edges(b,:)=[r1,r2,c1,c2];
end, end

had_n=2^ceil(log2(n_blocks+1));
if isempty(n_patterns_target)
    n_patterns_target=max(8,floor(had_n/4));
end
n_patterns_target=min(n_patterns_target,had_n);

H=hadamard(had_n); Hbin=uint8((H+1)/2);
greedy_max=256;

if ~use_greedy
    perm=randperm(had_n-1)+1;
    col_assignment=perm(1:n_blocks)';
elseif n_blocks<=greedy_max
    if isempty(D_max_px), D_max_blocks=sqrt(2); else, D_max_blocks=D_max_px/block_size; end
    H_pm1=double(H)*2-1; avail=2:had_n;
    dist_mat=zeros(n_blocks);
    for bi=1:n_blocks, for bj=1:n_blocks
        dr=block_rc(bi,1)-block_rc(bj,1); dc=block_rc(bi,2)-block_rc(bj,2);
        dist_mat(bi,bj)=sqrt(dr^2+dc^2);
    end, end
    col_assignment=zeros(n_blocks,1); used=false(had_n,1); used(1)=true;
    for bidx=1:n_blocks
        asgn=find(col_assignment>0);
        inr=asgn(dist_mat(bidx,asgn)<=D_max_blocks);
        if isempty(inr), c=avail(find(~used(avail),1));
        else
            ua=avail(~used(avail));
            dots=H_pm1(:,ua)'*H_pm1(:,col_assignment(inr));
            [~,best]=min(sum(dots,2)/had_n); c=ua(best);
        end
        col_assignment(bidx)=c; used(c)=true;
    end
else
    n_bits=ceil(log2(had_n));
    morton=zeros(n_blocks,1,'uint32');
    for b=1:n_blocks
        ri=block_rc(b,1)-1; ci=block_rc(b,2)-1; code=uint32(0);
        for bit=0:ceil(n_bits/2)-1
            code=bitor(code,bitor(bitshift(uint32(bitand(ri,2^bit)),bit), ...
                                  bitshift(uint32(bitand(ci,2^bit)),bit+1)));
        end
        morton(b)=code;
    end
    br=zeros(n_blocks,1,'uint32');
    for b=1:n_blocks
        code=morton(b); rev=uint32(0);
        for bit=0:n_bits-1
            rev=bitor(rev,bitshift(uint32(bitand(code,uint32(2^bit))),n_bits-1-2*bit));
        end
        br(b)=rev;
    end
    col_assignment=mod(br,had_n-1)+2;
    used=false(had_n,1); used(1)=true; fc=zeros(n_blocks,1);
    [~,ord]=sort(col_assignment);
    for b=ord'
        c=col_assignment(b);
        if ~used(c), fc(b)=c; used(c)=true;
        else
            for d=1:had_n-2
                c2=mod(c-2+d,had_n-1)+2;
                if ~used(c2), fc(b)=c2; used(c2)=true; break; end
            end
        end
    end
    col_assignment=fc;
end

H_pm1=H(:,col_assignment);
seq=sum(abs(diff(H_pm1,1,2)),2)/2;
[~,ro]=sortrows([-seq,(1:had_n)']); row_sel=sort(ro(1:n_patterns_target));

H_exp=Hbin(row_sel,col_assignment);
H_pinv=pinv(double(H_exp));

cols_f=double(H_exp); cv=var(cols_f,0,1); vi=cv>0;
R_within=nan(n_blocks);
if sum(vi)>=2, Rv=corrcoef(cols_f(:,vi)); idx=find(vi); R_within(idx,idx)=Rv; end
ut=R_within(triu(true(n_blocks),1));
mean_r_all=mean(ut,'omitnan'); median_r_all=median(ut,'omitnan');
r_horiz=[]; r_vert=[];
for b=1:n_blocks
    rb=block_rc(b,1); cb=block_rc(b,2);
    if cb<n_cols_b, nb=(rb-1)*n_cols_b+cb+1; r_horiz(end+1)=had_safe_corr(cols_f(:,b),cols_f(:,nb)); end %#ok
    if rb<n_rows_b, nb=rb*n_cols_b+cb;       r_vert(end+1) =had_safe_corr(cols_f(:,b),cols_f(:,nb)); end %#ok
end
mean_r_nbr=mean([r_horiz r_vert],'omitnan');

if sy==0&&sx==0
    fprintf('  %dpx: %dx%d=%d blocks, had_n=%d, patterns=%d\n', ...
            block_size,n_rows_b,n_cols_b,n_blocks,had_n,n_patterns_target);
    fprintf('  corr: all=%+.3f  nbr=%+.3f\n',mean_r_all,mean_r_nbr);
end

mask_stack=false(img_h,img_w,n_patterns_target);
for pp=1:n_patterns_target
    frame=false(img_h,img_w);
    for b=find(H_exp(pp,:)==1), frame(block_map==b)=true; end
    mask_stack(:,:,pp)=frame;
end

fine_info.block_size=block_size; fine_info.n_blocks=n_blocks;
fine_info.n_blocks_padded=had_n; fine_info.n_patterns=n_patterns_target;
fine_info.n_patterns_full=had_n; fine_info.compression_ratio=n_patterns_target/had_n;
fine_info.block_map=block_map; fine_info.block_edges=block_edges;
fine_info.col_assignment=col_assignment; fine_info.row_selection=row_sel;
fine_info.H_exp=H_exp; fine_info.H_pinv=H_pinv;

corr_results.R_within=R_within; corr_results.mean_r_all=mean_r_all;
corr_results.median_r_all=median_r_all; corr_results.mean_r_neighbour=mean_r_nbr;
corr_results.mean_r_horiz=mean(r_horiz,'omitnan');
corr_results.mean_r_vert=mean(r_vert,'omitnan');
corr_results.mean_r_diag=NaN; corr_results.r_horiz=r_horiz; corr_results.r_vert=r_vert;
corr_results.r_diag=[]; corr_results.r_by_dist=[]; corr_results.dist_bins=[];
corr_results.cross_scale={};
end

% ── had_overlap ───────────────────────────────────────────────────────────────
function O=had_overlap(si_o,si_s,~)
no=si_o.n_blocks; ns=si_s.n_blocks; O=zeros(ns,no);
for bs=1:ns
    r1s=si_s.block_edges(bs,1); r2s=si_s.block_edges(bs,2);
    c1s=si_s.block_edges(bs,3); c2s=si_s.block_edges(bs,4);
    as=(r2s-r1s+1)*(c2s-c1s+1); if as==0, continue; end
    for bo=1:no
        r1o=si_o.block_edges(bo,1); r2o=si_o.block_edges(bo,2);
        c1o=si_o.block_edges(bo,3); c2o=si_o.block_edges(bo,4);
        ovr=max(0,min(r2s,r2o)-max(r1s,r1o)+1);
        ovc=max(0,min(c2s,c2o)-max(c1s,c1o)+1);
        O(bs,bo)=(ovr*ovc)/as;
    end
end
end

% ── had_safe_corr ─────────────────────────────────────────────────────────────
function r=had_safe_corr(a,b)
if var(a)==0||var(b)==0, r=NaN;
else, rv=corrcoef(a,b); r=rv(1,2); end
end

% ── redblue_cm ────────────────────────────────────────────────────────────────
function cm = redblue_cm()
n=128;
r=[linspace(0,1,n); linspace(1,1,n)]';
g=[linspace(0,1,n); linspace(1,0,n)]';
b=[linspace(1,1,n); linspace(1,0,n)]';
cm=[r(:) g(:) b(:)];
end