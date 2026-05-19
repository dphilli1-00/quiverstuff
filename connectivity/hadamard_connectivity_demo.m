%% hadamard_connectivity_demo.m
%
% End-to-end demo: simulate a neural network, apply Hadamard imaging,
% reconstruct per-block traces, recover connectivity with causal
% cross-correlation, compare against ground truth.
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
p.N_cells      = 20;
p.conn_prob    = 0.01;
p.frac_excit   = 0.80;
p.w_excit_mean = 0.20;
p.w_inhib_mean = 0.30;
p.w_std_frac   = 0.20;
p.rng_seed     = 7;

% FOV
p.N_px_x = 400;
p.N_px_y = 80;

% Simulation
p.dt            = 0.0005;   % s  (50 Hz)
p.r_spont       = 0.0;   % Hz spontaneous rate
p.tau_syn       = 0.25;
p.syn_delay_min = 0.04;
p.syn_delay_max = 0.18;
p.n_stims       = 150;
p.stim_dur      = 0.5;
p.stim_min_isi  = 8.0;
p.r_stim_max    = 30;

% Calcium indicator
p.tau_ca_rise  = 0.05;
p.tau_ca_decay = 1.20;
p.dF_F_max     = 2.5;
p.F_baseline   = 1.0;
p.noise_sigma  = 0.0;
p.PSF_sigma_px = 2.5;

% Hadamard
h.block_size_coarse = 64;   % px
h.block_size_fine   = 16;   % px
h.D_max_px          = 40;   % px
h.shift_seed        = 42;
h.n_patterns        = [];   % [] = auto N/4 — override per scale below

% Causal connectivity
cfg.lag_range_ms = [20 300];  % ms  (calcium delay: 20ms rise + up to 300ms window)
cfg.C_thresh     = 0.05;      % normalised threshold on C_causal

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

D_s     = rand(p.N_cells).*(p.syn_delay_max-p.syn_delay_min)+p.syn_delay_min;
D_steps = round(D_s/p.dt);  D_steps(W==0)=0;
[pre_e,post_e] = find(W~=0);
w_e   = W(sub2ind(size(W),pre_e,post_e));
del_e = D_steps(sub2ind(size(W),pre_e,post_e));
n_edges = sum(W(:)~=0);
fprintf('Network: %d cells, %d edges (%.1f%% density)\n', ...
        p.N_cells, n_edges, 100*n_edges/(p.N_cells*(p.N_cells-1)));

%% ── HADAMARD MASKS (built before sim — needed for stim_profile) ─────────────
fprintf('\n=== Building Hadamard masks ===\n');
img_dims = [p.N_px_y, p.N_px_x];
[~, scale_info, corr_results] = hadamard_multiscale_optimised( ...
    img_dims, h.block_size_coarse, h.block_size_fine, [16 64 128], ...
    h.D_max_px, h.shift_seed);
n_scales = numel(scale_info);

% Use finest scale to assign each cell to a block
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

% stim_profile(cell, pattern) = 1 if cell's block is ON in that pattern
H_fine     = double(scale_info{s_fine_pre}.H_exp);           % n_pat x n_blocks
H_fine_sh  = double(scale_info{s_fine_pre}.H_exp_shift_eff); % n_pat_sh x n_blocks
H_all_fine = [H_fine];   % all patterns at finest scale
N_pulses   = size(H_all_fine, 1);   % one stim per pattern

% stim_profile: cell driven if its block is ON
stim_profile = H_all_fine(:, cell_block_pre)';  % N_cells x N_pulses  (0/1)

% Pattern onsets — one per pattern, equally spaced
stim_onsets = (1:N_pulses)' * p.stim_min_isi;
p.T         = ceil(stim_onsets(end) + p.stim_dur + 2);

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
    for s = 1:N_pulses
        if t(ti)>=stim_onsets(s) && t(ti)<stim_onsets(s)+p.stim_dur
            r_light = r_light + p.r_stim_max*stim_profile(:,s);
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
fprintf('Done. Mean rate %.2f Hz\n', sum(F_traces(:)~=p.F_baseline)/(p.N_cells*p.T));

% (Hadamard masks already built above — reuse scale_info)

%% ── DIRECT BLOCK MEASUREMENTS (no pixel movie) ───────────────────────────────
% For each Hadamard scale:
%   M_bc(b,c) = fraction of cell c's PSF that falls in block b
%             = integral of Gaussian(cell_c) over block b
%   F_patterns(p,t) = H_exp(p,:) * M_bc * F_cells(:,t)
%
% This is exact — identical to rendering a pixel movie then spatially binning.

fprintf('\n=== Computing block measurements directly ===\n');

% We'll store reconstructed block traces per scale
F_blocks_all = cell(1, n_scales);

for s = 1:n_scales
    si_s = scale_info{s};
    bs   = si_s.block_size;

    % Block edges for this scale
    row_edges = [1:bs:p.N_px_y, p.N_px_y+1];
    col_edges = [1:bs:p.N_px_x, p.N_px_x+1];
    n_rows_b  = numel(row_edges)-1;
    n_cols_b  = numel(col_edges)-1;
    n_blocks  = n_rows_b * n_cols_b;

    % M_bc: PSF overlap of each cell into each block
    % Use erf integral of Gaussian over rectangular block
    sq2   = sqrt(2) * p.PSF_sigma_px;
    M_bc  = zeros(n_blocks, p.N_cells);
    for r = 1:n_rows_b
        y0 = row_edges(r)-1;   y1 = row_edges(r+1)-1;
        for c_b = 1:n_cols_b
            x0  = col_edges(c_b)-1;   x1 = col_edges(c_b+1)-1;
            bidx = (r-1)*n_cols_b + c_b;
            ey = (erf((y1-cell_y)/sq2) - erf((y0-cell_y)/sq2))/2;
            ex = (erf((x1-cell_x)/sq2) - erf((x0-cell_x)/sq2))/2;
            M_bc(bidx,:) = (ex .* ey)';
        end
    end

    % F_patterns_orig = H_exp_orig * M_bc * F_cells   (n_pat_orig x T)
    H_o  = double(si_s.H_exp);
    H_sh = double(si_s.H_exp_shift_eff);   % already in original-block basis

    F_cell_dff = (double(F_traces) - p.F_baseline) / p.F_baseline;
    F_blocks_orig = H_o  * M_bc * F_cell_dff;   % n_pat_orig x T
    F_blocks_shft = H_sh * M_bc * F_cell_dff;   % n_pat_shift x T

    % Joint reconstruction
    F_joint   = [F_blocks_orig];
    F_blocks_all{s} = si_s.H_pinv * F_joint;   % n_blocks x T

    fprintf('Scale %d (%d px, %d blocks): patterns orig=%d shift=%d\n', ...
            s, bs, n_blocks, size(H_o,1), size(H_sh,1));
end

%% ── CONNECTIVITY VIA REGRESSION (Hadamard design) ────────────────────────────
% For each pattern p, blocks that are OFF receive no direct drive.
% Any post-stim response in OFF blocks = synaptic input from ON blocks.
% Regress: R_off(p, j) ~ H_exp(p, :) * C(:, j)  for each response block j
% This directly recovers the block connectivity matrix C.
fprintf('\n=== Running Hadamard regression connectivity ===\n');

C_causal_all = cell(1, n_scales);
lag_map_all  = cell(1, n_scales);
diag_all     = cell(1, n_scales);

n_pre_fr  = round(0.5 / p.dt);
n_post_fr = round(cfg.lag_range_ms(2)/1000 / p.dt);
n_post_fr = round(0.15 / p.dt);

for s = n_scales
    si_s    = scale_info{s};
    H_o     = double(si_s.H_exp);           % n_pat x n_blocks
    H_sh    = double(si_s.H_exp_shift_eff);
    H_joint = [H_o];                  % 2*n_pat x n_blocks
    nb      = si_s.n_blocks;
    n_pat   = size(H_joint, 1);

    % Build response matrix R_mat(pattern, block):
    % mean z-scored post-stim dF/F in the response window,
    % epoched to actual simulation stim onsets.
    % We cycle through stim_onsets repeatedly to cover all patterns.
    F_rec  = F_blocks_all{s};   % n_blocks x N_t
    R_mat  = zeros(n_pat, nb);

    for pp = 1:n_pat
        % Map each pattern index to a stim onset (cycling if n_pat > n_stims)
        so_idx = mod(pp-1, numel(stim_onsets)) + 1;
        t0     = round(stim_onsets(so_idx) / p.dt);
        pre_idx  = max(1, t0-n_pre_fr) : t0;
        n_post_start = round(0.04 / p.dt);   % skip first 40ms
n_post_fr    = round(0.18 / p.dt);   % end at 180ms

% update R_mat loop
post_idx = t0+n_post_start : min(size(F_rec,2), t0+n_post_fr);
        if numel(pre_idx)<2 || isempty(post_idx), continue; end
        mu  = mean(F_rec(:, pre_idx), 2);
        sd  = std(F_rec(:, pre_idx), 0, 2);
        R_mat(pp,:) = mean(F_rec(:, post_idx), 2)';
        R_mat(pp, H_joint(pp,:) == 1) = 0;   % mask ON blocks — they're directly driven
    end
    H_use = H_joint;   % all patterns
    n_use = n_pat;

    % Clip R_mat outliers — spontaneous events cause extreme values that
    % inflate lambda and suppress real connections.
    % Clip to 3 * robust std (MAD-based) per block
    R_med  = median(R_mat, 1);
    R_mad  = median(abs(R_mat - R_med), 1) * 1.4826 + 1e-6;
    R_clip = max(-3*R_mad, min(3*R_mad, R_mat - R_med)) + R_med;
    R_clip = R_mat;

    % Lasso: lambda = fraction of max |H'R| on clipped matrix
    % Restrict to occupied blocks only
occ_blocks = unique(cell_block_pre);
n_occ      = numel(occ_blocks);
H_occ      = H_use(:, occ_blocks);
R_occ      = R_clip(:, occ_blocks);

HtR_occ = H_occ' * R_occ;
lambda  = 0.001;   % absolute value — relative scaling unreliable here
fprintf('  lambda=%.4f  R_mat range=[%.3f %.3f]  clipped=[%.3f %.3f]\n', ...
        lambda, min(R_mat(:)), max(R_mat(:)), min(R_clip(:)), max(R_clip(:)));

C_reg_occ = zeros(n_occ, n_occ);
for j = 1:n_occ
    off_rows = H_occ(:,j) == 0;
    H_sub    = H_occ(off_rows, :);
    r_sub    = R_occ(off_rows, j);
    C_reg_occ(:,j) = max((H_sub' * r_sub) / sum(off_rows), 0);
end

% Expand back to full nb x nb for plotting compatibility
C_reg = zeros(nb, nb);
C_reg(occ_blocks, occ_blocks) = C_reg_occ;


    % Store in same format as before for plotting compatibility
    C_causal_all{s}  = C_reg;
    lag_map_all{s}   = nan(nb, nb);
    n_conn = sum(C_reg(:) > 0);
    fprintf('Scale %d (%d px): %d connections detected (lambda=%.4f)\n', ...
            s, si_s.block_size, n_conn, lambda);
    diag_all{s}.causal_ratio    = 1;
    diag_all{s}.lag_distribution= [];
    diag_all{s}.null_thresh     = lambda;
    diag_all{s}.n_causal        = n_conn;
    diag_all{s}.n_anticausal    = 0;
    diag_all{s}.lags_ms         = [];
end

%% ── MAP BLOCK CONNECTIVITY BACK TO CELLS ────────────────────────────────────
% Use finest scale only for cell-level connectivity.
% For each cell pair (src,tgt), find their nearest blocks at finest scale
% and read off C_causal.

fprintf('\n=== Mapping block connectivity to cells ===\n');
s_fine    = n_scales;   % finest scale for cell mapping
si_fine   = scale_info{s_fine};
bs        = si_fine.block_size;

row_edges = [1:bs:p.N_px_y, p.N_px_y+1];
col_edges = [1:bs:p.N_px_x, p.N_px_x+1];
n_rows_b  = numel(row_edges)-1;
n_cols_b  = numel(col_edges)-1;

% Block centre coordinates
block_cx = zeros(n_rows_b*n_cols_b, 1);
block_cy = zeros(n_rows_b*n_cols_b, 1);
for r = 1:n_rows_b, for c_b = 1:n_cols_b
    b = (r-1)*n_cols_b+c_b;
    block_cy(b) = (row_edges(r)+row_edges(r+1)-1)/2;
    block_cx(b) = (col_edges(c_b)+col_edges(c_b+1)-1)/2;
end, end

% Assign each cell to its nearest block
cell_block = zeros(p.N_cells,1);
for i = 1:p.N_cells
    [~, cell_block(i)] = min((block_cx-cell_x(i)).^2 + (block_cy-cell_y(i)).^2);
end

% Cell-level connectivity = C_causal between their assigned blocks
C_causal_fine = C_causal_all{s_fine};
C_cell = zeros(p.N_cells);
for i = 1:p.N_cells
    for j = 1:p.N_cells
        if i~=j
            C_cell(i,j) = C_causal_fine(cell_block(i), cell_block(j));
        end
    end
end

% Suppress reconstruction artefacts: blocks/cells that "connect to everything"
% are likely due to poor conditioning, not real connectivity.
% Zero out rows where out-degree > 3 * median out-degree (outlier suppression)
out_deg = sum(C_cell > 0, 2);
med_deg = median(out_deg(out_deg > 0));
if med_deg > 0
    artefact_rows = out_deg > 3 * med_deg;
    C_cell(artefact_rows, :) = 0;
    fprintf('Suppressed %d high-degree artefact cells (threshold: %d connections)\n', ...
            sum(artefact_rows), round(3*med_deg));
end

% Normalise and threshold
C_cell_norm = C_cell / (max(C_cell(:))+eps);
C_est       = C_cell_norm > cfg.C_thresh;

%% ── PERFORMANCE ──────────────────────────────────────────────────────────────
%% ── PERFORMANCE ──────────────────────────────────────────────────────────────
W_block = zeros(nb, nb);
for i = 1:p.N_cells
    for j = 1:p.N_cells
        if i~=j && W(i,j)~=0
            W_block(cell_block_pre(i), cell_block_pre(j)) = 1;
        end
    end
end
W_block_occ = W_block(occ_blocks, occ_blocks);
C_est_occ   = C_reg_occ > 0;
TP = sum(C_est_occ(:) & W_block_occ(:));
FP = sum(C_est_occ(:) & ~W_block_occ(:));
FN = sum(~C_est_occ(:) & W_block_occ(:));
prec = TP/max(TP+FP,1); rec = TP/max(TP+FN,1);
f1   = 2*prec*rec/max(prec+rec,1e-9);
fprintf('\n--- Results ---\n');
fprintf('TP=%d  FP=%d  FN=%d\n', TP, FP, FN);
fprintf('Precision=%.2f  Recall=%.2f  F1=%.2f\n', prec, rec, f1);


%% ── FIGURES ──────────────────────────────────────────────────────────────────
dark  = [0.07 0.07 0.10];
theta_c = linspace(0,2*pi,60);
stim_colors = {[1.0 0.75 0.2],[0.3 0.9 0.5],[0.9 0.4 0.8],[0.4 0.85 1.0]};
t   = (0:N_t-1)*p.dt;
dFF_show = (double(F_traces)-p.F_baseline)/p.F_baseline;
[~, sort_idx] = sort(cell_x);

% ── Fig 1: Directed network layout + stim circles ────────────────────────────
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
% No stim circles — spatial drive comes from Hadamard masks
scatter(ax1,cell_x(is_excit), cell_y(is_excit), 70,[0.3 0.6 1.0],'filled','MarkerEdgeColor','w','LineWidth',0.5);
scatter(ax1,cell_x(~is_excit),cell_y(~is_excit),70,[1.0 0.3 0.3],'filled','MarkerEdgeColor','w','LineWidth',0.5);
axis(ax1,[0 p.N_px_x 0 p.N_px_y]); grid(ax1,'on'); ax1.GridAlpha=0.08;
xlabel(ax1,'x (px)'); ylabel(ax1,'y (px)');
title(ax1,sprintf('Directed network  |  %d cells  |  %d edges',p.N_cells,n_edges),'Color','w','FontWeight','normal');

% ── Fig 2: Spike raster + dF/F traces ────────────────────────────────────────
fig2 = figure('Name','Raster & Fluorescence','Position',[20 160 880 560],'Color',dark);
shade_stim = @(ax,ylims) arrayfun(@(s) patch(ax, ...
    [stim_onsets(s) stim_onsets(s)+p.stim_dur stim_onsets(s)+p.stim_dur stim_onsets(s)], ...
    [ylims(1) ylims(1) ylims(2) ylims(2)], ...
    stim_colors{mod(s-1,4)+1},'FaceAlpha',0.10,'EdgeColor','none'), numel(stim_onsets));

ax_rast = subplot(3,1,1,'Parent',fig2);
set(ax_rast,'Color',dark,'XColor','w','YColor','w'); hold(ax_rast,'on');
for ci=1:p.N_cells
    ci2=sort_idx(ci); spike_t=t(spikes(ci2,:));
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
    plot(ax_dff,t,dFF_show(ci2,:)+(ci-1)*offset,'Color',cmap_tr(ci,:),'LineWidth',0.85);
    text(ax_dff,-0.5,(ci-1)*offset,sprintf('c%d',ci2),'Color',cmap_tr(ci,:),'FontSize',7,'HorizontalAlignment','right');
end
xlim(ax_dff,[0 min(60,p.T)]); ylim(ax_dff,[-1.5 n_show*offset+1]);
shade_stim(ax_dff,[-1.5 n_show*offset+1]);
xlabel(ax_dff,'Time (s)'); ylabel(ax_dff,'\DeltaF/F (stacked)');
title(ax_dff,sprintf('Fluorescence traces  (first %d cells)',n_show),'Color','w','FontWeight','normal');
set(fig2,'Color',dark);

% ── Fig 3: Design matrix S + Response matrix D ───────────────────────────────
% Build S and D from scratch for the Hadamard block grid
% S(trial, block): how much stim t illuminates block b  (Gaussian)
bs_fine = scale_info{n_scales}.block_size;
row_edges_f=[1:bs_fine:p.N_px_y,p.N_px_y+1]; col_edges_f=[1:bs_fine:p.N_px_x,p.N_px_x+1];
n_rb=numel(row_edges_f)-1; n_cb=numel(col_edges_f)-1; n_bl=n_rb*n_cb;
bcx=zeros(n_bl,1); bcy=zeros(n_bl,1);
for r=1:n_rb, for c=1:n_cb
    b=(r-1)*n_cb+c;
    bcy(b)=(row_edges_f(r)+row_edges_f(r+1)-1)/2;
    bcx(b)=(col_edges_f(c)+col_edges_f(c+1)-1)/2;
end, end
% Design matrix IS the Hadamard H_exp: each row is one pattern,
% each column is 0/1 indicating whether that block was illuminated
H_o = double(scale_info{n_scales}.H_exp);
H_s = double(scale_info{n_scales}.H_exp_shift_eff);
S_had = [H_o; H_s];   % 2*n_patterns x n_blocks — the actual illumination schedule
% D: mean post-stim response in each block per trial
n_pre_fr=round(0.5/p.dt); n_post_fr=round(1.0/p.dt);
F_rec_fine=F_blocks_all{n_scales};
D_had=zeros(p.n_stims,size(F_rec_fine,1));
for tr=1:numel(stim_onsets)
    t0=round(stim_onsets(tr)/p.dt);
    pre_idx=max(1,t0-n_pre_fr):t0;
    post_idx=t0+1:min(N_t,t0+n_post_fr);
    if isempty(pre_idx)||isempty(post_idx), continue; end
    mu=mean(F_rec_fine(:,pre_idx),2); sd=std(F_rec_fine(:,pre_idx),0,2)+1e-6;
    D_had(tr,:)=mean((F_rec_fine(:,post_idx)-mu)./sd,2)';
end

fig3 = figure('Name','Design & Response Matrices','Position',[920 740 960 300],'Color',dark);
ax_S=subplot(1,2,1,'Parent',fig3);
imagesc(ax_S,S_had); colormap(ax_S,hot); colorbar(ax_S);
xlabel(ax_S,'Block index'); ylabel(ax_S,'Trial');
title(ax_S,'Hadamard H_{exp}  (illumination schedule)','Color','w','FontWeight','normal');
set(ax_S,'Color',dark,'XColor','w','YColor','w');
ax_D=subplot(1,2,2,'Parent',fig3);
imagesc(ax_D,D_had); colormap(ax_D,hot); colorbar(ax_D);
xlabel(ax_D,'Block index'); ylabel(ax_D,'Trial');
title(ax_D,'Response D  (mean block z-score post pattern)','Color','w','FontWeight','normal');
set(ax_D,'Color',dark,'XColor','w','YColor','w');
set(fig3,'Color',dark);

% ── Fig 4: Causal connectivity C (continuous + thresholded) ──────────────────
C_fine_norm = C_causal_all{n_scales} / (max(C_causal_all{n_scales}(:))+eps);
C_thresh_bin = C_fine_norm > cfg.C_thresh;
fig4=figure('Name','Recovered C matrix','Position',[920 420 960 300],'Color',dark);
ax_C=subplot(1,2,1,'Parent',fig4);
imagesc(ax_C,C_causal_all{n_scales}); colormap(ax_C,hot); colorbar(ax_C);
xlabel(ax_C,'Target block'); ylabel(ax_C,'Source block');
title(ax_C,'Causal connectivity C  (continuous)','Color','w','FontWeight','normal');
set(ax_C,'Color',dark,'XColor','w','YColor','w');
ax_Cb=subplot(1,2,2,'Parent',fig4);
imagesc(ax_Cb,C_thresh_bin); colormap(ax_Cb,[dark;0.9 0.5 0.1]);
xlabel(ax_Cb,'Target block'); ylabel(ax_Cb,'Source block');
title(ax_Cb,sprintf('Thresholded C  (%d connections, thresh=%.2f)',sum(C_thresh_bin(:)),cfg.C_thresh),'Color','w','FontWeight','normal');
set(ax_Cb,'Color',dark,'XColor','w','YColor','w'); set(fig4,'Color',dark);

% ── Fig 5: Bin activity raster + z-score traces (most driven bins) ───────────
fig5=figure('Name','Bin Activity','Position',[20 20 880 560],'Color',dark);
n_show_bins=min(12,size(D_had,2));
[~,hot_bins]=sort(mean(D_had,1),'descend');
hot_bins=hot_bins(1:n_show_bins); cmap_b=lines(n_show_bins);

ax_rb=subplot(3,1,1,'Parent',fig5);
set(ax_rb,'Color',dark,'XColor','w','YColor','w'); hold(ax_rb,'on');
for bi=1:n_show_bins
    active=find(D_had(:,hot_bins(bi))>0.5);
    plot(ax_rb,active,bi*ones(size(active)),'|','Color',cmap_b(bi,:),'MarkerSize',6);
end
xlim(ax_rb,[0 p.n_stims+1]); ylim(ax_rb,[0 n_show_bins+1]);
set(ax_rb,'YTick',[],'Layer','top');
ylabel(ax_rb,'Bin (top driven)');
title(ax_rb,'Driven-bin raster  (D>0.5 per trial)','Color','w','FontWeight','normal');

ax_tr=subplot(3,1,[2 3],'Parent',fig5);
set(ax_tr,'Color',dark,'XColor','w','YColor','w'); hold(ax_tr,'on');
off7=6; t_tr_ax=(0:n_pre_fr+n_post_fr-1)*p.dt-0.5;
for bi=1:n_show_bins
    b=hot_bins(bi);
    % extract trial-averaged trace for this block
    tr_avg=zeros(1,n_pre_fr+n_post_fr);
    cnt=0;
    for tr=1:numel(stim_onsets)
        t0=round(stim_onsets(tr)/p.dt);
        i0=t0-n_pre_fr+1; i1=t0+n_post_fr;
        if i0<1||i1>N_t, continue; end
        mu=mean(F_rec_fine(b,i0:t0)); sd=std(F_rec_fine(b,i0:t0))+1e-6;
        tr_avg=tr_avg+(F_rec_fine(b,i0:i1)-mu)/sd; cnt=cnt+1;
    end
    if cnt>0
        plot(ax_tr,t_tr_ax,tr_avg/cnt+(bi-1)*off7,'Color',cmap_b(bi,:),'LineWidth',0.9);
        text(ax_tr,t_tr_ax(1)-0.05,(bi-1)*off7,sprintf('b%d',b),'Color',cmap_b(bi,:),'FontSize',7,'HorizontalAlignment','right');
    end
end
patch(ax_tr,[0 p.stim_dur p.stim_dur 0],[-off7 -off7 n_show_bins*off7+off7 n_show_bins*off7+off7], ...
      stim_colors{1},'FaceAlpha',0.10,'EdgeColor','none');
xlim(ax_tr,[t_tr_ax(1) t_tr_ax(end)]);
xlabel(ax_tr,'Time re stim (s)'); ylabel(ax_tr,'z-score (stacked)');
title(ax_tr,sprintf('Trial-averaged block traces  (top %d bins)',n_show_bins),'Color','w','FontWeight','normal');
set(fig5,'Color',dark);

% ── Fig 6: Cell-level weight matrix + lag map ─────────────────────────────────
fig6=figure('Name','Cell matrices','Position',[920 160 960 420],'Color',dark);
ax_Wt=subplot(1,3,1,'Parent',fig6);
imagesc(ax_Wt,W); colormap(ax_Wt,redblue_cm()); colorbar(ax_Wt);
axis(ax_Wt,'square'); xlabel(ax_Wt,'Post'); ylabel(ax_Wt,'Pre');
title(ax_Wt,'Ground truth W','Color','w','FontWeight','normal');
set(ax_Wt,'Color',dark,'XColor','w','YColor','w');
ax_Cc=subplot(1,3,2,'Parent',fig6);
imagesc(ax_Cc,C_cell_norm); colormap(ax_Cc,hot); colorbar(ax_Cc);
axis(ax_Cc,'square'); xlabel(ax_Cc,'Post'); ylabel(ax_Cc,'Pre');
title(ax_Cc,'Hadamard C\_cell (norm)','Color','w','FontWeight','normal');
set(ax_Cc,'Color',dark,'XColor','w','YColor','w');
ax_lag=subplot(1,3,3,'Parent',fig6);
imagesc(ax_lag,lag_map_all{n_scales},cfg.lag_range_ms); colormap(ax_lag,parula); colorbar(ax_lag);
axis(ax_lag,'square'); xlabel(ax_lag,'Target block'); ylabel(ax_lag,'Source block');
title(ax_lag,'Lag map (ms)','Color','w','FontWeight','normal');
set(ax_lag,'Color',dark,'XColor','w','YColor','w'); set(fig6,'Color',dark);

% ── Fig 7: Reconstructed block traces (finest scale) ─────────────────────────
fig7=figure('Name','Reconstructed Block Traces','Position',[20 20 880 420],'Color',dark);
ax_bt=axes(fig7,'Color',dark,'XColor','w','YColor','w'); hold(ax_bt,'on');
n_bt=min(10,size(F_rec_fine,1)); off_bt=3; cmap_bt=lines(n_bt);
for k=1:n_bt
    plot(ax_bt,t,F_rec_fine(k,:)+(k-1)*off_bt,'Color',cmap_bt(k,:),'LineWidth',0.8);
    text(ax_bt,-0.5,(k-1)*off_bt,sprintf('b%d',k),'Color',cmap_bt(k,:),'FontSize',7,'HorizontalAlignment','right');
end
for s=1:min(N_pulses,50)
    xline(ax_bt,stim_onsets(s),'Color',[stim_colors{mod(s-1,4)+1} 0.15],'LineWidth',0.5);
end
xlim(ax_bt,[0 min(60,p.T)]); ylim(ax_bt,[-off_bt n_bt*off_bt+off_bt]);
xlabel(ax_bt,'Time (s)'); ylabel(ax_bt,'Reconstructed dF/F (stacked)');
title(ax_bt,sprintf('Hadamard reconstructed block traces  (%d px, %d blocks)', ...
      bs_fine,size(F_rec_fine,1)),'Color','w','FontWeight','normal');
set(fig7,'Color',dark);

% ── Fig 8: Estimated vs ground truth graph (original style) ──────────────────
fig8=figure('Name','Graph Comparison','Position',[920 20 1200 460],'Color',dark);
ax_est=subplot(1,2,1,'Parent',fig8);
draw_graph(ax_est,cell_x,cell_y,C_est,is_excit, ...
    sprintf('Estimated  |  %d edges   P=%.2f  R=%.2f  F1=%.2f', ...
    sum(C_est(:)),prec,rec,f1),dark);
ax_gt=subplot(1,2,2,'Parent',fig8);
draw_graph(ax_gt,cell_x,cell_y,W~=0,is_excit, ...
    sprintf('Ground truth  |  %d edges',n_edges),dark);
set(fig8,'Color',dark);

fprintf('\nDone.\n');



tp_vals = C_reg_occ(logical(W_block_occ));
fp_vals = C_reg_occ(~logical(W_block_occ) & ~eye(n_occ,'logical'));
fprintf('Real connections:  mean=%.4f  std=%.4f  min=%.4f  max=%.4f\n', ...
        mean(tp_vals), std(tp_vals), min(tp_vals), max(tp_vals));
fprintf('Noise connections: mean=%.4f  std=%.4f  min=%.4f  max=%.4f\n', ...
        mean(fp_vals), std(fp_vals), min(fp_vals), max(fp_vals));
occ_idx_src = find(occ_blocks == cell_block_pre(pre_e(1)));
occ_idx_tgt = find(occ_blocks == cell_block_pre(post_e(1)));
src_on  = H_occ(:,occ_idx_src)==1 & H_occ(:,occ_idx_tgt)==0;
src_off = H_occ(:,occ_idx_src)==0 & H_occ(:,occ_idx_tgt)==0;
fprintf('src ON: %.4f  src OFF: %.4f  delta: %.4f\n', ...
    mean(R_occ(src_on,occ_idx_tgt)), ...
    mean(R_occ(src_off,occ_idx_tgt)), ...
    mean(R_occ(src_on,occ_idx_tgt)) - mean(R_occ(src_off,occ_idx_tgt)));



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

% Basic corr diagnostics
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

% ── causal_connectivity ───────────────────────────────────────────────────────
function [C_causal,C_sym,lag_map,diagnostics] = causal_connectivity( ...
        F_blocks,fps,stim_times,scale_info_s,lag_range_ms)
if nargin<5||isempty(lag_range_ms), lag_range_ms=[1 50]; end
n_blocks=size(F_blocks,1); dt_ms=1000/fps;
min_lag_fr=max(1,round(lag_range_ms(1)/dt_ms));
max_lag_fr=round(lag_range_ms(2)/dt_ms);
max_lag_c =max_lag_fr+5;

F_z=(F_blocks-mean(F_blocks,2))./(std(F_blocks,0,2)+1e-9);

if ~isempty(stim_times)
    T=size(F_blocks,2);
    T_post=max_lag_fr+10; T_pre=min(round(50/fps*1000/dt_ms),10);
    n_pat=numel(stim_times); ne=T_pre+T_post;
    ep=zeros(n_blocks,ne,n_pat);
    for pp=1:n_pat
        t0=round(stim_times(pp)*fps);
        i0=t0-T_pre+1; i1=t0+T_post;
        if i0<1||i1>T, continue; end
        ep(:,:,pp)=F_z(:,i0:i1);
    end
    F_use=mean(ep,3);
else
    F_use=F_z;
end

lags_fr=-max_lag_c:max_lag_c; n_lags=numel(lags_fr); lags_ms=lags_fr*dt_ms;
xcm=zeros(n_blocks,n_blocks,n_lags,'single');
for src=1:n_blocks
    x=F_use(src,:);
    for tgt=1:n_blocks
        if src==tgt, continue; end
        xcm(src,tgt,:)=single(xcorr(F_use(tgt,:),x,max_lag_c,'coeff'));
    end
end

ac_mask=lags_fr<-min_lag_fr;
nv=xcm(:,:,ac_mask); nv=nv(isfinite(nv)&nv~=0);
% Bonferroni-corrected analytical threshold
% For xcorr of T-sample traces, null ~ N(0, 1/sqrt(T))
% With n_blocks^2 comparisons at alpha=0.01
n_comparisons    = n_blocks^2;
alpha_corr       = 0.01 / n_comparisons;
T_use            = size(F_use,2);
null_thresh      = norminv(1 - alpha_corr/2) / sqrt(T_use);
null_thresh_emp  = quantile(abs(nv(:)),0.99);
fprintf('  null_thresh: Bonferroni=%.4f  empirical=%.4f  using Bonferroni\n', ...
        null_thresh, null_thresh_emp);

ca_mask=lags_fr>=min_lag_fr&lags_fr<=max_lag_fr;
C_causal=zeros(n_blocks); lag_map=nan(n_blocks);
for src=1:n_blocks
    for tgt=1:n_blocks
        if src==tgt, continue; end
        xc=squeeze(xcm(src,tgt,ca_mask));
        [pk_c,pi]=max(xc);
        pk_a=max(squeeze(xcm(src,tgt,ac_mask)));
        if pk_c>null_thresh && pk_c>pk_a
            C_causal(src,tgt)=pk_c;
            cl=lags_ms(ca_mask); lag_map(src,tgt)=cl(pi);
        end
    end
end
C_sym=max(C_causal,C_causal');

n_ac=sum(sum(max(xcm(:,:,ca_mask),[],3)>null_thresh))-n_blocks;
n_aa=sum(sum(max(xcm(:,:,ac_mask),[],3)>null_thresh))-n_blocks;
fprintf('  null_thresh=%.4f  causal=%d  anticausal=%d  ratio=%.2f\n', ...
        null_thresh,n_ac,n_aa,n_ac/max(n_aa,1));

diagnostics.xcorr_full=xcm; diagnostics.null_thresh=null_thresh;
diagnostics.n_causal=sum(C_causal(:)>0);
diagnostics.n_anticausal=n_aa;
diagnostics.causal_ratio=n_ac/max(n_aa,1);
diagnostics.lag_distribution=lag_map(~isnan(lag_map));
diagnostics.lags_ms=lags_ms;
end

% ── redblue_cm ────────────────────────────────────────────────────────────────
function cm = redblue_cm()
n=128;
r=[linspace(0,1,n); linspace(1,1,n)]';
g=[linspace(0,1,n); linspace(1,0,n)]';
b=[linspace(1,1,n); linspace(1,0,n)]';
cm=[r(:) g(:) b(:)];
end