%% =========================================================================
%  NEURAL CONNECTIVITY SIMULATOR v5
%  Stripped-down demonstration of network recovery.
%  Runs simulation → analysis → plots estimated vs ground-truth graph.
%  No permutation testing, no FDR, no cell emergence.
% ==========================================================================
clear; close all; clc;

%% =========================================================================
%  PARAMETERS
% ==========================================================================

% --- Network ---
p.N_cells    = 20;      % keep small for fast demo
p.conn_prob  = 0.15;    % higher density so there are connections to find
p.frac_excit = 0.80;
p.w_excit_mean = 0.20;
p.w_inhib_mean = 0.30;
p.w_std_frac   = 0.20;

% --- FOV ---
p.N_px_x = 400;
p.N_px_y = 80;

% --- Simulation ---
p.dt           = 0.02;   % 50 Hz — fast enough, not too slow
p.r_spont      = 0.0;
p.tau_syn      = 0.25;
p.syn_delay_min = 0.04;
p.syn_delay_max = 0.18;

% --- Calcium ---
p.tau_ca_rise  = 0.05;
p.tau_ca_decay = 1.20;
p.dF_F_max     = 2.5;
p.F_baseline   = 1.0;
p.noise_sigma  = 0.03;
p.PSF_sigma_px = 2.5;

% --- Stimulation ---
p.n_stims        = 150;   % trials
p.stim_dur       = 0.5;
p.stim_min_isi   = 3.0;
p.stim_radius_px = 60;
p.r_stim_max     = 30;
p.movie_fps      = 20;
p.rng_seed       = 7;

% --- Analysis ---
q.T_pre             = 0.50;
q.T_win             = 0.80;   % close window before late calcium drift artifact
q.L                 = 2;      % spatial scales
q.b0                = 16;     % base bin size (px)
q.w_s = 1/3;  q.w_I = 1/3;  q.w_t = 1/3;
q.ref_s = 4;  q.ref_I = 0.3;
q.event_thresh      = 2.0;
q.min_peak_sep      = 3;
q.smooth_frames     = 2;
% --- Prominence filter ---
% Rejects local maxima that are just wobbles on a rising trace.
% The trace must drop by at least (prominence_frac * peak_amp) within
% prominence_window_frames frames AFTER the candidate peak.
% Larger frac = stricter (misses small real peaks); smaller = more permissive.
q.prominence_frac           = 0.20;   % must drop 20% of peak amplitude after peak
q.prominence_window_frames  = 5;      % frames to look ahead for the drop
% --- Event duration bounds (frames) — tune to biology ---
% Spikes/fast transients:  max ~5 frames  (~0.25 s at 20 Hz)
% PSPs/slow events:        max ~15 frames (~0.75 s at 20 Hz)
q.event_start_thresh_frac = 0.20;   % walk left  until trace < frac * peak_amp
q.event_end_thresh_frac   = 0.20;   % walk right until trace < frac * peak_amp
q.max_event_dur_frames    = 15;     % hard cap on search in each direction
q.stim_S_thresh_frac = 0.30;
q.lambda_frac       = 0.08;
q.lambda2_rel       = 0.30;
q.C_thresh          = 0.10;   % simple threshold on C_cell (0–1)

%% =========================================================================
%  BUILD NETWORK
% ==========================================================================
rng(p.rng_seed + 1);
stim_onsets = (1:p.n_stims)' * p.stim_min_isi;

% Grid stim positions — ensures each FOV region is hit equally,
% keeping S_norm columns decorrelated
n_grid_x = 8000;
n_grid_y = 8000;
n_grid   = n_grid_x * n_grid_y;
[gx, gy] = meshgrid(linspace(40, p.N_px_x-40, n_grid_x), ...
                    linspace(20, p.N_px_y-20, n_grid_y));
grid_pos = [gx(:), gy(:)];
reps     = ceil(p.n_stims / n_grid);
stim_xy  = repmat(grid_pos, reps, 1);
stim_xy  = stim_xy(randperm(size(stim_xy,1)), :);
stim_xy  = stim_xy(1:p.n_stims, :);

p.stim_pulses = [stim_onsets, repmat(p.stim_dur,p.n_stims,1), stim_xy];
p.T = ceil(stim_onsets(end) + p.stim_dur + 2);

rng(p.rng_seed);
cell_x = rand(p.N_cells,1) * p.N_px_x;
cell_y = rand(p.N_cells,1) * p.N_px_y;
is_excit = rand(p.N_cells,1) < p.frac_excit;

W = zeros(p.N_cells);
for i = 1:p.N_cells
    for j = 1:p.N_cells
        if i ~= j && rand() < p.conn_prob
            if is_excit(i)
                W(i,j) =  p.w_excit_mean * (1 + p.w_std_frac*randn());
            else
                W(i,j) = -p.w_inhib_mean * (1 + p.w_std_frac*randn());
            end
        end
    end
end

D_s     = rand(p.N_cells) .* (p.syn_delay_max-p.syn_delay_min) + p.syn_delay_min;
D_steps = round(D_s / p.dt);
D_steps(W==0) = 0;

[pre_e, post_e] = find(W ~= 0);
w_e   = W(sub2ind(size(W), pre_e, post_e));
del_e = D_steps(sub2ind(size(W), pre_e, post_e));

n_edges = sum(W(:) ~= 0);
fprintf('Network: %d cells, %d edges (%.1f%% density)\n', ...
    p.N_cells, n_edges, 100*n_edges/(p.N_cells*(p.N_cells-1)));

%% =========================================================================
%  PRECOMPUTE PSF KERNELS + STIM PROFILES
% ==========================================================================
N_pulses = size(p.stim_pulses, 1);
N_px_x   = p.N_px_x;  N_px_y = p.N_px_y;
sig_px   = p.PSF_sigma_px;

stim_profile = zeros(p.N_cells, N_pulses);
for s = 1:N_pulses
    dx = cell_x - p.stim_pulses(s,3);
    dy = cell_y - p.stim_pulses(s,4);
    stim_profile(:,s) = exp(-(dx.^2+dy.^2)/(2*p.stim_radius_px^2));
end

[PX,PY] = meshgrid(1:N_px_x, 1:N_px_y);
cell_kernels = zeros(N_px_y, N_px_x, p.N_cells, 'single');
for i = 1:p.N_cells
    g = exp(-((PX-cell_x(i)).^2+(PY-cell_y(i)).^2)/(2*sig_px^2));
    cell_kernels(:,:,i) = single(g/(max(g(:))+eps));
end

%% =========================================================================
%  SIMULATION
% ==========================================================================
t   = 0:p.dt:p.T;
N_t = length(t);
fprintf('Simulating %.0f s (%d steps)...\n', p.T, N_t);

spikes   = false(p.N_cells, N_t);
F_traces = zeros(p.N_cells, N_t, 'single');
Ca_fast  = zeros(p.N_cells,1);
Ca_slow  = zeros(p.N_cells,1);
syn_in   = zeros(p.N_cells,1);
max_delay = max(D_steps(:))+2;
spike_buf = false(p.N_cells, max_delay);
af = exp(-p.dt/p.tau_ca_rise);
as = exp(-p.dt/p.tau_ca_decay);
ay = exp(-p.dt/p.tau_syn);

for ti = 1:N_t
    r_light = zeros(p.N_cells,1);
    for s = 1:N_pulses
        if t(ti) >= p.stim_pulses(s,1) && t(ti) < p.stim_pulses(s,1)+p.stim_pulses(s,2)
            r_light = r_light + p.r_stim_max * stim_profile(:,s);
        end
    end

    past_idx   = mod(ti - del_e - 1, max_delay) + 1;
    fired_past = spike_buf(sub2ind(size(spike_buf), pre_e, past_idx));
    syn_drive  = accumarray(post_e, w_e.*fired_past, [p.N_cells,1]);
    syn_in     = syn_in*ay + syn_drive;

    r_total = p.r_spont + r_light + syn_in;
    fired   = rand(p.N_cells,1) < min(0.95, max(0, 1-exp(-r_total*p.dt)));
    spikes(:,ti)                         = fired;
    spike_buf(:,mod(ti-1,max_delay)+1)   = fired;

    Ca_fast = Ca_fast*af + fired;
    Ca_slow = Ca_slow*as + fired;
    Ca      = max(Ca_slow-Ca_fast, 0);
    F_traces(:,ti) = single(p.F_baseline + p.dF_F_max*Ca + p.noise_sigma*randn(p.N_cells,1));
end
fprintf('Done. Mean rate %.2f Hz\n', sum(spikes(:))/(p.N_cells*p.T));

%% =========================================================================
%  EXTRACT TRIAL WINDOWS
% ==========================================================================
dt         = p.dt;
q.N_trials = N_pulses;
q.stim_dur = p.stim_pulses(:,2);
stim_x_px  = p.stim_pulses(:,3);
stim_y_px  = p.stim_pulses(:,4);

n_pre      = round(q.T_pre/dt);
N_t_tr     = n_pre + round(max(q.stim_dur)/dt) + round(q.T_win/dt);
t_tr       = (0:N_t_tr-1)' * dt;
all_F      = zeros(p.N_cells, N_t_tr, q.N_trials, 'single');
dFF_all    = (F_traces - p.F_baseline) / p.F_baseline;

for j = 1:q.N_trials
    i0 = round((p.stim_pulses(j,1) - q.T_pre)/dt) + 1;
    i1 = i0 + N_t_tr - 1;
    i0c = max(i0,1);  i1c = min(i1,N_t);
    lc0 = i0c-i0+1;  lc1 = lc0+(i1c-i0c);
    all_F(:,lc0:lc1,j) = F_traces(:,i0c:i1c);
end

%% =========================================================================
%  SPATIAL TILING + DESIGN MATRIX S
% ==========================================================================
bin_sizes = q.b0 * 2.^(0:q.L-1);
q.max_s   = sqrt(N_px_x^2+N_px_y^2);
q.max_I   = 8;
q.max_t   = q.T_win;

rng(p.rng_seed+300);
dither_x = zeros(q.N_trials,q.L);
dither_y = zeros(q.N_trials,q.L);
for ell = 1:q.L
    bs = bin_sizes(ell);
    dither_x(:,ell) = rand(q.N_trials,1)*bs;
    dither_y(:,ell) = rand(q.N_trials,1)*bs;
end

S_all = zeros(q.N_trials,0);
bin_cx_all=[]; bin_cy_all=[]; bin_nx_all=[]; bin_ny_all=[];

for ell = 1:q.L
    bs = bin_sizes(ell);  S_ell = zeros(q.N_trials,0);
    for j = 1:q.N_trials
        dx=dither_x(j,ell); dy=dither_y(j,ell);
        nx=ceil((N_px_x-dx)/bs); ny=ceil((N_px_y-dy)/bs);
        sq2=sqrt(2)*p.stim_radius_px;
        Sj=zeros(1,nx*ny);
        for bxi=1:nx
            x0=dx+(bxi-1)*bs; x1=min(x0+bs,N_px_x);
            for byi=1:ny
                y0=dy+(byi-1)*bs; y1=min(y0+bs,N_px_y);
                bi=(bxi-1)*ny+byi;
                Sj(bi)=(erf((x1-stim_x_px(j))/sq2)-erf((x0-stim_x_px(j))/sq2))/2 * ...
                       (erf((y1-stim_y_px(j))/sq2)-erf((y0-stim_y_px(j))/sq2))/2;
            end
        end
        if j==1
            S_ell=zeros(q.N_trials,nx*ny);
            for bxi=1:nx, for byi=1:ny
                bi=(bxi-1)*ny+byi;
                bin_cx_all(end+1)=dx+(bxi-0.5)*bs; %#ok<SAGROW>
                bin_cy_all(end+1)=dy+(byi-0.5)*bs; %#ok<SAGROW>
            end, end
            nx_ref=nx; ny_ref=ny;
        end
        nb_ref=nx_ref*ny_ref; nb_j=length(Sj);
        if nb_j>=nb_ref, S_ell(j,:)=Sj(1:nb_ref);
        else,            S_ell(j,1:nb_j)=Sj; end
    end
    S_all=[S_all,S_ell]; %#ok<AGROW>
    bin_nx_all(end+1)=nx_ref; %#ok<AGROW>
    bin_ny_all(end+1)=ny_ref; %#ok<SAGROW>
end
N_bins = size(S_all,2);
fprintf('Bins: %d  Trials: %d\n', N_bins, q.N_trials);

%% =========================================================================
%  EVENT DETECTION
% ==========================================================================
events_resp = cell(q.N_trials,1);
events_stim = cell(q.N_trials,1);

for j = 1:q.N_trials
    ev_all=[]; ev_traces={}; bin_offset=0;
    for ell = 1:q.L
        bs=bin_sizes(ell); dx=dither_x(j,ell); dy=dither_y(j,ell);
        nx=bin_nx_all(ell); ny=bin_ny_all(ell);
        M_ell=bin_map(cell_x,cell_y,sig_px,N_px_x,N_px_y,bs,dx,dy);
        nb=nx*ny;
        if size(M_ell,1)>nb, M_ell=M_ell(1:nb,:); end
        if size(M_ell,1)<nb, M_ell(end+1:nb,:)=0; end

        bin_F   = single(M_ell)*single(squeeze(all_F(:,:,j)));
        mu      = mean(bin_F(:,1:n_pre),2);
        sd      = std(bin_F(:,1:n_pre),0,2)+1e-6;
        bin_Z   = (bin_F-mu)./sd;

        for b=1:nb
            tr=double(bin_Z(b,:));
            if q.smooth_frames>1
                tr=conv(tr,ones(1,q.smooth_frames)/q.smooth_frames,'same');
            end
            n_avoid = round(0.5/dt);   % ignore last 0.5 s — edge artifact
            for ti=2:N_t_tr-1-n_avoid
                if tr(ti)>q.event_thresh && tr(ti)>=tr(ti-1) && tr(ti)>=tr(ti+1)

                    % --- Prominence filter ---
                    % Reject if the trace does not drop by at least
                    % (prominence_frac * peak_amp) in the next
                    % prominence_window_frames frames.  This kills wobbles
                    % on a still-rising trace.
                    peak_amp    = tr(ti);
                    look_end    = min(N_t_tr, ti + q.prominence_window_frames);
                    post_min    = min(tr(ti:look_end));
                    drop        = peak_amp - post_min;
                    if drop < q.prominence_frac * peak_amp
                        continue   % not a real peak — skip
                    end

                    % --- walk LEFT to find event start ---
                    start_thresh = q.event_start_thresh_frac * peak_amp;
                    ti_start = ti;
                    for tk = ti-1 : -1 : max(1, ti-q.max_event_dur_frames)
                        if tr(tk) < start_thresh
                            break
                        end
                        ti_start = tk;
                    end

                    % --- walk RIGHT to find event end ---
                    end_thresh = q.event_end_thresh_frac * peak_amp;
                    ti_end = ti;
                    for tk = ti+1 : min(N_t_tr, ti+q.max_event_dur_frames)
                        if tr(tk) < end_thresh
                            break
                        end
                        ti_end = tk;
                    end

                    bxi=ceil(b/ny); byi=mod(b-1,ny)+1;
                    ev_all(end+1,:)=[bin_offset+b, dx+(bxi-0.5)*bs, ...
                                     dy+(byi-0.5)*bs, peak_amp, t_tr(ti), ...
                                     t_tr(ti_start), t_tr(ti_end)]; %#ok<AGROW>
                    ev_traces{end+1} = tr(ti_start:ti_end); %#ok<AGROW>
                end
            end
        end
        bin_offset=bin_offset+nb;
    end

    if isempty(ev_all)
        events_stim{j}=zeros(0,7); events_resp{j}=zeros(0,7);
        events_stim_traces{j}={}; events_resp_traces{j}={}; continue;
    end

    S_j_thresh       = q.stim_S_thresh_frac * max(S_all(j,:));
    in_stim          = ev_all(:,5)>=q.T_pre & ev_all(:,5)<q.T_pre+q.stim_dur(j);
    high_S           = S_all(j,ev_all(:,1))' > S_j_thresh;
    stim_mask        = in_stim & high_S;
    resp_mask        = ev_all(:,5)>q.T_pre;

    events_stim{j}        = ev_all(stim_mask,:);
    events_resp{j}        = ev_all(resp_mask,:);
    events_stim_traces{j} = ev_traces(stim_mask);
    events_resp_traces{j} = ev_traces(resp_mask);
end

n_se = sum(cellfun(@(x)size(x,1),events_stim));
n_re = sum(cellfun(@(x)size(x,1),events_resp));
fprintf('Stim events: %d   Resp events: %d\n', n_se, n_re);

%% =========================================================================
%  HAUSDORFF RESPONSE MATRIX D
% ==========================================================================
norm_s = log(1+q.max_s/q.ref_s);
norm_I = log(1+q.max_I/q.ref_I);
D_mat  = ones(q.N_trials, N_bins);

for j = 1:q.N_trials
    Mj=events_stim{j}; Pj=events_resp{j};
    if isempty(Mj)||isempty(Pj), continue; end

    d_s = sqrt((Pj(:,2)-Mj(:,2)').^2+(Pj(:,3)-Mj(:,3)').^2);
    d_I = abs(Pj(:,4)-Mj(:,4)');
    d_t = Pj(:,5)-Mj(:,5)';

    d_pm = q.w_s*log(1+d_s/q.ref_s)/norm_s + ...
           q.w_I*log(1+d_I/q.ref_I)/norm_I + ...
           q.w_t*d_t/q.max_t;
    d_pm = min(max(d_pm,0),1);
    d_pm(d_t<=0) = 1;

    min_d = min(d_pm,[],2);
    for b = unique(Pj(:,1))'
        mask = Pj(:,1)==b;
        D_mat(j,b) = 1 - mean(min_d(mask));
    end
end
fprintf('D_mat mean: %.3f  std: %.3f\n', mean(D_mat(:)), std(D_mat(:)));

%% =========================================================================
%  LASSO RECOVERY
% ==========================================================================
row_L=[]; col_L=[]; val_L=[]; bin_offset=0;
for ell=1:q.L
    nx=bin_nx_all(ell); ny=bin_ny_all(ell); nb=nx*ny;
    for bxi=1:nx, for byi=1:ny
        bi=bin_offset+(bxi-1)*ny+byi;
        if bxi<nx
            bj=bin_offset+bxi*ny+byi;
            row_L(end+1:end+4)=[bi bi bj bj];
            col_L(end+1:end+4)=[bi bj bi bj];
            val_L(end+1:end+4)=[1 -1 -1 1];
        end
        if byi<ny
            bj=bi+1;
            row_L(end+1:end+4)=[bi bi bj bj];
            col_L(end+1:end+4)=[bi bj bi bj];
            val_L(end+1:end+4)=[1 -1 -1 1];
        end
    end, end
    bin_offset=bin_offset+nb;
end
G_lap = sparse(row_L,col_L,val_L,N_bins,N_bins);

S_scale = max(S_all)+eps;
S_norm  = S_all./S_scale;

[~,ref_bin] = max(median(D_mat,1));
lam_max = max(abs(S_norm'*D_mat(:,ref_bin))) / q.N_trials;
lam1    = q.lambda_frac * lam_max;
lam2    = lam1 * q.lambda2_rel;
fprintf('LASSO: λ₁=%.5f (%.0f%% of λ_max=%.4f)\n', lam1, 100*q.lambda_frac, lam_max);

S_aug = full([S_norm; sqrt(lam2)*G_lap]);
C_mat = zeros(N_bins, N_bins);
parfor b=1:N_bins
    y_aug=[D_mat(:,b); zeros(N_bins,1)];
    [B,~]=lasso(S_aug, y_aug, 'Lambda', lam1, 'Alpha', 1, 'Standardize', false);
    coef=B(:,1); coef(coef<0)=0;
    C_mat(:,b)=coef;
end
fprintf('C_mat density: %.2f%%  max: %.4f\n', 100*mean(C_mat(:)>0), max(C_mat(:)));

%% =========================================================================
%  GRAPH CONSTRUCTION (using known cell positions — no watershed)
% ==========================================================================
% Assign each bin to nearest true cell
bin_to_cell = zeros(N_bins,1);
for b=1:N_bins
    [~,nearest]=min((cell_x-bin_cx_all(b)').^2+(cell_y-bin_cy_all(b)').^2);
    bin_to_cell(b)=nearest;
end

% Cell-level connectivity: mean C_mat over bin pairs
C_cell = zeros(p.N_cells);
for src=1:p.N_cells
    for tgt=1:p.N_cells
        if src==tgt, continue; end
        sb=find(bin_to_cell==src);
        tb=find(bin_to_cell==tgt);
        if ~isempty(sb)&&~isempty(tb)
            C_cell(src,tgt) = max(max(C_mat(sb,tb)));
        end
    end
end

% Normalise to [0,1] and threshold
C_cell_norm = C_cell / (max(C_cell(:))+eps);
C_est       = C_cell_norm > q.C_thresh;

%% =========================================================================
%  GROUND-TRUTH COMPARISON
% ==========================================================================
W_true = W ~= 0;
TP = sum( W_true(:) &  C_est(:));
FP = sum(~W_true(:) &  C_est(:));
FN = sum( W_true(:) & ~C_est(:));
TN = sum(~W_true(:) & ~C_est(:));
prec = TP/max(TP+FP,1);
rec  = TP/max(TP+FN,1);
f1   = 2*prec*rec/max(prec+rec,1e-9);
fprintf('\n--- Results ---\n');
fprintf('TP=%d  FP=%d  FN=%d  TN=%d\n', TP,FP,FN,TN);
fprintf('Precision=%.2f  Recall=%.2f  F1=%.2f\n', prec,rec,f1);

%% =========================================================================
%  FIGURE: Estimated vs Ground-Truth Graph
% ==========================================================================
dark = [0.06 0.06 0.09];
fig  = figure('Name','Network Recovery','Position',[80 80 1200 500],'Color',dark);

theta_c = linspace(0,2*pi,60);


ax1 = subplot(1,2,1,'Parent',fig);
draw_graph(ax1, cell_x, cell_y, W~=0, is_excit, ...
    sprintf('Ground truth  |  %d edges', sum(W(:)~=0)), dark);

ax2 = subplot(1,2,2,'Parent',fig);
draw_graph(ax2, cell_x, cell_y, C_est, is_excit, ...
    sprintf('Estimated  |  %d edges   P=%.2f  R=%.2f  F1=%.2f', ...
    sum(C_est(:)), prec, rec, f1), dark);

set(fig,'Color',dark);
fprintf('\nDone.\n');

%% =========================================================================
%  HELPER: bin_map
% ==========================================================================
function M = bin_map(cx, cy, sig, N_px_x, N_px_y, bs, dx, dy)
    nx=ceil((N_px_x-dx)/bs); ny=ceil((N_px_y-dy)/bs);
    M=zeros(nx*ny,length(cx)); sq2=sqrt(2)*sig;
    for bxi=1:nx
        x0=dx+(bxi-1)*bs; x1=min(x0+bs,N_px_x);
        for byi=1:ny
            y0=dy+(byi-1)*bs; y1=min(y0+bs,N_px_y);
            bi=(bxi-1)*ny+byi;
            ex=(erf((x1-cx)/sq2)-erf((x0-cx)/sq2))/2;
            ey=(erf((y1-cy)/sq2)-erf((y0-cy)/sq2))/2;
            M(bi,:)=(ex.*ey)';
        end
    end
end

function draw_graph(ax, cx, cy, adj, is_e, title_str, dark)
    set(ax,'Color',dark,'XColor','w','YColor','w'); hold(ax,'on');
    N = length(cx);
    for i=1:N, for j=1:N
        if adj(i,j)
            if is_e(i), ec=[0.35 0.65 1.0]; else, ec=[1.0 0.35 0.35]; end
            line(ax,[cx(i) cx(j)],[cy(i) cy(j)],'Color',[ec 0.5],'LineWidth',0.8);
            mx=cx(i)*0.25+cx(j)*0.75; my=cy(i)*0.25+cy(j)*0.75;
            dx=cx(j)-cx(i); dy=cy(j)-cy(i); L=sqrt(dx^2+dy^2)+eps;
            ux=dx/L; uy=dy/L;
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