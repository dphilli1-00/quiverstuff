%% =========================================================================
%  CONNECTIVITY ANALYSIS PIPELINE
%  Implements: Multi-scale Dithered Tiling  +  Modified Hausdorff Distance
%              +  LASSO Recovery  +  Permutation FDR  +  Cell Emergence
%
%  Run neural_connectivity_sim.m FIRST — this script uses the network
%  (W, cell_x, cell_y, p, D_steps) from that workspace.
%
%  Sections
%    1.  Parameters
%    2.  Prerequisites check
%    3.  Multi-trial simulation  (N_trials random stim pulses)
%    4.  Multi-scale dithered tiling  (Sec. 5 of proposal)
%    5.  Design matrix S  (stim illumination per bin per trial)
%    6.  Event detection per bin per trial
%    7.  Modified Hausdorff distance  →  response matrix D  (Sec. 4)
%    8.  LASSO + Laplacian regularisation  (Sec. 6)
%    9.  Permutation test + BH-FDR thresholding  (Sec. 6.5)
%   10.  Cell emergence  (watershed on diagonal of C)  (Sec. 6.6)
%   11.  Graph construction + visualisation  (Sec. 7)
%   12.  Ground-truth comparison
% ==========================================================================

%% =========================================================================
%  1. PARAMETERS
% ==========================================================================

% --- Trial design ---
q.N_trials  = 60;    % random stimulation trials  (≥ k·log(N_eff) from theory)
q.stim_dur  = 0.30;  % stim pulse duration (s)
q.T_win     = 1.50;  % post-stim response window (s)

% --- Spatial tiling (Sec. 5.2) ---
q.L  = 3;    % number of spatial scales
q.b0 = 8;    % base bin size (px) — ~half expected cell diameter

% --- Modified Hausdorff distance weights (Sec. 4.4) ---
q.w_s   = 1/3;   % spatial weight
q.w_I   = 1/3;   % intensity weight
q.w_t   = 1/3;   % temporal weight
% Reference scales (denominator of log(1 + d/ref) normalisation)
q.ref_s = 4;     % pixels  — roughly PSF width
q.ref_I = 0.3;   % z-score — intensity noise floor
% Max values (so normalised distances reach 1 at the boundary)
% q.max_s and q.max_t are filled automatically below from geometry

% --- Event detection ---
q.event_thresh  = 2.0;   % z-score above baseline to count as an event
q.min_peak_sep  = 3;     % min frames between events in the same bin
q.smooth_frames = 2;     % light smoothing before peak-finding (frames)

% --- LASSO (Sec. 6.2) ---
q.n_cv_folds   = 5;     % cross-validation folds for λ₁ selection
q.lambda2_rel  = 0.30;  % λ₂ = λ₁ × this  (spatial smoothness weight)
q.stim_S_thresh = 0.30; % S threshold: bins above this count as "stimulated" for M_j

% --- Thresholding (Sec. 6.5) ---
q.n_perms   = 20;    % permutation repetitions
q.fdr_alpha = 0.05;  % Benjamini-Hochberg FDR level

%% =========================================================================
%  2. PREREQUISITES CHECK
% ==========================================================================
if ~exist('W','var') || ~exist('cell_x','var') || ~exist('p','var')
    error(['Run neural_connectivity_sim.m first.\n' ...
           'This script needs: W, cell_x, cell_y, p (and ideally D_steps).']);
end

fprintf('\n=== CONNECTIVITY ANALYSIS PIPELINE ===\n');
fprintf('Network: %d cells, %d true edges\n', p.N_cells, sum(W(:)~=0));

% Resolve optional simulator outputs
if ~exist('D_steps','var')
    rng(p.rng_seed+50);
    Ds_tmp  = rand(p.N_cells).*(p.syn_delay_max-p.syn_delay_min) + p.syn_delay_min;
    D_steps = round(Ds_tmp/p.dt);
    D_steps(W==0) = 0;
end

% Cell coordinates are already in pixels (no um conversion needed)
cx_px  = cell_x;
cy_px  = cell_y;
N_px_x = p.N_px_x;
N_px_y = p.N_px_y;
sig_px = p.PSF_sigma_px;

%% =========================================================================
%  3. MULTI-TRIAL SIMULATION
%     Simulate N_trials independent short experiments, each with a random
%     stim location.  Store cell-level fluorescence traces.
%     (All downstream analysis works only from these + the stim metadata.)
% ==========================================================================
fprintf('Simulating %d random stim trials (%.1f s each)...\n', ...
        q.N_trials, q.stim_dur + q.T_win);

rng(p.rng_seed + 200);
stim_x_px = rand(q.N_trials,1) * N_px_x;   % random stim centres (pixels)
stim_y_px = rand(q.N_trials,1) * N_px_y;

% Gaussian illumination weight per cell per trial (pixel-space distances)
stim_w = zeros(p.N_cells, q.N_trials);
for j = 1:q.N_trials
    dx2 = (cell_x - stim_x_px(j)).^2;
    dy2 = (cell_y - stim_y_px(j)).^2;
    stim_w(:,j) = exp(-(dx2+dy2) / (2*p.stim_radius_px^2));
end

% Simulation time axis for one trial
dt      = p.dt;
T_trial = q.stim_dur + q.T_win + 0.05;
t_tr    = (0:dt:T_trial)';
N_t_tr  = length(t_tr);

% Decay constants
af = exp(-dt/p.tau_ca_rise);
as = exp(-dt/p.tau_ca_decay);
ay = exp(-dt/p.tau_syn);

% Edge list — includes both excitatory (+) and inhibitory (-) weights
[pre_e, post_e] = find(W ~= 0);
w_e   = W(sub2ind(size(W), pre_e, post_e));
del_e = D_steps(sub2ind(size(W), pre_e, post_e));
n_e   = length(pre_e);
max_d = max(del_e) + 2;

% Output: cell fluorescence per trial  (N_cells × N_t_tr × N_trials)
all_F = zeros(p.N_cells, N_t_tr, q.N_trials, 'single');

for j = 1:q.N_trials
    Ca_f = zeros(p.N_cells,1);
    Ca_s = zeros(p.N_cells,1);
    syn  = zeros(p.N_cells,1);
    sbuf = false(p.N_cells, max_d);

    for ti = 1:N_t_tr
        % Optogenetic drive (during stim window only)
        if t_tr(ti) < q.stim_dur
            r_light = p.r_stim_max * stim_w(:,j);
        else
            r_light = zeros(p.N_cells,1);
        end

        % Synaptic input from delayed spikes (edge list vectorised)
        syn_drv = zeros(p.N_cells,1);
        for e = 1:n_e
            past = mod(ti - del_e(e) - 1, max_d) + 1;
            if sbuf(pre_e(e), past)
                syn_drv(post_e(e)) = syn_drv(post_e(e)) + w_e(e);
            end
        end
        syn = syn*ay + syn_drv;

        % Stochastic firing — clamp prob to [0, 0.95], inhibition subtracts
        r_tot = p.r_spont + r_light + syn;
        fired = rand(p.N_cells,1) < min(0.95, max(0, 1-exp(-r_tot*dt)));
        sbuf(:, mod(ti-1,max_d)+1) = fired;

        % Calcium (alpha-function: fast rise, slow decay)
        Ca_f = Ca_f*af + fired;
        Ca_s = Ca_s*as + fired;
        Ca   = max(Ca_s - Ca_f, 0);

        all_F(:,ti,j) = single(p.F_baseline + p.dF_F_max*Ca ...
                               + p.noise_sigma*randn(p.N_cells,1));
    end
end
fprintf('  Done. Mean firing rate: %.2f Hz\n', ...
        sum(all_F(:) > 1.05*p.F_baseline) / (p.N_cells*T_trial*q.N_trials));

% --- Render pixel movies for each trial  (used by Fig-9 playback) --------
fprintf('  Rendering pixel movies for playback...\n');
frame_step_tr  = max(1, round(1 / (p.movie_fps * dt)));
frame_idx_tr   = 1 : frame_step_tr : N_t_tr;
N_frames_tr    = length(frame_idx_tr);
t_frames_tr    = t_tr(frame_idx_tr);   % time of each movie frame (s)

trial_movies_out = cell(q.N_trials, 1);
trial_t_out      = cell(q.N_trials, 1);

for j = 1:q.N_trials
    dFF_j = (squeeze(all_F(:,:,j)) - p.F_baseline) / p.F_baseline;
    mov_j = zeros(N_px_y, N_px_x, N_frames_tr, 'single');
    for fi = 1:N_frames_tr
        ti    = frame_idx_tr(fi);
        frame = zeros(N_px_y, N_px_x, 'single');
        for i = 1:p.N_cells
            frame = frame + dFF_j(i,ti) * cell_kernels(:,:,i);
        end
        mov_j(:,:,fi) = max(frame, 0);
    end
    trial_movies_out{j} = mov_j;
    trial_t_out{j}      = t_frames_tr - q.stim_dur;  % relative to stim onset
end

%% =========================================================================
%  4. MULTI-SCALE DITHERED TILING  (Sec. 5.2)
%     bin_sizes: [b0, 2·b0, 4·b0] pixels
%     Per trial, per scale: random dither (δx,δy) ∈ [0, b_ℓ)
%     Bin signal = Gaussian-PSF-weighted mean of cell fluorescence
%                  (analytically computed from PSF, no pixel array needed)
% ==========================================================================
bin_sizes = q.b0 * 2.^(0:q.L-1);   % pixels per side at each scale

% Precompute the number of bins at each scale at zero dither (upper bound)
max_bins_per_scale = zeros(1,q.L);
for ell = 1:q.L
    bs = bin_sizes(ell);
    max_bins_per_scale(ell) = ceil(N_px_x/bs) * ceil(N_px_y/bs);
end
N_bins_max = sum(max_bins_per_scale);
fprintf('Spatial tiling: %s px → max %d bins across %d scales\n', ...
        mat2str(bin_sizes), N_bins_max, q.L);

% Normalisation constants for Hausdorff metric
q.max_s = sqrt(N_px_x^2 + N_px_y^2);   % FOV diagonal (pixels)
q.max_I = 8;                     % generous max z-score difference
q.max_t = q.T_win;               % max temporal distance (s)



%% =========================================================================
%  5. DESIGN MATRIX S  (Sec. 5.3)
%     S[j, b] = fraction of bin b covered by stim Gaussian on trial j
%              = same Gaussian integral over bin using stim spot as PSF
%     Stack across all scales: S_all (N_trials × N_bins_total)
%
%  Also build bin metadata: centroid (x,y) and scale label
% ==========================================================================
fprintf('Building design matrix S...\n');

% We fix dither per trial per scale (drawn once, reused for D and S)
rng(p.rng_seed + 300);
dither_x = zeros(q.N_trials, q.L);   % in pixels
dither_y = zeros(q.N_trials, q.L);
for ell = 1:q.L
    bs = bin_sizes(ell);
    dither_x(:,ell) = rand(q.N_trials,1) * bs;
    dither_y(:,ell) = rand(q.N_trials,1) * bs;
end

% Compute S per trial (use stim_radius as PSF sigma for the stim spot, in pixels)
stim_sig_px = p.stim_radius_px;   % stim spot sigma already in pixels

% Accumulate S_all column-by-column (one block per scale)
S_all        = zeros(q.N_trials, 0);
bin_cx_all   = [];
bin_cy_all   = [];
bin_scale_all = [];
bin_nx_all   = [];
bin_ny_all   = [];

for ell = 1:q.L
    bs    = bin_sizes(ell);
    S_ell = zeros(q.N_trials, 0);

    for j = 1:q.N_trials
        dx = dither_x(j,ell);  dy = dither_y(j,ell);
        nx = ceil((N_px_x-dx)/bs);   % columns (x direction)
        ny = ceil((N_px_y-dy)/bs);   % rows    (y direction)

        % Stim location already in pixels
        sx_px = stim_x_px(j);
        sy_px = stim_y_px(j);

        sq2 = sqrt(2)*stim_sig_px;
        Sj  = zeros(1, nx*ny);
        for bxi = 1:nx
            x0 = dx+(bxi-1)*bs;  x1 = min(x0+bs, N_px_x);
            for byi = 1:ny
                y0 = dy+(byi-1)*bs;  y1 = min(y0+bs, N_px_y);
                bi = (bxi-1)*ny+byi;
                ex = (erf((x1-sx_px)/sq2)-erf((x0-sx_px)/sq2))/2;
                ey = (erf((y1-sy_px)/sq2)-erf((y0-sy_px)/sq2))/2;
                Sj(bi) = ex*ey;
            end
        end
        % Pad / trim to fixed size using trial j=1 dither as reference shape
        if j == 1
            S_ell = zeros(q.N_trials, nx*ny);
            % Store centroid metadata (based on trial-1 grid — approximate)
            for bxi=1:nx, for byi=1:ny
                bi = (bxi-1)*ny+byi;
                bin_cx_all(end+1) = dx+(bxi-0.5)*bs; %#ok<SAGROW>
                bin_cy_all(end+1) = dy+(byi-0.5)*bs; %#ok<SAGROW>
                bin_scale_all(end+1) = ell;           %#ok<SAGROW>
            end, end
            nx_ref = nx; ny_ref = ny;
        end
        % Match column count to trial-1 reference
        nb_ref = nx_ref*ny_ref;
        nb_j   = length(Sj);
        if nb_j >= nb_ref
            S_ell(j,:) = Sj(1:nb_ref);
        else
            S_ell(j,1:nb_j) = Sj;
        end
    end
    S_all = [S_all, S_ell]; %#ok<AGROW>

    % Store grid dimensions for Laplacian construction
    bin_nx_all(end+1) = nx_ref; %#ok<AGROW>
    bin_ny_all(end+1) = ny_ref; %#ok<SAGROW>
end

N_bins = size(S_all, 2);
fprintf('  S: %d trials × %d bins\n', size(S_all,1), N_bins);

%% =========================================================================
%  6. EVENT DETECTION  (Sec. 4.2)
%     For each trial j, each scale ℓ, each bin b:
%       compute fluorescence trace = Gaussian-integral-weighted cell traces
%       z-score relative to pre-stim baseline
%       detect peaks above threshold → events (x, y, I_z, t)
%
%     Returns per-trial event list:
%       events{j} = [bin_idx, x_px, y_px, I_z, t_s]   (N_ev × 5)
%     Also:
%       stim_events{j} = events in high-S bins during stim window (= M_j)
% ==========================================================================
fprintf('Detecting events in bin traces...\n');

events_resp = cell(q.N_trials, 1);   % P_{b,j}: response events per trial
events_stim = cell(q.N_trials, 1);   % M_j:     stim-region events per trial

stim_win_frames = round(q.stim_dur / dt);  % frames during stim pulse

for j = 1:q.N_trials

    ev_all = zeros(0, 5);   % [bin_idx, x, y, I_z, t]

    bin_offset = 0;
    for ell = 1:q.L
        bs = bin_sizes(ell);
        dx = dither_x(j,ell);  dy = dither_y(j,ell);
        nx = bin_nx_all(ell);  ny = bin_ny_all(ell);

        % PSF-weighted mapping: M_ell (N_bins_ell × N_cells)
        M_ell = bin_map(cx_px, cy_px, sig_px, N_px_x, N_px_y, bs, dx, dy);
        % Trim to reference grid size
        nb = nx*ny;
        if size(M_ell,1) > nb, M_ell = M_ell(1:nb,:); end
        if size(M_ell,1) < nb, M_ell(end+1:nb,:) = 0; end

        % Bin fluorescence traces: (nb × N_t_tr)
        F_j   = squeeze(all_F(:,:,j));          % N_cells × N_t_tr
        bin_F = single(M_ell) * single(F_j);    % nb × N_t_tr

        % Baseline: mean of first stim_win_frames/2 frames
        n_base = max(1, round(stim_win_frames/2));
        baseline = mean(bin_F(:, 1:n_base), 2);       % nb × 1
        baseline_std = std(bin_F(:, 1:n_base), 0, 2) + 1e-6;

        % Z-score
        bin_Z = (bin_F - baseline) ./ baseline_std;   % nb × N_t_tr

        % Peak detection per bin
        for b = 1:nb
            global_b = bin_offset + b;
            trace = double(bin_Z(b,:));

            % Smooth
            if q.smooth_frames > 1
                trace = conv(trace, ones(1,q.smooth_frames)/q.smooth_frames, 'same');
            end

            % Find local maxima above threshold
            pk_locs = [];  pk_vals = [];
            for ti = 2:N_t_tr-1
                if trace(ti) > q.event_thresh && ...
                   trace(ti) >= trace(ti-1) && trace(ti) >= trace(ti+1)
                    if isempty(pk_locs) || (ti - pk_locs(end)) >= q.min_peak_sep
                        pk_locs(end+1) = ti; %#ok<SAGROW>
                        pk_vals(end+1) = trace(ti); %#ok<SAGROW>
                    end
                end
            end

            if ~isempty(pk_locs)
                bxi = ceil(b/ny);  byi = mod(b-1,ny)+1;
                x_c = dx+(bxi-0.5)*bs;
                y_c = dy+(byi-0.5)*bs;
                for k = 1:length(pk_locs)
                    ev_all(end+1,:) = [global_b, x_c, y_c, pk_vals(k), t_tr(pk_locs(k))]; %#ok<SAGROW>
                end
            end
        end
        bin_offset = bin_offset + nb;
    end

    % Separate into stim-region events (M_j) and response events (P_{b,j})
    if isempty(ev_all)
        events_stim{j} = zeros(0,5);
        events_resp{j} = zeros(0,5);
        continue;
    end

    % M_j: events during stim window from high-S bins
    in_stim_win  = ev_all(:,5) < q.stim_dur;
    high_S_bin   = S_all(j, ev_all(:,1))' > q.stim_S_thresh;
    events_stim{j} = ev_all(in_stim_win & high_S_bin, :);

    % P_{b,j}: all events after stim onset (causal constraint applied later)
    after_onset  = ev_all(:,5) > 0;
    events_resp{j} = ev_all(after_onset, :);
end

%% =========================================================================
%  7. MODIFIED HAUSDORFF DISTANCE  →  RESPONSE MATRIX D  (Sec. 4.3–4.4)
%
%  For trial j and response bin b:
%    P_{b,j} = response events from bin b  (col 5 > 0, causal)
%    M_j     = stim-region events
%
%  Normalised point-to-point distance (Eq. from proposal):
%    d̂_s = log(1 + d_s/ref_s) / log(1 + max_s/ref_s)
%    d̂_I = log(1 + d_I/ref_I) / log(1 + max_I/ref_I)
%    d̂_t = d_t / max_t    (linear, already dimensionless)
%    d(p,m) = w_s·d̂_s + w_I·d̂_I + w_t·d̂_t
%    Causal constraint: d(p,m) = 1  if t_m ≥ t_p
%
%  d_j(b) = mean_{p ∈ P_{b,j}} [ min_{causal m ∈ M_j} d(p,m) ]
%  If P empty or no causal m: d_j(b) = 1.0
%
%  Response score: D[j,b] = 1 - d_j(b)   (high = strong causal response)
% ==========================================================================
fprintf('Computing Hausdorff response matrix D (%d × %d)...\n', q.N_trials, N_bins);

% Precompute normalisation denominators (scalar constants)
norm_s = log(1 + q.max_s/q.ref_s);
norm_I = log(1 + q.max_I/q.ref_I);

D_mat = ones(q.N_trials, N_bins);   % initialise to 1 (no-response score)

for j = 1:q.N_trials
    Mj = events_stim{j};   % [bin, x, y, I, t]  — stim events
    Pj = events_resp{j};   % [bin, x, y, I, t]  — response events

    if isempty(Mj) || isempty(Pj); continue; end

    % For each response event p, find min causal distance to any m in M_j
    n_p = size(Pj,1);
    n_m = size(Mj,1);

    % Pairwise spatial distances: n_p × n_m
    dp_x = Pj(:,2) - Mj(:,2)';   % broadcast
    dp_y = Pj(:,3) - Mj(:,3)';
    d_s  = sqrt(dp_x.^2 + dp_y.^2);   % n_p × n_m

    % Pairwise intensity differences
    d_I  = abs(Pj(:,4) - Mj(:,4)');   % n_p × n_m

    % Pairwise temporal differences  (t_p - t_m; causal iff > 0)
    d_t  = Pj(:,5) - Mj(:,5)';        % n_p × n_m

    % Normalise
    dhat_s = log(1 + d_s/q.ref_s)  / norm_s;
    dhat_I = log(1 + d_I/q.ref_I)  / norm_I;
    dhat_t = d_t / q.max_t;

    % Combined distance (clamp to [0,1])
    d_pm = q.w_s*dhat_s + q.w_I*dhat_I + q.w_t*dhat_t;
    d_pm = min(max(d_pm, 0), 1);

    % Causal constraint: set d=1 where t_m ≥ t_p
    d_pm(d_t <= 0) = 1;

    % For each response event p: min over causal m
    min_d_per_p = min(d_pm, [], 2);   % n_p × 1

    % Accumulate into D_mat by bin
    all_bins_p = Pj(:,1);   % which bin each response event came from
    unique_bins = unique(all_bins_p);
    for b = unique_bins'
        mask = (all_bins_p == b);
        hausdorff_j_b = mean(min_d_per_p(mask));   % mean (robust Hausdorff)
        D_mat(j, b) = 1 - hausdorff_j_b;           % convert to response score
    end
end

fprintf('  D matrix complete.  Mean response score: %.3f\n', mean(D_mat(:)));

%% =========================================================================
%  8. LASSO + LAPLACIAN REGULARISATION  (Sec. 6.2)
%
%  For each response bin b':
%    c_{b'} = argmin_{c≥0}  ½‖D[:,b'] − S·c‖² + λ₁‖c‖₁ + λ₂‖G·c‖²
%
%  Implementation:
%    Spatial regularisation absorbed by augmenting the system:
%      S_aug = [S; sqrt(λ₂)·G]   D_aug = [D[:,b']; 0]
%    then lasso(S_aug, D_aug) with λ₁ from CV on original rows only.
%
%  G = graph Laplacian of 4-connected within-scale bin adjacency.
% ==========================================================================
fprintf('Building bin adjacency Laplacian...\n');

% Build block-diagonal Laplacian across all scales
row_L = []; col_L = []; val_L = [];
bin_offset = 0;
for ell = 1:q.L
    nx = bin_nx_all(ell);  ny = bin_ny_all(ell);
    nb = nx*ny;

    % 4-connected adjacency within this scale's grid
    for bxi = 1:nx
        for byi = 1:ny
            bi = bin_offset + (bxi-1)*ny + byi;
            % Right neighbour
            if bxi < nx
                bj = bin_offset + bxi*ny + byi;
                row_L(end+1:end+4) = [bi bi bj bj];
                col_L(end+1:end+4) = [bi bj bi bj];
                val_L(end+1:end+4) = [1 -1 -1 1];
            end
            % Down neighbour
            if byi < ny
                bj = bi + 1;
                row_L(end+1:end+4) = [bi bi bj bj];
                col_L(end+1:end+4) = [bi bj bi bj];
                val_L(end+1:end+4) = [1 -1 -1 1];
            end
        end
    end
    bin_offset = bin_offset + nb;
end
G_lap = sparse(row_L, col_L, val_L, N_bins, N_bins);

fprintf('LASSO recovery: %d response bins (CV folds=%d)...\n', N_bins, q.n_cv_folds);

C_mat = zeros(N_bins, N_bins);   % connectivity matrix

% Select λ₁ via cross-validation on a median response bin,
% then reuse for all bins (much faster than per-bin CV)
median_col = median(D_mat, 1);
[~, ref_bin] = max(median_col);   % pick the most-active bin for CV
[B_cv, FI]   = lasso(S_all, D_mat(:,ref_bin), ...
                      'CV', q.n_cv_folds, 'Alpha', 1, 'Standardize', false);
lam1   = FI.LambdaMinMSE;
lam2   = lam1 * q.lambda2_rel;

% Augmented system for Laplacian regularisation
% full() required — lasso() does not accept sparse inputs
S_aug  = full([S_all; sqrt(lam2)*G_lap]);

parfor b_resp = 1:N_bins
    y_aug = [D_mat(:,b_resp); zeros(N_bins,1)];
    [B_all, ~] = lasso(S_aug, y_aug, 'Lambda', lam1, ...
                             'Alpha', 1, 'Standardize', false);
    coef = B_all(:,1);
    coef(coef < 0) = 0;   % enforce non-negativity (Sec 6.2)
    C_mat(:, b_resp) = coef;
end

fprintf('  λ₁=%.4f  λ₂=%.4f  Non-zero entries: %d / %d\n', ...
        lam1, lam2, sum(C_mat(:)>0), N_bins^2);

%% =========================================================================
%  9. PERMUTATION TEST + BENJAMINI-HOCHBERG FDR  (Sec. 6.5)
%
%  Null: shuffle COLUMNS of S_all (breaks stim-response relationship),
%  re-run LASSO, collect max null connectivity value per entry.
%  Threshold at FDR = q.fdr_alpha using BH procedure.
% ==========================================================================
fprintf('Permutation test (%d permutations)...\n', q.n_perms);

null_vals = zeros(q.n_perms, N_bins, N_bins);

parfor perm = 1:q.n_perms
    S_perm = S_all(:, randperm(N_bins));
    S_aug_p = full([S_perm; sqrt(lam2)*G_lap]);
    C_null = zeros(N_bins, N_bins);
    for b_resp = 1:N_bins
        y_aug = [D_mat(:,b_resp); zeros(N_bins,1)];
        [B_p, ~] = lasso(S_aug_p, y_aug, 'Lambda', lam1, ...
                          'Alpha', 1, 'Standardize', false);
        coef = max(B_p(:,1), 0);
        C_null(:,b_resp) = coef;
    end
    null_vals(perm,:,:) = C_null;
end

% Per-entry p-value: fraction of permutations with null ≥ observed
C_3d = reshape(C_mat, [1, N_bins, N_bins]);
pvals = mean(null_vals >= C_3d, 1);
pvals = squeeze(pvals);

% Benjamini-Hochberg FDR
pv_vec  = pvals(:);
[ps, si] = sort(pv_vec);
m = length(ps);
bh_thresh = 0;
for k = m:-1:1
    if ps(k) <= q.fdr_alpha * k / m
        bh_thresh = ps(k);
        break;
    end
end
C_binary = double(pvals <= bh_thresh & C_mat > 0);

n_sig = sum(C_binary(:));
fprintf('  BH threshold p=%.4f → %d significant connections\n', bh_thresh, n_sig);

%% =========================================================================
%  10. CELL EMERGENCE  (Sec. 6.6)
%      Self-connectivity diagonal → 2D map → watershed → cell segments.
% ==========================================================================
fprintf('Extracting cells from self-connectivity diagonal...\n');

% Build 2D self-connectivity image (sum across scales, at scale-1 resolution)
self_conn_img = zeros(N_px_y, N_px_x);
bin_offset = 0;
for ell = 1:q.L
    bs = bin_sizes(ell);
    nx = bin_nx_all(ell);  ny = bin_ny_all(ell);
    dx = dither_x(1,ell);  dy = dither_y(1,ell);

    for bxi = 1:nx
        for byi = 1:ny
            bi = bin_offset + (bxi-1)*ny + byi;
            x0 = min(round(dx+(bxi-1)*bs)+1, N_px_x);
            x1 = min(round(dx+bxi*bs),       N_px_x);
            y0 = min(round(dy+(byi-1)*bs)+1, N_px_y);
            y1 = min(round(dy+byi*bs),        N_px_y);
            if x1>=x0 && y1>=y0
                % Scale contribution by inverse bin area (finer bins weighted more)
                self_conn_img(y0:y1, x0:x1) = self_conn_img(y0:y1, x0:x1) ...
                    + C_mat(bi,bi) / bs^2;
            end
        end
    end
    bin_offset = bin_offset + nx*ny;
end

% Smooth and apply watershed
self_sm    = imgaussfilt(self_conn_img, sig_px*0.8);
% Watershed on inverted (finds peaks = cells)
ws_input   = -self_sm;
ws_input(self_sm < 0.2*max(self_sm(:))) = 0;  % suppress low-signal floor
L_ws       = watershed(ws_input);
cell_regions = regionprops(L_ws, self_sm, 'Centroid', 'MeanIntensity', 'PixelIdxList');

% Keep only high-intensity watershed regions (actual cells)
if ~isempty(cell_regions)
    region_I = [cell_regions.MeanIntensity];
    thresh_region = mean(region_I) + 0.5*std(region_I);
    cell_regions = cell_regions(region_I > thresh_region);
end

N_cells_est = length(cell_regions);
fprintf('  Watershed found %d candidate cells  (ground truth: %d)\n', ...
        N_cells_est, p.N_cells);

%% =========================================================================
%  11. GRAPH CONSTRUCTION + VISUALISATION  (Sec. 7)
%      Merge C_binary into cell-level connectivity by assigning each bin
%      to its nearest watershed cell, then majority-voting.
% ==========================================================================
fprintf('Building directed graph...\n');

% Assign each bin to nearest discovered cell (in pixel space)
if N_cells_est > 0
    cell_cxpy = zeros(N_cells_est,2);
    for ci = 1:N_cells_est
        cell_cxpy(ci,:) = cell_regions(ci).Centroid;  % (col=x, row=y) in px
    end

    % Map each bin centroid → nearest cell
    bin_to_cell = zeros(N_bins,1);
    for b = 1:N_bins
        bx = bin_cx_all(b);  by = bin_cy_all(b);
        [~, nearest] = min((cell_cxpy(:,1)-bx).^2 + (cell_cxpy(:,2)-by).^2);
        bin_to_cell(b) = nearest;
    end

    % Cell-level connectivity: C_cell(i,j) = mean of C_binary over bin pairs
    C_cell = zeros(N_cells_est, N_cells_est);
    for src = 1:N_cells_est
        for tgt = 1:N_cells_est
            if src == tgt; continue; end
            src_bins = find(bin_to_cell == src);
            tgt_bins = find(bin_to_cell == tgt);
            if ~isempty(src_bins) && ~isempty(tgt_bins)
                block = C_binary(src_bins, tgt_bins);
                C_cell(src,tgt) = mean(block(:));
            end
        end
    end
    % Threshold cell-level connectivity
    C_cell_bin = C_cell > 0.3;
else
    C_cell_bin = [];
end

%% =========================================================================
%  12. VISUALISATION
%      Matches the look of neural_connectivity_sim.m:
%        Fig 4  — Design matrix S + Response matrix D
%        Fig 5  — Recovered C matrix  (continuous + thresholded)
%        Fig 6  — Self-connectivity map + watershed  (cell emergence)
%        Fig 7  — Bin-activity raster + z-score traces  (Fig-2 style)
%        Fig 8  — Estimated graph vs ground-truth  (Fig-1 arrowhead style)
%        Fig 9  — Interactive per-trial movie playback  (Fig-3 style)
% ==========================================================================

dark        = [0.07 0.07 0.10];
theta_c     = linspace(0, 2*pi, 120);
stim_colors = {[1.0 0.9 0.2],[0.2 1.0 0.7],[1.0 0.5 0.2],[0.8 0.2 1.0]};

% ---- Figure 4: Design matrix S + Response matrix D ----------------------
fig4 = figure('Name','Design & Response Matrices', ...
              'Position',[40 60 900 400],'Color',dark);

ax_S = subplot(1,2,1,'Parent',fig4);
imagesc(ax_S, S_all);  colormap(ax_S, hot);  colorbar(ax_S);
xlabel(ax_S,'Bin index');  ylabel(ax_S,'Trial');
title(ax_S,'Design matrix S  (stim coverage per bin)', ...
    'Color','w','FontWeight','normal');
set(ax_S,'Color',dark,'XColor','w','YColor','w');

ax_D = subplot(1,2,2,'Parent',fig4);
imagesc(ax_D, D_mat);  colormap(ax_D, hot);  colorbar(ax_D);
xlabel(ax_D,'Bin index');  ylabel(ax_D,'Trial');
title(ax_D,'Response matrix D  (1 \minus Hausdorff distance)', ...
    'Color','w','FontWeight','normal');
set(ax_D,'Color',dark,'XColor','w','YColor','w');
set(fig4,'Color',dark);

% ---- Figure 5: Recovered connectivity matrix ----------------------------
fig5 = figure('Name','Recovered C matrix', ...
              'Position',[40 500 900 400],'Color',dark);

ax_C = subplot(1,2,1,'Parent',fig5);
imagesc(ax_C, C_mat);  colormap(ax_C, hot);  colorbar(ax_C);
xlabel(ax_C,'Response bin');  ylabel(ax_C,'Source bin');
title(ax_C,'Connectivity C  (LASSO, continuous)', ...
    'Color','w','FontWeight','normal');
set(ax_C,'Color',dark,'XColor','w','YColor','w');

ax_Cb = subplot(1,2,2,'Parent',fig5);
imagesc(ax_Cb, C_binary);
colormap(ax_Cb, [dark; 0.9 0.5 0.1]);
xlabel(ax_Cb,'Response bin');  ylabel(ax_Cb,'Source bin');
title(ax_Cb, sprintf('Thresholded C  (%d connections, FDR=%.0f%%)', ...
    n_sig, 100*q.fdr_alpha), 'Color','w','FontWeight','normal');
set(ax_Cb,'Color',dark,'XColor','w','YColor','w');
set(fig5,'Color',dark);

% ---- Figure 6: Self-connectivity map + watershed  (cell emergence) ------
fig6 = figure('Name','Cell Emergence', ...
              'Position',[960 60 560 530],'Color',dark);

ax_ws = axes(fig6,'Color',dark,'XColor','w','YColor','w');
imagesc(ax_ws, self_sm);  colormap(ax_ws, hot);
hold(ax_ws,'on');

ws_bnd  = (imdilate(L_ws,ones(3)) - L_ws) > 0;
ws_rgba = cat(3, zeros(N_px), ones(N_px)*0.8, zeros(N_px));
imagesc(ax_ws, ws_rgba, 'AlphaData', double(ws_bnd)*0.7);

if N_cells_est > 0
    scatter(ax_ws, cell_cxpy(:,1), cell_cxpy(:,2), 60, 'o', 'filled', ...
        'MarkerFaceColor',[0.2 0.8 1],'MarkerEdgeColor','w','LineWidth',0.8);
end
scatter(ax_ws, cx_px, cy_px, 25, '+', 'MarkerEdgeColor','w','LineWidth',1.2);

axis(ax_ws,'image','off');
title(ax_ws, sprintf('Self-connectivity map + watershed  (%d cells found)', ...
    N_cells_est), 'Color','w','FontWeight','normal');
legend(ax_ws, {'Discovered','Ground truth'}, ...
    'TextColor','w','Color',dark,'EdgeColor','none');
set(fig6,'Color',dark);

% ---- Figure 7: Bin activity raster + z-score traces  (Fig-2 style) ------
% Top-N most-driven bins: raster over trials (top panel),
% z-score traces for trial 1 stacked below (bottom two panels).
fig7 = figure('Name','Bin Activity', ...
              'Position',[40 940 900 560],'Color',dark);

n_show_bins  = min(12, N_bins);
[~, hot_bins] = sort(mean(D_mat, 1), 'descend');
hot_bins      = hot_bins(1:n_show_bins);
cmap_tr       = lines(n_show_bins);

% --- Raster panel ---
ax_rast = subplot(3,1,1,'Parent',fig7);
set(ax_rast,'Color',dark,'XColor','w','YColor','w');
hold(ax_rast,'on');
for bi = 1:n_show_bins
    active = find(D_mat(:, hot_bins(bi)) > 0.5);
    plot(ax_rast, active, bi*ones(size(active)), ...
        '|', 'Color', cmap_tr(bi,:), 'MarkerSize', 6);
end
% Shade stim onset region (all trials have stim at t=0 in trial time)
patch(ax_rast, [0 1 1 0]*0.5 + 0.5, [0 0 n_show_bins+1 n_show_bins+1], ...
    stim_colors{1}, 'FaceAlpha',0.12,'EdgeColor','none');
xlim(ax_rast,[0 q.N_trials+1]);  ylim(ax_rast,[0 n_show_bins+1]);
set(ax_rast,'YTick',[],'Layer','top');
ylabel(ax_rast,'Bin (top driven)');
title(ax_rast,'Driven-bin raster  (D > 0.5  per trial)', ...
    'Color','w','FontWeight','normal');

% --- z-score trace panel (trial 1) ---
ax_tr = subplot(3,1,[2 3],'Parent',fig7);
set(ax_tr,'Color',dark,'XColor','w','YColor','w');
hold(ax_tr,'on');
offset = 6;

% Recompute bin z-scores for trial 1 using scale 1 (smallest bins)
ell1 = 1;
bs1  = bin_sizes(ell1);
dx1  = dither_x(1,ell1);  dy1 = dither_y(1,ell1);
nx1  = bin_nx_all(ell1);  ny1 = bin_ny_all(ell1);
nb1  = nx1*ny1;
M1   = bin_map(cx_px, cy_px, sig_px, N_px_x, N_px_y, bs1, dx1, dy1);
if size(M1,1) > nb1, M1=M1(1:nb1,:); end
if size(M1,1) < nb1, M1(end+1:nb1,:)=0; end
F_j1     = squeeze(all_F(:,:,1));
bin_F1   = single(M1) * single(F_j1);
n_base1  = max(1, round(stim_win_frames/2));
mu1      = mean(bin_F1(:,1:n_base1),2);
sd1      = std(bin_F1(:,1:n_base1),0,2)+1e-6;
bin_Z1   = double((bin_F1 - mu1) ./ sd1);

for bi = 1:n_show_bins
    b = hot_bins(bi);
    if b <= nb1
        plot(ax_tr, t_tr, bin_Z1(b,:) + (bi-1)*offset, ...
            'Color', cmap_tr(bi,:), 'LineWidth', 0.9);
        text(ax_tr, -0.03, (bi-1)*offset, sprintf('b%d',b), ...
            'Color', cmap_tr(bi,:), 'FontSize', 7, ...
            'HorizontalAlignment','right');
    end
end
% Shade stim window
patch(ax_tr, [0 q.stim_dur q.stim_dur 0], ...
    [-offset -offset n_show_bins*offset+offset n_show_bins*offset+offset], ...
    stim_colors{1}, 'FaceAlpha',0.10,'EdgeColor','none');
text(ax_tr, q.stim_dur/2, n_show_bins*offset+offset*0.7, 'stim', ...
    'Color',stim_colors{1},'FontSize',8,'HorizontalAlignment','center');

xlim(ax_tr,[t_tr(1) t_tr(end)]);
ylim(ax_tr,[-offset n_show_bins*offset+offset]);
xlabel(ax_tr,'Time (s)');  ylabel(ax_tr,'z-score (stacked)');
title(ax_tr, sprintf('Bin z-score traces  (trial 1,  top %d bins)', n_show_bins), ...
    'Color','w','FontWeight','normal');
set(fig7,'Color',dark);

% ---- Figure 8: Estimated graph vs ground truth  (Fig-1 arrowhead style) -
fig8 = figure('Name','Graph Comparison', ...
              'Position',[960 610 960 500],'Color',dark);

% --- Estimated graph ---
ax_est = subplot(1,2,1,'Parent',fig8);
set(ax_est,'Color',dark,'XColor','w','YColor','w');
hold(ax_est,'on');
if N_cells_est > 0
    for src = 1:N_cells_est
        for tgt = 1:N_cells_est
            if C_cell_bin(src,tgt)
                sx=cell_cxpy(src,1); sy=cell_cxpy(src,2);
                tx=cell_cxpy(tgt,1); ty=cell_cxpy(tgt,2);
                d=sqrt((tx-sx)^2+(ty-sy)^2)+eps;
                ux=(tx-sx)/d; uy=(ty-sy)/d;
                mx=sx*0.25+tx*0.75; my=sy*0.25+ty*0.75;
                hw=3; hl=6;
                line(ax_est,[sx tx],[sy ty],'Color',[0.3 0.6 1 0.6],'LineWidth',1);
                fill(ax_est,[mx+hl*ux, mx-hw*uy, mx+hw*uy], ...
                            [my+hl*uy, my+hw*ux, my-hw*ux], ...
                    [0.3 0.6 1],'FaceAlpha',0.7,'EdgeColor','none');
            end
        end
    end
    est_out = sum(C_cell_bin, 2);
    scatter(ax_est, cell_cxpy(:,1), cell_cxpy(:,2), 90, est_out, ...
        'filled','MarkerEdgeColor','w','LineWidth',0.6);
    colormap(ax_est, hot);
    caxis(ax_est,[0 max(est_out)+1]);
    cb_est = colorbar(ax_est);  cb_est.Color='w';
    ylabel(cb_est,'Est. out-degree','Color','w');
end
axis(ax_est,[0 N_px_x 0 N_px_y]);
xlabel(ax_est,'x (px)');  ylabel(ax_est,'y (px)');
title(ax_est, sprintf('Estimated  |  %d cells,  %d edges', ...
    N_cells_est, sum(C_cell_bin(:))), 'Color','w','FontWeight','normal');
grid(ax_est,'on');  ax_est.GridAlpha=0.06;

% --- Ground-truth graph ---
ax_gt = subplot(1,2,2,'Parent',fig8);
set(ax_gt,'Color',dark,'XColor','w','YColor','w');
hold(ax_gt,'on');
for i = 1:p.N_cells
    for j2 = 1:p.N_cells
        if W(i,j2) ~= 0
            sx=cx_px(i); sy=cy_px(i);
            tx=cx_px(j2); ty=cy_px(j2);
            d=sqrt((tx-sx)^2+(ty-sy)^2)+eps;
            ux=(tx-sx)/d; uy=(ty-sy)/d;
            mx=sx*0.25+tx*0.75; my=sy*0.25+ty*0.75;
            alph = min(0.8, abs(W(i,j2))/p.w_excit_mean*0.4);
            hw=2; hl=4;
            if is_excit(i), ecol=[0.3 0.6 1.0]; else, ecol=[1.0 0.3 0.3]; end
            line(ax_gt,[sx tx],[sy ty],'Color',[ecol alph],'LineWidth',0.8);
            fill(ax_gt,[mx+hl*ux, mx-hw*uy, mx+hw*uy], ...
                       [my+hl*uy, my+hw*ux, my-hw*ux], ...
                ecol,'FaceAlpha',alph,'EdgeColor','none');
        end
    end
end
scatter(ax_gt, cx_px(is_excit),  cy_px(is_excit),  70, ...
    [0.3 0.6 1.0],'filled','MarkerEdgeColor','w','LineWidth',0.6);
scatter(ax_gt, cx_px(~is_excit), cy_px(~is_excit), 70, ...
    [1.0 0.3 0.3],'filled','MarkerEdgeColor','w','LineWidth',0.6);
axis(ax_gt,[0 N_px_x 0 N_px_y]);
xlabel(ax_gt,'x (px)');  ylabel(ax_gt,'y (px)');
title(ax_gt, sprintf('Ground truth  |  %d cells,  %d edges', ...
    p.N_cells, sum(W(:)~=0)), 'Color','w','FontWeight','normal');
grid(ax_gt,'on');  ax_gt.GridAlpha=0.06;
set(fig8,'Color',dark);

% ---- Figure 9: Interactive per-trial movie playback  (Fig-3 style) ------
fprintf('Opening per-trial movie window (close to stop)...\n');

fig9 = figure('Name','Per-Trial Calcium Movie', ...
              'Position',[40 60 600 580],'Color',[0.05 0.05 0.08]);

ax_mov = axes(fig9, 'Position',[0.05 0.10 0.82 0.82]);
him    = imagesc(ax_mov, zeros(N_px_y, N_px_x, 'single'));
colormap(ax_mov, hot);  caxis(ax_mov,[0 1]);
axis(ax_mov,'image','off');
cb9 = colorbar(ax_mov);  cb9.Color='w';
ylabel(cb9,'ΔF/F (norm)','Color','w');
hold(ax_mov,'on');

% Single stim circle handle — position updated each trial
h_circ = plot(ax_mov, NaN, NaN, '--', 'Color',[1 1 1 0], 'LineWidth',1.8);
htxt9  = title(ax_mov, '', 'Color','w','FontSize',11,'FontWeight','normal');
set(fig9,'Color',[0.05 0.05 0.08]);

pause_time = 1 / p.movie_fps;

for j = 1:q.N_trials
    if ~ishandle(fig9); break; end

    mov_j  = single(trial_movies_out{j});
    trel_j = trial_t_out{j};
    n_fr_j = size(mov_j, 3);

    % Normalise this trial for display  (same approach as sim's mov_d)
    f_mx      = prctile(mov_j(:), 99.5) + eps;
    mov_disp  = min(mov_j / f_mx, 1);

    sc     = stim_colors{mod(j-1,4)+1};
    scx_px = stim_x_px(j);
    scy_px = stim_y_px(j);
    r_circ = p.stim_radius_px;

    for fi = 1:n_fr_j
        if ~ishandle(fig9); break; end

        him.CData = mov_disp(:,:,fi);

        % Flash stim circle during the stim window, fade after
        cur_t = trel_j(fi);
        if cur_t >= 0 && cur_t < q.stim_dur
            h_circ.XData  = scx_px + r_circ*cos(theta_c);
            h_circ.YData  = scy_px + r_circ*sin(theta_c);
            h_circ.Color  = [sc 0.9];
        else
            h_circ.Color  = [sc 0.0];
        end

        htxt9.String = sprintf('Trial %d / %d    t = %+.2f s', ...
                               j, q.N_trials, cur_t);
        drawnow limitrate;
        pause(pause_time);
    end

    if ~ishandle(fig9); break; end
    pause(0.25);   % brief gap between trials
end

%% =========================================================================
%  12. GROUND-TRUTH COMPARISON
%      Match discovered cells to true cells (nearest centroid).
%      For matched cell pairs, compare recovered edges to true edges.
% ==========================================================================
fprintf('\n=== GROUND-TRUTH COMPARISON ===\n');

if N_cells_est > 0 && ~isempty(C_cell_bin)
    % Match discovered → true cells
    match_true = zeros(N_cells_est,1);
    used = false(p.N_cells,1);
    for ci = 1:N_cells_est
        dists = (cx_px - cell_cxpy(ci,1)).^2 + (cy_px - cell_cxpy(ci,2)).^2;
        dists(used) = inf;
        [d_min, best] = min(dists);
        if sqrt(d_min) < 2*sig_px   % within 2 PSF widths = valid match
            match_true(ci) = best;
            used(best) = true;
        end
    end

    % Build matched ground-truth matrix
    matched_idx = find(match_true > 0);
    N_m = length(matched_idx);
    W_match = zeros(N_m, N_m);
    C_match = zeros(N_m, N_m);
    for i = 1:N_m
        for j2 = 1:N_m
            if i~=j2
                W_match(i,j2) = W(match_true(matched_idx(i)), match_true(matched_idx(j2))) ~= 0;
                C_match(i,j2) = C_cell_bin(matched_idx(i), matched_idx(j2));
            end
        end
    end

    TP = sum(W_match(:) & C_match(:));
    FP = sum(~W_match(:) & C_match(:));
    FN = sum(W_match(:) & ~C_match(:));
    TN = sum(~W_match(:) & ~C_match(:));

    prec = TP / max(TP+FP,1);
    rec  = TP / max(TP+FN,1);
    f1   = 2*prec*rec / max(prec+rec, 1e-9);

    fprintf('  Matched %d/%d discovered cells to ground-truth cells\n', N_m, N_cells_est);
    fprintf('  TP=%d  FP=%d  FN=%d  TN=%d\n', TP, FP, FN, TN);
    fprintf('  Precision=%.2f  Recall=%.2f  F1=%.2f\n', prec, rec, f1);
else
    fprintf('  No matched cells — increase N_trials or adjust thresholds.\n');
end

fprintf('\nPipeline complete.\n');

% Helper: compute (N_bins × N_cells) PSF-weighted mapping matrix
% using separable Gaussian integrals (erf).  Bin b covers [x0,x1)×[y0,y1).
    function M = bin_map(cx, cy, sig, N_px_x, N_px_y, bs, dx, dy)  %#ok<DEFNU>
        nx  = ceil((N_px_x-dx)/bs);
        ny  = ceil((N_px_y-dy)/bs);
        Nb  = nx*ny;
        Nc  = length(cx);
        M   = zeros(Nb, Nc);
        sq2 = sqrt(2)*sig;
        for bxi = 1:nx
            x0 = dx + (bxi-1)*bs;
            x1 = min(x0+bs, N_px_x);
            for byi = 1:ny
                y0 = dy + (byi-1)*bs;
                y1 = min(y0+bs, N_px_y);
                bi = (bxi-1)*ny + byi;
                ex = (erf((x1-cx)/sq2) - erf((x0-cx)/sq2))/2;
                ey = (erf((y1-cy)/sq2) - erf((y0-cy)/sq2))/2;
                M(bi,:) = (ex.*ey)';
            end
        end
    end
