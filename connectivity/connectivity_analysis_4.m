%% =========================================================================
%  FLUORESCENT NEURAL CONNECTIVITY SIMULATOR + ANALYSIS PIPELINE
%
%  Part 1  — Directed network of optogenetically stimulated neurons imaged
%             with calcium fluorescence.  Fully parameterised.
%
%  Part 2  — Connectivity analysis:
%               Multi-scale Dithered Tiling  +  Modified Hausdorff Distance
%             + LASSO Recovery  +  Permutation FDR  +  Cell Emergence
%
%  Sections
%    SIM  1.  Simulator parameters
%    SIM  2.  Setup
%    SIM  3.  Build directed network
%    SIM  4.  Precompute stimulation profiles + PSF kernels
%    SIM  5.  Simulation loop
%    SIM  6.  Render movie frames
%    SIM  7.  Figure 1 — Directed network graph
%    SIM  8.  Figure 2 — Raster & fluorescence traces
%    SIM  9.  Figure 3 — Interactive calcium-imaging movie
%    ANA  1.  Analysis parameters
%    ANA  2.  Multi-trial simulation  (N_trials random stim pulses)
%    ANA  3.  Multi-scale dithered tiling
%    ANA  4.  Design matrix S
%    ANA  5.  Event detection per bin per trial
%    ANA  6.  Modified Hausdorff distance → response matrix D
%    ANA  7.  LASSO + Laplacian regularisation
%    ANA  8.  Permutation test + BH-FDR thresholding
%    ANA  9.  Cell emergence (watershed on diagonal of C)
%    ANA 10.  Graph construction
%    ANA 11.  Visualisation  (Figures 4–9)
%    ANA 12.  Ground-truth comparison
% ==========================================================================
clear; close all; clc;

%% =========================================================================
%  SIM 1.  SIMULATOR PARAMETERS
% ==========================================================================

% --- Network ---
p.N_cells   = 40;      % number of neurons
p.conn_prob = 0.07;    % probability of a directed edge between any pair

% --- Cell types (E/I) ---
p.frac_excit    = 0.80;   % fraction of excitatory cells
p.w_excit_mean  = 0.15;   % mean excitatory synaptic weight (small PSP)
p.w_inhib_mean  = 0.25;   % mean inhibitory weight (magnitude)
p.w_std_frac    = 0.30;   % weight std as fraction of mean

% --- Camera FOV (pixels) — defines the physical imaging region ---
p.N_px_x = 800;   % frame width  (pixels)
p.N_px_y = 80;    % frame height (pixels)

% --- Time ---
p.dt = 1/500;   % simulation timestep (s) — 500 Hz

% --- Spontaneous firing ---
p.r_spont = 0.0;   % spontaneous firing rate per cell (Hz)

% --- Optogenetic stimulation ---
p.n_stims        = 100;     % number of stimulation pulses
p.stim_dur       = 0.5;    % duration of each pulse (s)
p.stim_min_isi   = 5.0;    % minimum onset-to-onset interval (s)
p.stim_radius_px = 80;     % Gaussian illumination sigma (pixels)
p.r_stim_max     = 30;     % peak firing rate at stim centre (Hz)
p.rng_seed = 42;

% Generate random stim onset times (exactly stim_min_isi apart)
rng(p.rng_seed + 1);   % separate seed so network topology is unaffected
stim_onsets = zeros(p.n_stims, 1);
stim_onsets(1) = p.stim_min_isi;
for s = 2:p.n_stims
    stim_onsets(s) = stim_onsets(s-1) + p.stim_min_isi;
end

stim_xy = [rand(p.n_stims,1)*p.N_px_x, rand(p.n_stims,1)*p.N_px_y];
p.stim_pulses = [stim_onsets, repmat(p.stim_dur, p.n_stims, 1), stim_xy];
p.T           = ceil(stim_onsets(end) + p.stim_dur + 2);

% --- Synaptic dynamics ---
p.tau_syn       = 0.25;   % synaptic current decay time constant (s)
p.syn_delay_min = 0.04;   % min axonal/synaptic delay (s)
p.syn_delay_max = 0.18;   % max axonal/synaptic delay (s)

% --- Calcium / fluorescence ---
p.tau_ca_rise  = 0.05;   % calcium rise time constant (s)
p.tau_ca_decay = 1.20;   % calcium decay time constant (s)
p.dF_F_max     = 2.5;    % peak ΔF/F per action potential
p.F_baseline   = 1.0;    % resting fluorescence (arbitrary units)
p.noise_sigma  = 0.04;   % Gaussian shot noise on fluorescence

% --- Imaging / rendering ---
p.PSF_sigma_px = 2.5;    % microscope PSF sigma (pixels)
p.movie_fps    = 20;     % playback frame rate (frames/s)

% --- Random seed (set to 0 to use clock) ---
p.rng_seed = 42;

%% =========================================================================
%  SIM 2.  SETUP
% ==========================================================================
if p.rng_seed > 0; rng(p.rng_seed); else; rng('shuffle'); end

t      = 0 : p.dt : p.T;
N_t    = length(t);
N_px_x = p.N_px_x;
N_px_y = p.N_px_y;

% Shared display colours (used in both sim and analysis figures)
theta_c     = linspace(0, 2*pi, 120);
stim_colors = {[1.0 0.9 0.2],[0.2 1.0 0.7],[1.0 0.5 0.2],[0.8 0.2 1.0]};

%% =========================================================================
%  SIM 3.  BUILD DIRECTED NETWORK
% ==========================================================================
% Cell positions in pixel coordinates
cell_x = rand(p.N_cells, 1) * N_px_x;
cell_y = rand(p.N_cells, 1) * N_px_y;

% Cell types: excitatory (+1) or inhibitory (-1)
is_excit  = rand(p.N_cells, 1) < p.frac_excit;
cell_type = is_excit*2 - 1;   %#ok<NASGU>  % +1 or -1

% Signed weight matrix: W(i,j) = synaptic strength i->j
% Sign set by pre-synaptic cell type (Dale's law)
W = zeros(p.N_cells);
for i = 1:p.N_cells
    for j = 1:p.N_cells
        if i ~= j && rand() < p.conn_prob
            if is_excit(i)
                w =  p.w_excit_mean * (1 + p.w_std_frac*randn());
            else
                w = -p.w_inhib_mean * (1 + p.w_std_frac*randn());
            end
            W(i,j) = w;
        end
    end
end

% Synaptic delays (converted to timestep counts)
D_s     = rand(p.N_cells) .* (p.syn_delay_max - p.syn_delay_min) + p.syn_delay_min;
D_steps = round(D_s / p.dt);
D_steps(W == 0) = 0;

n_excit = sum(is_excit);
n_inhib = p.N_cells - n_excit;
n_edges = sum(W(:) ~= 0);
fprintf('Network: %d cells (%dE/%dI), %d directed edges  (%.1f%% density)\n', ...
    p.N_cells, n_excit, n_inhib, n_edges, 100*n_edges/(p.N_cells*(p.N_cells-1)));

%% =========================================================================
%  SIM 4.  PRECOMPUTE: Stimulation profiles, PSF kernels
% ==========================================================================
N_pulses = size(p.stim_pulses, 1);
stim_profile = zeros(p.N_cells, N_pulses);
for s = 1:N_pulses
    dx = cell_x - p.stim_pulses(s,3);
    dy = cell_y - p.stim_pulses(s,4);
    stim_profile(:,s) = exp(-(dx.^2 + dy.^2) / (2*p.stim_radius_px^2));
end

% PSF kernel for each cell on the rectangular image grid (N_px_y x N_px_x)
[PX, PY] = meshgrid(1:N_px_x, 1:N_px_y);   % cols=x, rows=y
sig_px   = p.PSF_sigma_px;

cell_kernels = zeros(N_px_y, N_px_x, p.N_cells, 'single');
for i = 1:p.N_cells
    g = exp(-((PX - cell_x(i)).^2 + (PY - cell_y(i)).^2) / (2*sig_px^2));
    cell_kernels(:,:,i) = single(g / (max(g(:)) + eps));
end

%% =========================================================================
%  SIM 5.  SIMULATION LOOP
% ==========================================================================
fprintf('Simulating %.1f s at dt=%.4f s  (%d steps)...\n', p.T, p.dt, N_t);

spikes   = false(p.N_cells, N_t);
F_traces = zeros(p.N_cells, N_t, 'single');

Ca_fast = zeros(p.N_cells, 1);
Ca_slow = zeros(p.N_cells, 1);
syn_in  = zeros(p.N_cells, 1);

max_delay  = max(D_steps(:)) + 2;
spike_buf  = false(p.N_cells, max_delay);

alpha_fast = exp(-p.dt / p.tau_ca_rise);
alpha_slow = exp(-p.dt / p.tau_ca_decay);
alpha_syn  = exp(-p.dt / p.tau_syn);

% Precompute edge lists for vectorised synaptic input
[pre_e, post_e] = find(W ~= 0);
w_e   = W(sub2ind(size(W), pre_e, post_e));
del_e = D_steps(sub2ind(size(W), pre_e, post_e));

for ti = 1:N_t

    % Active stimulus pulses
    r_light = zeros(p.N_cells, 1);
    for s = 1:N_pulses
        t_on  = p.stim_pulses(s,1);
        t_off = t_on + p.stim_pulses(s,2);
        if t(ti) >= t_on && t(ti) < t_off
            r_light = r_light + p.r_stim_max * stim_profile(:,s);
        end
    end

    % Delayed synaptic input (vectorised over edges)
    past_idx   = mod(ti - del_e - 1, max_delay) + 1;
    fired_past = spike_buf(sub2ind(size(spike_buf), pre_e, past_idx));
    syn_drive  = accumarray(post_e, w_e .* fired_past, [p.N_cells, 1]);

    % Synaptic current (leaky integrator)
    syn_in = syn_in * alpha_syn + syn_drive;

    % Stochastic spike generation
    r_total = p.r_spont + r_light + syn_in;
    p_fire  = min(0.95, max(0, 1 - exp(-r_total * p.dt)));
    fired   = rand(p.N_cells, 1) < p_fire;

    spikes(:, ti)                          = fired;
    spike_buf(:, mod(ti-1, max_delay) + 1) = fired;

    % Calcium dynamics (alpha-function)
    Ca_fast = Ca_fast * alpha_fast + fired;
    Ca_slow = Ca_slow * alpha_slow + fired;
    Ca      = max(Ca_slow - Ca_fast, 0);

    % Fluorescence
    F_traces(:, ti) = single(p.F_baseline + p.dF_F_max * Ca ...
                             + p.noise_sigma * randn(p.N_cells, 1));
end

fprintf('Done. Total spikes: %d  (mean rate %.2f Hz)\n', ...
    sum(spikes(:)), sum(spikes(:)) / (p.N_cells * p.T));

%% =========================================================================
%  SIM 6.  RENDER MOVIE FRAMES
% ==========================================================================
fprintf('Rendering movie frames (first 30 s)...\n');

frame_step    = max(1, round(1 / (p.movie_fps * p.dt)));
t_movie_end   = min(round(30 / p.dt), N_t);
frame_idx     = 1 : frame_step : t_movie_end;
N_frames      = length(frame_idx);

movie_frames = zeros(N_px_y, N_px_x, N_frames, 'single');
dFF_traces   = (F_traces - p.F_baseline) / p.F_baseline;

for fi = 1:N_frames
    ti    = frame_idx(fi);
    dFF_i = dFF_traces(:, ti);
    frame = zeros(N_px_y, N_px_x, 'single');
    for i = 1:p.N_cells
        frame = frame + dFF_i(i) * cell_kernels(:,:,i);
    end
    movie_frames(:,:,fi) = max(frame, 0);
end

f_max = prctile(movie_frames(:), 99.5);
mov_d = min(movie_frames / (f_max + eps), 1);

%% =========================================================================
%  SIM 7.  FIGURE 1: Directed Network Graph
% ==========================================================================
fig1 = figure('Name','Directed Network','Position',[20 740 880 280], ...
              'Color',[0.07 0.07 0.10]);
ax1  = axes(fig1, 'Color',[0.07 0.07 0.10], 'XColor','w', 'YColor','w');
hold(ax1,'on');

for i = 1:p.N_cells
    for j = 1:p.N_cells
        if W(i,j) ~= 0
            if is_excit(i)
                ecol = [0.35 0.65 1.0];
            else
                ecol = [1.0 0.35 0.35];
            end
            alph = min(0.8, abs(W(i,j)) / p.w_excit_mean * 0.4);
            line(ax1, [cell_x(i) cell_x(j)], [cell_y(i) cell_y(j)], ...
                'Color', [ecol alph], 'LineWidth', 0.7);
            mx  = cell_x(i)*0.25 + cell_x(j)*0.75;
            my  = cell_y(i)*0.25 + cell_y(j)*0.75;
            dx  = cell_x(j) - cell_x(i);
            dy  = cell_y(j) - cell_y(i);
            len = sqrt(dx^2+dy^2)+eps;
            ux=dx/len; uy=dy/len;
            hw=2; hl=5;
            fill(ax1, [mx+hl*ux, mx-hw*uy, mx+hw*uy], ...
                      [my+hl*uy, my+hw*ux, my-hw*ux], ...
                ecol, 'FaceAlpha',alph,'EdgeColor','none');
        end
    end
end

for s = 1:N_pulses
    sc = stim_colors{mod(s-1,4)+1};
    plot(ax1, p.stim_pulses(s,3) + p.stim_radius_px*cos(theta_c), ...
              p.stim_pulses(s,4) + p.stim_radius_px*sin(theta_c), ...
         '--', 'Color',[sc 0.7], 'LineWidth',1.4);
    text(ax1, p.stim_pulses(s,3), p.stim_pulses(s,4)-p.stim_radius_px-3, ...
        sprintf('Stim %d',s), 'Color',sc, 'FontSize',7.5, ...
        'HorizontalAlignment','center');
end

scatter(ax1, cell_x(is_excit),  cell_y(is_excit),  70, ...
    [0.3 0.6 1.0], 'filled','MarkerEdgeColor','w','LineWidth',0.5);
scatter(ax1, cell_x(~is_excit), cell_y(~is_excit), 70, ...
    [1.0 0.3 0.3], 'filled','MarkerEdgeColor','w','LineWidth',0.5);

legend(ax1, {'Excitatory','Inhibitory'}, ...
    'TextColor','w','Color',[0.07 0.07 0.10],'EdgeColor','none', ...
    'Location','northeast');

axis(ax1,[0 N_px_x 0 N_px_y]);
xlabel(ax1,'x (px)'); ylabel(ax1,'y (px)');
title(ax1, sprintf('Directed Network  |  %dE / %dI cells,  %d edges', ...
    n_excit, n_inhib, n_edges), 'Color','w','FontWeight','normal');
grid(ax1,'on'); ax1.GridAlpha=0.08;

%% =========================================================================
%  SIM 8.  FIGURE 2: Raster & Fluorescence Traces
% ==========================================================================
fig2 = figure('Name','Raster & Fluorescence','Position',[20 160 880 560], ...
              'Color',[0.07 0.07 0.10]);

shade_stim = @(ax) arrayfun(@(s) patch(ax, ...
    [p.stim_pulses(s,1) p.stim_pulses(s,1)+p.stim_pulses(s,2) ...
     p.stim_pulses(s,1)+p.stim_pulses(s,2) p.stim_pulses(s,1)], ...
    [ax.YLim(1) ax.YLim(1) ax.YLim(2) ax.YLim(2)], ...
    stim_colors{mod(s-1,4)+1}, 'FaceAlpha',0.12,'EdgeColor','none'), ...
    1:N_pulses);

[~, sort_idx] = sort(cell_x);

ax_rast = subplot(3,1,1,'Parent',fig2);
set(ax_rast,'Color',[0.07 0.07 0.10],'XColor','w','YColor','w');
hold(ax_rast,'on');
for ci = 1:p.N_cells
    cell_i  = sort_idx(ci);
    spike_t = t(spikes(cell_i,:));
    col     = [0.4 0.7 1.0];
    if ~is_excit(cell_i), col = [1.0 0.4 0.4]; end
    plot(ax_rast, spike_t, ci*ones(size(spike_t)), '|', ...
        'Color',col, 'MarkerSize',3.5);
end
xlim(ax_rast,[0 p.T]); ylim(ax_rast,[0 p.N_cells+1]);
shade_stim(ax_rast);
ylabel(ax_rast,'Cell (sorted by x)');
title(ax_rast,'Spike Raster  (blue=E, red=I)','Color','w','FontWeight','normal');
set(ax_rast,'YTick',[],'Layer','top');

ax_dff = subplot(3,1,[2 3],'Parent',fig2);
set(ax_dff,'Color',[0.07 0.07 0.10],'XColor','w','YColor','w');
hold(ax_dff,'on');

n_show  = min(10, p.N_cells);
offset  = 3.5;
cmap_tr = lines(n_show);
for ci = 1:n_show
    cell_i = sort_idx(ci);
    plot(ax_dff, t, dFF_traces(cell_i,:) + (ci-1)*offset, ...
        'Color', cmap_tr(ci,:), 'LineWidth', 0.85);
    text(ax_dff, -0.4, (ci-1)*offset, sprintf('c%d',cell_i), ...
        'Color', cmap_tr(ci,:), 'FontSize', 7, 'HorizontalAlignment','right');
end
xlim(ax_dff,[0 p.T]);
ylim(ax_dff,[-1.5 n_show*offset+1]);
shade_stim(ax_dff);
xlabel(ax_dff,'Time (s)'); ylabel(ax_dff,'ΔF/F (stacked)');
title(ax_dff,sprintf('Fluorescence Traces  (first %d cells)', n_show), ...
    'Color','w','FontWeight','normal');

%% =========================================================================
%  SIM 9.  FIGURE 3: Interactive Calcium Imaging Movie
% ==========================================================================
fprintf('Opening movie window (close to stop)...\n');

fig3 = figure('Name','Calcium Imaging Movie','Position',[20 20 880 130], ...
              'Color',[0.05 0.05 0.08]);

ax_mov_sim = axes(fig3, 'Position',[0.05 0.10 0.88 0.82]);
him    = imagesc(ax_mov_sim, mov_d(:,:,1));
colormap(ax_mov_sim, hot);  caxis(ax_mov_sim,[0 1]);
axis(ax_mov_sim,'image','off');
cb3 = colorbar(ax_mov_sim); cb3.Color='w';
ylabel(cb3,'ΔF/F (norm)','Color','w');
hold(ax_mov_sim,'on');

scatter(ax_mov_sim, cell_x(is_excit),  cell_y(is_excit),  8, ...
    [0.4 0.7 1], 'filled','MarkerFaceAlpha',0.5);
scatter(ax_mov_sim, cell_x(~is_excit), cell_y(~is_excit), 8, ...
    [1 0.4 0.4], 'filled','MarkerFaceAlpha',0.5);

stim_dot_r  = p.stim_radius_px;
h_stim_circ = gobjects(N_pulses,1);
for s = 1:N_pulses
    sc  = stim_colors{mod(s-1,4)+1};
    scx = p.stim_pulses(s,3);
    scy = p.stim_pulses(s,4);
    h_stim_circ(s) = plot(ax_mov_sim, scx + stim_dot_r*cos(theta_c), ...
                                      scy + stim_dot_r*sin(theta_c), ...
                          '--', 'Color',[sc 0.0], 'LineWidth',1.8);
end

htxt = title(ax_mov_sim,'t = 0.00 s','Color','w','FontSize',11,'FontWeight','normal');
set(fig3,'Color',[0.05 0.05 0.08]);

pause_time = 1 / p.movie_fps;
for fi = 1:N_frames
    if ~ishandle(fig3); break; end
    ti    = frame_idx(fi);
    cur_t = t(ti);

    him.CData = mov_d(:,:,fi);

    for s = 1:N_pulses
        t_on  = p.stim_pulses(s,1);
        t_off = t_on + p.stim_pulses(s,2);
        sc    = stim_colors{mod(s-1,4)+1};
        if cur_t >= t_on && cur_t < t_off
            h_stim_circ(s).Color = [sc 0.9];
        else
            h_stim_circ(s).Color = [sc 0.0];
        end
    end

    htxt.String = sprintf('t = %.2f s', cur_t);
    drawnow limitrate;
    pause(pause_time);
end

fprintf('Simulation complete.\n');

%% =========================================================================
%  ANA 1.  ANALYSIS PARAMETERS
% ==========================================================================

% --- Trial design ---
% q.N_trials and q.stim_dur are derived from p.stim_pulses in ANA 2
q.T_pre = 0.50;   % pre-stim baseline window (s) — must be > 0
q.T_win = 1.50;   % post-stim response window (s)

% --- Spatial tiling (Sec. 5.2) ---
q.L  = 3;    % number of spatial scales
q.b0 = 8;    % base bin size (px) — ~half expected cell diameter

% --- Modified Hausdorff distance weights (Sec. 4.4) ---
q.w_s   = 1/3;   % spatial weight
q.w_I   = 1/3;   % intensity weight
q.w_t   = 1/3;   % temporal weight
q.ref_s = 4;     % pixels  — roughly PSF width
q.ref_I = 0.3;   % z-score — intensity noise floor

% --- Event detection ---
q.event_thresh  = 2.0;   % z-score above baseline to count as an event
q.min_peak_sep  = 3;     % min frames between events in the same bin
q.smooth_frames = 2;     % light smoothing before peak-finding (frames)

% --- LASSO (Sec. 6.2) ---
q.lambda_frac   = 0.001;  % λ₁ as fraction of λ_max (lower=denser, higher=sparser)
q.lambda2_rel   = 0.30;  % λ₂ = λ₁ × this  (spatial smoothness weight)
q.stim_S_thresh_frac = 0.30;  % bins above this fraction of the trial's peak S count as "stimulated"

% --- Thresholding (Sec. 6.5) ---
q.n_perms   = 0;   % permutation repetitions
q.fdr_alpha = 0.05;  % Benjamini-Hochberg FDR level

% Cell coordinates (pixels) — alias for clarity inside analysis sections
cx_px = cell_x;
cy_px = cell_y;

%% =========================================================================
%  ANA 2.  EXTRACT TRIAL WINDOWS FROM SIMULATOR OUTPUT
%          Each stimulus pulse in p.stim_pulses is one trial.
%          F_traces and movie_frames from the simulator are sliced directly —
%          no re-simulation.  Stim locations come from p.stim_pulses cols 3-4.
% ==========================================================================

% Derive trial-count and per-trial stim duration from the simulator params
q.N_trials = N_pulses;
q.stim_dur = p.stim_pulses(:, 2);   % (N_trials×1) each pulse may differ in length

% Stim positions and per-cell illumination weights — reuse SIM 4 results
stim_x_px = p.stim_pulses(:, 3);   % pixel x, N_trials×1
stim_y_px = p.stim_pulses(:, 4);   % pixel y, N_trials×1
stim_w    = stim_profile;           % N_cells × N_trials, already computed

fprintf('\n=== CONNECTIVITY ANALYSIS PIPELINE ===\n');
fprintf('Trials: %d stim pulses  |  Network: %d cells, %d true edges\n', ...
        q.N_trials, p.N_cells, sum(W(:)~=0));

% Build a fixed-length local time axis for the longest possible window
dt       = p.dt;
n_pre    = round(q.T_pre / dt);             % pre-stim baseline frames
n_post   = round(q.T_win / dt);             % post-stim response frames
n_stim_max = round(max(q.stim_dur) / dt);   % longest stim in frames
N_t_tr   = n_pre + n_stim_max + n_post;
t_tr     = (0 : N_t_tr-1)' * dt;           % local time axis (stim onset at t_tr = T_pre)

% Slice F_traces into trial windows
all_F = zeros(p.N_cells, N_t_tr, q.N_trials, 'single');

for j = 1:q.N_trials
    t_on = p.stim_pulses(j, 1);
    i0   = round((t_on - q.T_pre) / dt) + 1;   % global frame index of window start
    i1   = i0 + N_t_tr - 1;

    % Clamp to valid range (guard against pulses near the start/end of sim)
    i0c = max(i0, 1);    i1c = min(i1, N_t);
    lc0 = i0c - i0 + 1;  lc1 = lc0 + (i1c - i0c);

    all_F(:, lc0:lc1, j) = F_traces(:, i0c:i1c);
end

fprintf('  Sliced %d trial windows (%.2f s each: %.2f pre + stim + %.2f post)\n', ...
        q.N_trials, N_t_tr*dt, q.T_pre, q.T_win);

% Build per-trial movie clips directly from F_traces (not from mov_d,
% which is capped at 30 s and wouldn't cover most trials)
fprintf('  Building per-trial movie clips from F_traces...\n');
dFF_traces       = (F_traces - p.F_baseline) / p.F_baseline;
frame_step_tr    = max(1, round(1 / (p.movie_fps * dt)));
trial_movies_out = cell(q.N_trials, 1);
trial_t_out      = cell(q.N_trials, 1);

for j = 1:q.N_trials
    t_on = p.stim_pulses(j, 1);
    i0   = round((t_on - q.T_pre) / dt) + 1;
    i1   = i0 + N_t_tr - 1;
    i0c  = max(i0, 1);  i1c = min(i1, N_t);

    % Local dFF for this trial window
    dFF_j = zeros(p.N_cells, N_t_tr, 'single');
    lc0 = i0c - i0 + 1;  lc1 = lc0 + (i1c - i0c);
    dFF_j(:, lc0:lc1) = dFF_traces(:, i0c:i1c);

    % Subsample to movie fps
    fr_idx_tr = 1 : frame_step_tr : N_t_tr;
    n_fr      = length(fr_idx_tr);
    mov_j     = zeros(N_px_y, N_px_x, n_fr, 'single');
    for fi = 1:n_fr
        frame = zeros(N_px_y, N_px_x, 'single');
        for ci = 1:p.N_cells
            frame = frame + dFF_j(ci, fr_idx_tr(fi)) * cell_kernels(:,:,ci);
        end
        mov_j(:,:,fi) = max(frame, 0);
    end

    % Normalise for display
    f_mx = prctile(mov_j(:), 99.5) + eps;
    trial_movies_out{j} = min(mov_j / f_mx, 1);
    trial_t_out{j}      = (fr_idx_tr - 1)' * dt - q.T_pre;   % relative to stim onset
end

%% =========================================================================
%  ANA 3.  MULTI-SCALE DITHERED TILING  (Sec. 5.2)
%          bin_sizes: [b0, 2·b0, 4·b0] pixels
% ==========================================================================
bin_sizes = q.b0 * 2.^(0:q.L-1);

max_bins_per_scale = zeros(1,q.L);
for ell = 1:q.L
    bs = bin_sizes(ell);
    max_bins_per_scale(ell) = ceil(N_px_x/bs) * ceil(N_px_y/bs);
end
N_bins_max = sum(max_bins_per_scale);
fprintf('Spatial tiling: %s px → max %d bins across %d scales\n', ...
        mat2str(bin_sizes), N_bins_max, q.L);

% Normalisation constants for Hausdorff metric
q.max_s = sqrt(N_px_x^2 + N_px_y^2);
q.max_I = 8;
q.max_t = q.T_win;

%% =========================================================================
%  ANA 4.  DESIGN MATRIX S  (Sec. 5.3)
%          S[j, b] = fraction of bin b covered by stim Gaussian on trial j
% ==========================================================================
fprintf('Building design matrix S...\n');

rng(p.rng_seed + 300);
dither_x = zeros(q.N_trials, q.L);
dither_y = zeros(q.N_trials, q.L);
for ell = 1:q.L
    bs = bin_sizes(ell);
    dither_x(:,ell) = rand(q.N_trials,1) * bs;
    dither_y(:,ell) = rand(q.N_trials,1) * bs;
end

stim_sig_px = p.stim_radius_px;

S_all         = zeros(q.N_trials, 0);
bin_cx_all    = [];
bin_cy_all    = [];
bin_scale_all = [];
bin_nx_all    = [];
bin_ny_all    = [];

for ell = 1:q.L
    bs    = bin_sizes(ell);
    S_ell = zeros(q.N_trials, 0);

    for j = 1:q.N_trials
        dx = dither_x(j,ell);  dy = dither_y(j,ell);
        nx = ceil((N_px_x-dx)/bs);
        ny = ceil((N_px_y-dy)/bs);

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
        if j == 1
            S_ell = zeros(q.N_trials, nx*ny);
            for bxi=1:nx, for byi=1:ny
                bi = (bxi-1)*ny+byi;
                bin_cx_all(end+1)    = dx+(bxi-0.5)*bs; %#ok<SAGROW>
                bin_cy_all(end+1)    = dy+(byi-0.5)*bs; %#ok<SAGROW>
                bin_scale_all(end+1) = ell;              %#ok<SAGROW>
            end, end
            nx_ref = nx; ny_ref = ny;
        end
        nb_ref = nx_ref*ny_ref;
        nb_j   = length(Sj);
        if nb_j >= nb_ref
            S_ell(j,:) = Sj(1:nb_ref);
        else
            S_ell(j,1:nb_j) = Sj;
        end
    end
    S_all = [S_all, S_ell]; %#ok<AGROW>

    bin_nx_all(end+1) = nx_ref; %#ok<AGROW>
    bin_ny_all(end+1) = ny_ref; %#ok<SAGROW>
end

N_bins = size(S_all, 2);
fprintf('  S: %d trials × %d bins\n', size(S_all,1), N_bins);

%% =========================================================================
%  ANA 5.  EVENT DETECTION  (Sec. 4.2)
%          Z-score bin traces per trial, detect peaks above threshold.
% ==========================================================================
fprintf('Detecting events in bin traces...\n');

events_resp = cell(q.N_trials, 1);
events_stim = cell(q.N_trials, 1);

for j = 1:q.N_trials

    ev_all     = zeros(0, 5);
    bin_offset = 0;

    for ell = 1:q.L
        bs = bin_sizes(ell);
        dx = dither_x(j,ell);  dy = dither_y(j,ell);
        nx = bin_nx_all(ell);  ny = bin_ny_all(ell);

        M_ell = bin_map(cx_px, cy_px, sig_px, N_px_x, N_px_y, bs, dx, dy);
        nb = nx*ny;
        if size(M_ell,1) > nb, M_ell = M_ell(1:nb,:); end
        if size(M_ell,1) < nb, M_ell(end+1:nb,:) = 0; end

        F_j   = squeeze(all_F(:,:,j));
        bin_F = single(M_ell) * single(F_j);

        % Baseline from the genuine pre-stim window (t < T_pre)
        n_base       = round(q.T_pre / dt);
        baseline     = mean(bin_F(:, 1:n_base), 2);
        baseline_std = std(bin_F(:, 1:n_base), 0, 2) + 1e-6;

        bin_Z = (bin_F - baseline) ./ baseline_std;

        for b = 1:nb
            global_b = bin_offset + b;
            trace = double(bin_Z(b,:));

            if q.smooth_frames > 1
                trace = conv(trace, ones(1,q.smooth_frames)/q.smooth_frames, 'same');
            end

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

    if isempty(ev_all)
        events_stim{j} = zeros(0,5);
        events_resp{j} = zeros(0,5);
        continue;
    end

    % M_j: events during stim window from high-S bins
    % Threshold is relative to this trial's peak illumination — absolute S
    % values are tiny (Gaussian integral over small bins) so a fixed threshold
    % like 0.30 would never be met.
    S_j_thresh  = q.stim_S_thresh_frac * max(S_all(j,:));
    in_stim_win = ev_all(:,5) >= q.T_pre & ev_all(:,5) < q.T_pre + q.stim_dur(j);
    high_S_bin  = S_all(j, ev_all(:,1))' > S_j_thresh;
    events_stim{j} = ev_all(in_stim_win & high_S_bin, :);

    % P_{b,j}: all events after stim onset
    after_onset    = ev_all(:,5) > q.T_pre;
    events_resp{j} = ev_all(after_onset, :);
end

%% =========================================================================
%  ANA 6.  MODIFIED HAUSDORFF DISTANCE → RESPONSE MATRIX D  (Sec. 4.3–4.4)
% ==========================================================================
fprintf('Computing Hausdorff response matrix D (%d × %d)...\n', q.N_trials, N_bins);

norm_s = log(1 + q.max_s/q.ref_s);
norm_I = log(1 + q.max_I/q.ref_I);

D_mat = ones(q.N_trials, N_bins);

for j = 1:q.N_trials
    Mj = events_stim{j};
    Pj = events_resp{j};

    if isempty(Mj) || isempty(Pj); continue; end

    n_p = size(Pj,1);  %#ok<NASGU>
    n_m = size(Mj,1);  %#ok<NASGU>

    dp_x = Pj(:,2) - Mj(:,2)';
    dp_y = Pj(:,3) - Mj(:,3)';
    d_s  = sqrt(dp_x.^2 + dp_y.^2);

    d_I  = abs(Pj(:,4) - Mj(:,4)');
    d_t  = Pj(:,5) - Mj(:,5)';

    dhat_s = log(1 + d_s/q.ref_s)  / norm_s;
    dhat_I = log(1 + d_I/q.ref_I)  / norm_I;
    dhat_t = d_t / q.max_t;

    d_pm = q.w_s*dhat_s + q.w_I*dhat_I + q.w_t*dhat_t;
    d_pm = min(max(d_pm, 0), 1);

    d_pm(d_t <= 0) = 1;   % causal constraint

    min_d_per_p = min(d_pm, [], 2);

    all_bins_p  = Pj(:,1);
    unique_bins = unique(all_bins_p);
    for b = unique_bins'
        mask           = (all_bins_p == b);
        hausdorff_j_b  = mean(min_d_per_p(mask));
        D_mat(j, b)    = 1 - hausdorff_j_b;
    end
end

fprintf('  D matrix complete.  Mean response score: %.3f\n', mean(D_mat(:)));

%% =========================================================================
%  ANA 7.  LASSO + LAPLACIAN REGULARISATION  (Sec. 6.2)
% ==========================================================================
fprintf('Building bin adjacency Laplacian...\n');

row_L = []; col_L = []; val_L = [];
bin_offset = 0;
for ell = 1:q.L
    nx = bin_nx_all(ell);  ny = bin_ny_all(ell);
    nb = nx*ny;

    for bxi = 1:nx
        for byi = 1:ny
            bi = bin_offset + (bxi-1)*ny + byi;
            if bxi < nx
                bj = bin_offset + bxi*ny + byi;
                row_L(end+1:end+4) = [bi bi bj bj];
                col_L(end+1:end+4) = [bi bj bi bj];
                val_L(end+1:end+4) = [1 -1 -1 1];
            end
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

fprintf('LASSO recovery: %d response bins...\n', N_bins);

C_mat = zeros(N_bins, N_bins);

median_col = median(D_mat, 1);
[~, ref_bin] = max(median_col);

S_scale = max(S_all) + eps;
S_norm  = S_all ./ S_scale;

lam_max = max(abs(S_norm' * D_mat(:,ref_bin))) / q.N_trials;
lam1    = q.lambda_frac * lam_max;
lam2    = lam1 * q.lambda2_rel;
fprintf('  λ₁=%.4f (%.0f%% of λ_max=%.4f)  λ₂=%.4f\n', ...
        lam1, 100*q.lambda_frac, lam_max, lam2);

S_aug = full([S_all; sqrt(lam2)*G_lap]);

parfor b_resp = 1:N_bins
    y_aug = [D_mat(:,b_resp); zeros(N_bins,1)];
    [B_all, ~] = lasso(S_aug, y_aug, 'Lambda', lam1, ...
                       'Alpha', 1, 'Standardize', false);
    coef = B_all(:,1);
    coef(coef < 0) = 0;
    C_mat(:, b_resp) = coef;
end

fprintf('  Non-zero entries: %d / %d\n', sum(C_mat(:)>0), N_bins^2);

%% =========================================================================
%  ANA 8.  PERMUTATION TEST + BENJAMINI-HOCHBERG FDR  (Sec. 6.5)
% ==========================================================================
fprintf('Permutation test (%d permutations)...\n', q.n_perms);

null_vals = zeros(q.n_perms, N_bins, N_bins);

pval_counts = zeros(N_bins, N_bins);
for perm = 1:q.n_perms
    fprintf('  Permutation %d / %d\n', perm, q.n_perms);
    S_perm  = S_norm(:, randperm(N_bins));
    S_aug_p = full([S_perm; sqrt(lam2)*G_lap]);
    C_null  = zeros(N_bins, N_bins);
    parfor b_resp = 1:N_bins
        y_aug = [D_mat(:,b_resp); zeros(N_bins,1)];
        [B_p, ~] = lasso(S_aug_p, y_aug, 'Lambda', lam1, ...
                         'Alpha', 1, 'Standardize', false);
        C_null(:,b_resp) = max(B_p(:,1), 0);
    end
    pval_counts = pval_counts + (C_null >= C_mat);
end
pvals = pval_counts / q.n_perms;




pv_vec  = pvals(:);
[ps, ~] = sort(pv_vec);
m       = length(ps);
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
%  ANA 9.  CELL EMERGENCE  (Sec. 6.6)
%          Watershed on self-connectivity diagonal → cell segments
% ==========================================================================
fprintf('Extracting cells from self-connectivity diagonal...\n');

self_conn_img = zeros(N_px_y, N_px_x);
bin_offset    = 0;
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
                self_conn_img(y0:y1, x0:x1) = self_conn_img(y0:y1, x0:x1) ...
                    + C_mat(bi,bi) / bs^2;
            end
        end
    end
    bin_offset = bin_offset + nx*ny;
end

self_sm  = imgaussfilt(self_conn_img, sig_px*0.8);
ws_input = -self_sm;
ws_input(self_sm < 0.2*max(self_sm(:))) = 0;
L_ws     = watershed(ws_input);
N_px     = size(L_ws);
cell_regions = regionprops(L_ws, self_sm, 'Centroid', 'MeanIntensity', 'PixelIdxList');

if ~isempty(cell_regions)
    region_I  = [cell_regions.MeanIntensity];
    thresh_region = mean(region_I) + 0.5*std(region_I);
    cell_regions  = cell_regions(region_I > thresh_region);
end

N_cells_est = length(cell_regions);
fprintf('  Watershed found %d candidate cells  (ground truth: %d)\n', ...
        N_cells_est, p.N_cells);

%% =========================================================================
%  ANA 10.  GRAPH CONSTRUCTION  (Sec. 7)
%           Merge C_binary into cell-level connectivity via bin→cell mapping
% ==========================================================================
fprintf('Building directed graph...\n');

if N_cells_est > 0
    cell_cxpy = zeros(N_cells_est,2);
    for ci = 1:N_cells_est
        cell_cxpy(ci,:) = cell_regions(ci).Centroid;
    end

    bin_to_cell = zeros(N_bins,1);
    for b = 1:N_bins
        bx = bin_cx_all(b);  by = bin_cy_all(b);
        [~, nearest] = min((cell_cxpy(:,1)-bx).^2 + (cell_cxpy(:,2)-by).^2);
        bin_to_cell(b) = nearest;
    end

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
    C_cell_bin = C_cell > 0.3;
else
    C_cell_bin = [];
end

%% =========================================================================
%  ANA 11.  VISUALISATION
%            Fig 4  — Design matrix S + Response matrix D
%            Fig 5  — Recovered C matrix  (continuous + thresholded)
%            Fig 6  — Self-connectivity map + watershed  (cell emergence)
%            Fig 7  — Bin-activity raster + z-score traces
%            Fig 8  — Estimated graph vs ground-truth
%            Fig 9  — Interactive per-trial movie playback
% ==========================================================================

dark = [0.07 0.07 0.10];

% ---- Figure 4: Design matrix S + Response matrix D -----------------------
fig4 = figure('Name','Design & Response Matrices', ...
              'Position',[920 740 960 300],'Color',dark);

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

% ---- Figure 5: Recovered connectivity matrix -----------------------------
fig5 = figure('Name','Recovered C matrix', ...
              'Position',[920 420 960 300],'Color',dark);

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

% ---- Figure 6: Self-connectivity map + watershed -------------------------
fig6 = figure('Name','Cell Emergence', ...
              'Position',[920 160 480 250],'Color',dark);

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

% ---- Figure 7: Bin activity raster + z-score traces ----------------------
fig7 = figure('Name','Bin Activity', ...
              'Position',[20 20 880 560],'Color',dark);

n_show_bins  = min(12, N_bins);
[~, hot_bins] = sort(mean(D_mat, 1), 'descend');
hot_bins      = hot_bins(1:n_show_bins);
cmap_tr       = lines(n_show_bins);

ax_rast7 = subplot(3,1,1,'Parent',fig7);
set(ax_rast7,'Color',dark,'XColor','w','YColor','w');
hold(ax_rast7,'on');
for bi = 1:n_show_bins
    active = find(D_mat(:, hot_bins(bi)) > 0.5);
    plot(ax_rast7, active, bi*ones(size(active)), ...
        '|', 'Color', cmap_tr(bi,:), 'MarkerSize', 6);
end
patch(ax_rast7, [0 1 1 0]*0.5 + 0.5, [0 0 n_show_bins+1 n_show_bins+1], ...
    stim_colors{1}, 'FaceAlpha',0.12,'EdgeColor','none');
xlim(ax_rast7,[0 q.N_trials+1]);  ylim(ax_rast7,[0 n_show_bins+1]);
set(ax_rast7,'YTick',[],'Layer','top');
ylabel(ax_rast7,'Bin (top driven)');
title(ax_rast7,'Driven-bin raster  (D > 0.5  per trial)', ...
    'Color','w','FontWeight','normal');

ax_tr7 = subplot(3,1,[2 3],'Parent',fig7);
set(ax_tr7,'Color',dark,'XColor','w','YColor','w');
hold(ax_tr7,'on');
offset7 = 6;

ell1 = 1;
bs1  = bin_sizes(ell1);
dx1  = dither_x(1,ell1);  dy1 = dither_y(1,ell1);
nx1  = bin_nx_all(ell1);  ny1 = bin_ny_all(ell1);
nb1  = nx1*ny1;
M1   = bin_map(cx_px, cy_px, sig_px, N_px_x, N_px_y, bs1, dx1, dy1);
if size(M1,1) > nb1, M1=M1(1:nb1,:); end
if size(M1,1) < nb1, M1(end+1:nb1,:)=0; end
F_j1   = squeeze(all_F(:,:,1));
bin_F1 = single(M1) * single(F_j1);
n_base1 = round(q.T_pre / dt);
mu1    = mean(bin_F1(:,1:n_base1),2);
sd1    = std(bin_F1(:,1:n_base1),0,2)+1e-6;
bin_Z1 = double((bin_F1 - mu1) ./ sd1);

for bi = 1:n_show_bins
    b = hot_bins(bi);
    if b <= nb1
        plot(ax_tr7, t_tr, bin_Z1(b,:) + (bi-1)*offset7, ...
            'Color', cmap_tr(bi,:), 'LineWidth', 0.9);
        text(ax_tr7, -0.03, (bi-1)*offset7, sprintf('b%d',b), ...
            'Color', cmap_tr(bi,:), 'FontSize', 7, ...
            'HorizontalAlignment','right');
    end
end
patch(ax_tr7, [0 p.stim_dur p.stim_dur 0], ...
    [-offset7 -offset7 n_show_bins*offset7+offset7 n_show_bins*offset7+offset7], ...
    stim_colors{1}, 'FaceAlpha',0.10,'EdgeColor','none');
text(ax_tr7, p.stim_dur/2, n_show_bins*offset7+offset7*0.7, 'stim', ...
    'Color',stim_colors{1},'FontSize',8,'HorizontalAlignment','center');

xlim(ax_tr7,[t_tr(1) t_tr(end)]);
ylim(ax_tr7,[-offset7 n_show_bins*offset7+offset7]);
xlabel(ax_tr7,'Time (s)');  ylabel(ax_tr7,'z-score (stacked)');
title(ax_tr7, sprintf('Bin z-score traces  (trial 1,  top %d bins)', n_show_bins), ...
    'Color','w','FontWeight','normal');
set(fig7,'Color',dark);

% ---- Figure 8: Estimated graph vs ground truth ---------------------------
fig8 = figure('Name','Graph Comparison', ...
              'Position',[920 160 960 420],'Color',dark);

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

% ---- Figure 9: Interactive per-trial movie playback ----------------------
fprintf('Opening per-trial movie window (close to stop)...\n');

fig9 = figure('Name','Per-Trial Calcium Movie', ...
              'Position',[920 20 480 400],'Color',[0.05 0.05 0.08]);

ax_mov_ana = axes(fig9, 'Position',[0.05 0.10 0.82 0.82]);
him9   = imagesc(ax_mov_ana, zeros(N_px_y, N_px_x, 'single'));
colormap(ax_mov_ana, hot);  caxis(ax_mov_ana,[0 1]);
axis(ax_mov_ana,'image','off');
cb9 = colorbar(ax_mov_ana);  cb9.Color='w';
ylabel(cb9,'ΔF/F (norm)','Color','w');
hold(ax_mov_ana,'on');

h_circ = plot(ax_mov_ana, NaN, NaN, '--', 'Color',[1 1 1 0], 'LineWidth',1.8);
htxt9  = title(ax_mov_ana, '', 'Color','w','FontSize',11,'FontWeight','normal');
set(fig9,'Color',[0.05 0.05 0.08]);

pause_time = 1 / p.movie_fps;

for j = 1:q.N_trials
    if ~ishandle(fig9); break; end

    mov_j  = single(trial_movies_out{j});
    trel_j = trial_t_out{j};
    n_fr_j = size(mov_j, 3);

    f_mx     = prctile(mov_j(:), 99.5) + eps;
    mov_disp = min(mov_j / f_mx, 1);

    sc     = stim_colors{mod(j-1,4)+1};
    scx_px = stim_x_px(j);
    scy_px = stim_y_px(j);
    r_circ = p.stim_radius_px;

    for fi = 1:n_fr_j
        if ~ishandle(fig9); break; end

        him9.CData = mov_disp(:,:,fi);

        cur_t = trel_j(fi);
        if cur_t >= 0 && cur_t < q.stim_dur(j)
            h_circ.XData = scx_px + r_circ*cos(theta_c);
            h_circ.YData = scy_px + r_circ*sin(theta_c);
            h_circ.Color = [sc 0.9];
        else
            h_circ.Color = [sc 0.0];
        end

        htxt9.String = sprintf('Trial %d / %d    t = %+.2f s', ...
                               j, q.N_trials, cur_t);
        drawnow limitrate;
        pause(pause_time);
    end

    if ~ishandle(fig9); break; end
    pause(0.25);
end

%% =========================================================================
%  ANA 12.  GROUND-TRUTH COMPARISON
% ==========================================================================
fprintf('\n=== GROUND-TRUTH COMPARISON ===\n');

if N_cells_est > 0 && ~isempty(C_cell_bin)
    match_true = zeros(N_cells_est,1);
    used = false(p.N_cells,1);
    for ci = 1:N_cells_est
        dists = (cx_px - cell_cxpy(ci,1)).^2 + (cy_px - cell_cxpy(ci,2)).^2;
        dists(used) = inf;
        [d_min, best] = min(dists);
        if sqrt(d_min) < 2*sig_px
            match_true(ci) = best;
            used(best) = true;
        end
    end

    matched_idx = find(match_true > 0);
    N_m = length(matched_idx);
    W_match = zeros(N_m, N_m);
    C_match = zeros(N_m, N_m);
    for i = 1:N_m
        for j2 = 1:N_m
            if i ~= j2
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

%% =========================================================================
%  HELPER FUNCTION
%  bin_map — PSF-weighted (N_bins × N_cells) mapping matrix via erf integrals
% ==========================================================================
function M = bin_map(cx, cy, sig, N_px_x, N_px_y, bs, dx, dy)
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