%% =========================================================================
%  FLUORESCENT NEURAL CONNECTIVITY SIMULATOR
%  Directed network of optogenetically stimulated neurons imaged with
%  calcium fluorescence. Fully parameterized — edit the PARAMETERS block.
% ==========================================================================
clear; close all; clc;

%% =========================================================================
%  PARAMETERS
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
p.dt = 0.02;   % simulation timestep (s)  — keep <= 0.05 for accuracy
p.T  = 25;     % total simulation duration (s)

% --- Spontaneous firing ---
p.r_spont = 0.5;   % spontaneous firing rate per cell (Hz)

% --- Optogenetic stimulation ---
% Each row: [onset_time(s), duration(s), x_px, y_px]  — in pixel coords
p.stim_pulses = [  3, 0.5, 400, 40;   % centre
                   8, 0.5, 200, 20;   % left
                  13, 0.5, 400, 40;   % centre repeat
                  18, 1.0, 600, 60 ]; % right
p.stim_radius_px = 30;    % Gaussian illumination sigma (pixels)
p.r_stim_max     = 12;    % peak firing rate at stim centre (Hz)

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
p.rng_seed = 7;

%% =========================================================================
%  SETUP
% ==========================================================================
if p.rng_seed > 0; rng(p.rng_seed); else; rng('shuffle'); end

t      = 0 : p.dt : p.T;
N_t    = length(t);
N_px_x = p.N_px_x;
N_px_y = p.N_px_y;

%% =========================================================================
%  BUILD DIRECTED NETWORK
% ==========================================================================
% Cell positions in pixel coordinates
cell_x = rand(p.N_cells, 1) * N_px_x;   % pixels
cell_y = rand(p.N_cells, 1) * N_px_y;   % pixels

% Cell types: excitatory (+1) or inhibitory (-1)
is_excit  = rand(p.N_cells, 1) < p.frac_excit;
cell_type = is_excit*2 - 1;   % +1 or -1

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
%  PRECOMPUTE: Stimulation profiles, PSF kernels
% ==========================================================================
% Per-cell illumination weight for each stimulus pulse (N_cells x N_pulses)
% stim_pulses cols 3-4 are now in pixel coordinates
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
%  SIMULATION LOOP
% ==========================================================================
fprintf('Simulating %.1f s at dt=%.3f s  (%d steps)...\n', p.T, p.dt, N_t);

% Pre-allocate outputs
spikes   = false(p.N_cells, N_t);
F_traces = zeros(p.N_cells, N_t, 'single');

% State variables
Ca_fast = zeros(p.N_cells, 1);   % fast rise component
Ca_slow = zeros(p.N_cells, 1);   % slow decay component
syn_in  = zeros(p.N_cells, 1);   % synaptic current

% Ring buffer for delayed spikes (avoids storing full history)
max_delay  = max(D_steps(:)) + 2;
spike_buf  = false(p.N_cells, max_delay);

% Precompute decay factors
alpha_fast = exp(-p.dt / p.tau_ca_rise);
alpha_slow = exp(-p.dt / p.tau_ca_decay);
alpha_syn  = exp(-p.dt / p.tau_syn);

for ti = 1:N_t

    %% — Determine active stimulus pulses at this timestep —
    r_light = zeros(p.N_cells, 1);
    for s = 1:N_pulses
        t_on  = p.stim_pulses(s,1);
        t_off = t_on + p.stim_pulses(s,2);
        if t(ti) >= t_on && t(ti) < t_off
            r_light = r_light + p.r_stim_max * stim_profile(:,s);
        end
    end

    %% — Accumulate delayed synaptic input (signed: E>0, I<0) —
    syn_drive = zeros(p.N_cells, 1);
    for i = 1:p.N_cells
        for j = 1:p.N_cells
            if W(i,j) ~= 0
                past = mod(ti - D_steps(i,j) - 1, max_delay) + 1;
                if spike_buf(i, past)
                    syn_drive(j) = syn_drive(j) + W(i,j);
                end
            end
        end
    end

    %% — Synaptic current (leaky integrator, signed) —
    syn_in = syn_in * alpha_syn + syn_drive;

    %% — Stochastic spike generation —
    r_total = p.r_spont + r_light + syn_in;            % signed: inhibition subtracts
    p_fire  = min(0.95, max(0, 1 - exp(-r_total * p.dt)));  % clamp prob, not drive
    fired   = rand(p.N_cells, 1) < p_fire;

    spikes(:, ti)                           = fired;
    spike_buf(:, mod(ti-1, max_delay) + 1)  = fired;

    %% — Calcium dynamics (alpha-function: fast rise, slow decay) —
    Ca_fast = Ca_fast * alpha_fast + fired;
    Ca_slow = Ca_slow * alpha_slow + fired;
    Ca      = Ca_slow - Ca_fast;   % difference gives rise+decay shape
    Ca      = max(Ca, 0);

    %% — Fluorescence —
    F_traces(:, ti) = single(p.F_baseline + p.dF_F_max * Ca ...
                             + p.noise_sigma * randn(p.N_cells, 1));
end

fprintf('Done. Total spikes: %d  (mean rate %.2f Hz)\n', ...
    sum(spikes(:)), sum(spikes(:)) / (p.N_cells * p.T));

%% =========================================================================
%  RENDER MOVIE FRAMES
% ==========================================================================
fprintf('Rendering movie frames...\n');

frame_step = max(1, round(1 / (p.movie_fps * p.dt)));
frame_idx  = 1 : frame_step : N_t;
N_frames   = length(frame_idx);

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

% Global normalization for display
f_max  = prctile(movie_frames(:), 99.5);
mov_d  = min(movie_frames / (f_max + eps), 1);

%% =========================================================================
%  FIGURE 1: Directed Network Graph
% ==========================================================================
fig1 = figure('Name','Directed Network','Position',[40 60 900 300], ...
              'Color',[0.07 0.07 0.10]);
ax1  = axes(fig1, 'Color',[0.07 0.07 0.10], 'XColor','w', 'YColor','w');
hold(ax1,'on');

% Edges — blue=excitatory, red=inhibitory, arrowhead at 75%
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

% Stimulation zones
theta_c     = linspace(0,2*pi,120);
stim_colors = {[1.0 0.9 0.2],[0.2 1.0 0.7],[1.0 0.5 0.2],[0.8 0.2 1.0]};
for s = 1:N_pulses
    sc = stim_colors{mod(s-1,4)+1};
    plot(ax1, p.stim_pulses(s,3) + p.stim_radius_px*cos(theta_c), ...
              p.stim_pulses(s,4) + p.stim_radius_px*sin(theta_c), ...
         '--', 'Color',[sc 0.7], 'LineWidth',1.4);
    text(ax1, p.stim_pulses(s,3), p.stim_pulses(s,4)-p.stim_radius_px-3, ...
        sprintf('Stim %d',s), 'Color',sc, 'FontSize',7.5, ...
        'HorizontalAlignment','center');
end

% Nodes: excitatory=blue, inhibitory=red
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
%  FIGURE 2: Raster & Traces
% ==========================================================================
fig2 = figure('Name','Raster & Fluorescence','Position',[40 390 820 600], ...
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
    col     = [0.4 0.7 1.0];   % excitatory default
    if ~is_excit(cell_i), col = [1.0 0.4 0.4]; end
    plot(ax_rast, spike_t, ci*ones(size(spike_t)), '|', ...
        'Color',col, 'MarkerSize',3.5);
end
xlim(ax_rast,[0 p.T]); ylim(ax_rast,[0 p.N_cells+1]);
shade_stim(ax_rast);
ylabel(ax_rast,'Cell (sorted by x)');
title(ax_rast,'Spike Raster  (blue=E, red=I)','Color','w','FontWeight','normal');
set(ax_rast,'YTick',[],'Layer','top');

%% ΔF/F traces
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
%  FIGURE 3: Interactive Movie
% ==========================================================================
fprintf('Opening movie window (close to stop)...\n');

fig3 = figure('Name','Calcium Imaging Movie','Position',[40 60 960 200], ...
              'Color',[0.05 0.05 0.08]);

ax_mov = axes(fig3, 'Position',[0.05 0.10 0.88 0.82]);
him    = imagesc(ax_mov, mov_d(:,:,1));
colormap(ax_mov, hot);  caxis(ax_mov,[0 1]);
axis(ax_mov,'image','off');
cb3 = colorbar(ax_mov); cb3.Color='w';
ylabel(cb3,'ΔF/F (norm)','Color','w');
hold(ax_mov,'on');

% Cell dots: blue=E, red=I
scatter(ax_mov, cell_x(is_excit),  cell_y(is_excit),  8, ...
    [0.4 0.7 1], 'filled','MarkerFaceAlpha',0.5);
scatter(ax_mov, cell_x(~is_excit), cell_y(~is_excit), 8, ...
    [1 0.4 0.4], 'filled','MarkerFaceAlpha',0.5);

% Stim circles
stim_dot_r  = p.stim_radius_px;
h_stim_circ = gobjects(N_pulses,1);
for s = 1:N_pulses
    sc  = stim_colors{mod(s-1,4)+1};
    scx = p.stim_pulses(s,3);
    scy = p.stim_pulses(s,4);
    h_stim_circ(s) = plot(ax_mov, scx + stim_dot_r*cos(theta_c), ...
                                  scy + stim_dot_r*sin(theta_c), ...
                          '--', 'Color',[sc 0.0], 'LineWidth',1.8);
end

htxt = title(ax_mov,'t = 0.00 s','Color','w','FontSize',11,'FontWeight','normal');
set(fig3,'Color',[0.05 0.05 0.08]);

pause_time = 1 / p.movie_fps;
for fi = 1:N_frames
    if ~ishandle(fig3); break; end
    ti        = frame_idx(fi);
    cur_t     = t(ti);

    % Update fluorescence image
    him.CData = mov_d(:,:,fi);

    % Toggle stim circles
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
