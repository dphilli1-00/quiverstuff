%% hadamard_sweep.m
%
% Parameter sweep for Hadamard connectivity — optimizes stimulation protocol
% for high-throughput network screening within a fixed experiment time budget.
%
%   MODE 'grid'  — parfor sweep over protocol combos, n_reps derived from budget
%   MODE 'bayes' — bayesopt finds F1=target boundary surface
%   MODE 'both'  — runs grid then bayes
%
% WORKFLOW:
%   1. Fill SECTION A (biology) when you know your prep — placeholders OK for now
%   2. Edit SECTION B (protocol sweep params) — stim shape, duration, rate, ISI
%   3. Set RUN_MODE and run

clear; close all; clc;

RUN_MODE = 'bayes';   % 'grid' | 'bayes' | 'both'

%% ════════════════════════════════════════════════════════════════════════════
%% SECTION A — BIOLOGICAL PARAMETERS  (set when known, placeholders OK)
%% ════════════════════════════════════════════════════════════════════════════

% ── Calcium indicator ────────────────────────────────────────────────────────
% GCaMP6f:  tau_rise=0.05  tau_decay=0.40  dF_F_max=3.0
% GCaMP6s:  tau_rise=0.18  tau_decay=1.80  dF_F_max=3.5
% jGCaMP8f: tau_rise=0.02  tau_decay=0.10  dF_F_max=2.0
bio.tau_ca_rise  = 0.05;    % s          — SET WHEN KNOWN
bio.tau_ca_decay = 1.20;    % s          — SET WHEN KNOWN
bio.dF_F_max     = 2.5;     % peak dF/F  — SET WHEN KNOWN
bio.noise_sigma  = 0.03;    % read noise — SET WHEN KNOWN
bio.F_baseline   = 1.0;

% ── Network ──────────────────────────────────────────────────────────────────
% w_excit: Hz drive added per presynaptic spike
% Cortex in vivo (weak):  0.05-0.20
% Cortex strong/in vitro: 0.5-2.0
bio.w_excit_mean  = 0.5;    % Hz/spike — SET WHEN KNOWN
bio.w_inhib_mean  = [];     % [] = 1.5 * w_excit_mean
bio.w_std_frac    = 0.20;
bio.frac_excit    = 0.80;
bio.conn_prob     = 0.15;
bio.r_spont       = 0.5;    % Hz spontaneous rate — SET WHEN KNOWN
bio.tau_syn       = 0.25;
bio.syn_delay_min = 0.04;
bio.syn_delay_max = 0.18;

% ── Imaging system ───────────────────────────────────────────────────────────
bio.PSF_sigma_px = 2.5;
bio.N_px_x       = 400;    % FOV px — SET WHEN KNOWN
bio.N_px_y       = 80;     % FOV px — SET WHEN KNOWN
bio.N_cells      = 100;    % cells in FOV — SET WHEN KNOWN
bio.camera_hz    = 500;    % frame rate  — SET WHEN KNOWN
bio.dt           = 1/bio.camera_hz;

%% ════════════════════════════════════════════════════════════════════════════
%% SECTION B — OPTIMIZATION PARAMETERS
%% ════════════════════════════════════════════════════════════════════════════
% Goal: find the SHORTEST experiment that achieves F1 >= F1_target.
% bayesopt searches over (stim_dur, r_stim_max, stim_min_isi, n_reps, waveform)
% and minimizes total_time = N_pulses * n_reps * (stim_dur + stim_min_isi).

expt.F1_target      = 0.80;
expt.rng_seeds      = [7 42 123];   % averaged over for robustness
expt.max_total_time = 7200;         % s — hard ceiling (2 hours); penalty if exceeded
expt.n_seeds_bayes  = 2;            % seeds per bayesopt eval (speed vs reliability)
expt.max_evals      = 80;           % bayesopt evaluations

% ── Block size — fixed at 64px for 100-cell FOV ───────────────────────────────
% 400x80px / 64px = 7x2 = 14 blocks, ~7 cells/block
% Single scale — block connectivity is the target readout
h_fixed.block_size  = 64;          % px — single scale, change if FOV changes
h_fixed.D_max_px    = 40;
h_fixed.shift_seed  = 42;

% ── Waveforms to search over (bayesopt runs one search per waveform) ──────────
% Comment out waveforms you don't want to test
expt.waveforms = {
    struct('type', 'square')
    struct('type', 'ramp_up')
    struct('type', 'sine')
    struct('type', 'pulse_train', 'n_pulses', 5, 'duty_cycle', 0.3)
};

% ── Bayesopt search bounds ────────────────────────────────────────────────────
expt.bounds.stim_dur     = [0.05  2.0];    % s
expt.bounds.r_stim_max   = [30    500];    % Hz
expt.bounds.stim_min_isi = [0.5   8.0];    % s
expt.bounds.n_reps       = [1     50];     % integer

% ── Analysis windows ─────────────────────────────────────────────────────────
cfg.n_early_start_s = 0.01;
cfg.n_early_end_s   = 0.03;
cfg.n_late_start_s  = bio.tau_ca_rise * 3;
cfg.n_late_end_s    = min(bio.tau_ca_decay * 0.8, 1.5);

%% ── ASSEMBLE BASE p STRUCT ───────────────────────────────────────────────────
p.N_cells       = bio.N_cells;
p.N_px_x        = bio.N_px_x;
p.N_px_y        = bio.N_px_y;
p.dt            = bio.dt;
p.frac_excit    = bio.frac_excit;
p.w_excit_mean  = bio.w_excit_mean;
p.w_inhib_mean  = bio.w_inhib_mean;
p.w_std_frac    = bio.w_std_frac;
p.conn_prob     = bio.conn_prob;
p.r_spont       = bio.r_spont;
p.tau_syn       = bio.tau_syn;
p.syn_delay_min = bio.syn_delay_min;
p.syn_delay_max = bio.syn_delay_max;
p.tau_ca_rise   = bio.tau_ca_rise;
p.tau_ca_decay  = bio.tau_ca_decay;
p.dF_F_max      = bio.dF_F_max;
p.F_baseline    = bio.F_baseline;
p.noise_sigma   = bio.noise_sigma;
p.PSF_sigma_px  = bio.PSF_sigma_px;
p.stim_dur      = expt.bounds.stim_dur(1);      % placeholder
p.stim_min_isi  = expt.bounds.stim_min_isi(1);  % placeholder
p.r_stim_max    = expt.bounds.r_stim_max(1);    % placeholder
p.stim_waveform = expt.waveforms{1};             % placeholder
if isempty(p.w_inhib_mean), p.w_inhib_mean = 1.5*p.w_excit_mean; end

% Build single-scale Hadamard at fixed block size
h.block_size_coarse = h_fixed.block_size;
h.block_size_fine   = h_fixed.block_size;
h.D_max_px          = h_fixed.D_max_px;
h.shift_seed        = h_fixed.shift_seed;

F1_target = expt.F1_target;
rng_seeds = expt.rng_seeds;

%% ── BUILD HADAMARD MASKS (single scale, fixed 64px) ─────────────────────────
fprintf('Building Hadamard masks (block_size=%dpx)...\n', h_fixed.block_size);
img_dims = [p.N_px_y, p.N_px_x];
% Single-scale: coarse=fine=64px, so only one scale is built
[~, scale_info_fixed, ~] = hadamard_multiscale_optimised( ...
    img_dims, h_fixed.block_size, h_fixed.block_size, ...
    [h_fixed.block_size], h_fixed.D_max_px, h_fixed.shift_seed);
n_scales_fixed = numel(scale_info_fixed);

% Compute N_pulses from actual occupied blocks
rng(rng_seeds(1));   % use first seed to estimate block count
cx_tmp = rand(p.N_cells,1)*p.N_px_x;
cy_tmp = rand(p.N_cells,1)*p.N_px_y;
bs_tmp = h_fixed.block_size;
re_tmp = [1:bs_tmp:p.N_px_y, p.N_px_y+1];
ce_tmp = [1:bs_tmp:p.N_px_x, p.N_px_x+1];
nr_tmp = numel(re_tmp)-1; nc_tmp = numel(ce_tmp)-1;
cb_tmp = zeros(p.N_cells,1);
for ci=1:p.N_cells
    rb=min(nr_tmp,max(1,ceil((cy_tmp(ci)-0.5)/bs_tmp)));
    cb=min(nc_tmp,max(1,ceil((cx_tmp(ci)-0.5)/bs_tmp)));
    cb_tmp(ci)=(rb-1)*nc_tmp+cb;
end
n_occ_typical  = numel(unique(cb_tmp));
had_n_typical  = 2^ceil(log2(max(n_occ_typical+1, 4*n_occ_typical)));
N_pulses_typical = had_n_typical - 1;

% Store as a single-entry cache for compatibility with helper functions
mask_cache = containers.Map('KeyType','int32','ValueType','any');
mask_cache(int32(h_fixed.block_size)) = scale_info_fixed;

fprintf('FOV: %dx%d px  |  block_size: %dpx  |  blocks: %dx%d=%d  |  occupied~%d  |  N_pulses~%d\n', ...
        p.N_px_x, p.N_px_y, h_fixed.block_size, nc_tmp, nr_tmp, nr_tmp*nc_tmp, ...
        n_occ_typical, N_pulses_typical);
fprintf('Done.\n\n');

%% ══════════════════════════════════════════════════════════════════════════════
%% MODE 1: GRID SWEEP  (parfor)
%% ══════════════════════════════════════════════════════════════════════════════
if ismember(RUN_MODE, {'grid','both'})

    % Build numeric combo grid
    num_fields = {'stim_dur','r_stim_max','stim_min_isi','block_size_fine'};
    num_vals   = cellfun(@(f) sweep_grid.(f)(:)', num_fields, 'UniformOutput',false);
    gc         = cell(1,4); [gc{:}] = ndgrid(num_vals{:});
    num_combos = [gc{1}(:) gc{2}(:) gc{3}(:) gc{4}(:)];
    n_num      = size(num_combos,1);

    % Expand across waveforms
    waveforms  = sweep_grid.stim_waveform;
    n_waves    = numel(waveforms);
    n_combos   = n_num * n_waves;
    combos     = repmat(num_combos, n_waves, 1);
    combo_waves = cell(n_combos,1);
    for wi = 1:n_waves
        idx = (wi-1)*n_num+1:wi*n_num;
        for ci = idx(:)', combo_waves{ci} = waveforms{wi}; end
    end
    n_seeds = numel(rng_seeds);

    % Derive n_reps from time budget for each combo
    combo_nreps   = zeros(n_combos,1);
    combo_npulses = zeros(n_combos,1);
    for ci = 1:n_combos
        bsf_ci = combos(ci,4);
        si_ci  = mask_cache(int32(bsf_ci));
        nsc    = numel(si_ci);
        bs_f   = si_ci{nsc}.block_size;
        n_occ_est = min(p.N_cells, ...
            numel(1:bs_f:p.N_px_y) * numel(1:bs_f:p.N_px_x));
        had_n_est  = 2^ceil(log2(max(n_occ_est+1, 4*n_occ_est)));
        n_puls     = had_n_est - 1;
        trial_dur  = combos(ci,1) + combos(ci,3);
        combo_nreps(ci)   = max(1, floor(expt.time_budget_s/(n_puls*trial_dur)));
        combo_npulses(ci) = n_puls;
    end

    fprintf('=== GRID SWEEP ===\n');
    fprintf('Budget: %.0fs (%.0fmin)  Target F1: %.2f\n', ...
            expt.time_budget_s, expt.time_budget_s/60, F1_target);
    fprintf('%d combos x %d seeds = %d runs  (parfor)\n\n', ...
            n_combos, n_seeds, n_combos*n_seeds);
    fprintf('%-10s  %-8s  %-6s  %-6s  %-8s  %-6s  %-6s\n', ...
            'waveform','stim_dur','r_stim','isi','blk_px','puls','reps');
    for ci = 1:n_combos
        fprintf('%-10s  %-8.2f  %-6.0f  %-6.1f  %-8.0f  %-6.0f  %-6.0f\n', ...
                combo_waves{ci}.type, combos(ci,1), combos(ci,2), ...
                combos(ci,3), combos(ci,4), combo_npulses(ci), combo_nreps(ci));
    end
    fprintf('\n');

    % Pack per-combo structs for parfor
    p_arr = repmat(p, n_combos, 1);
    h_arr = repmat(h, n_combos, 1);
    for ci = 1:n_combos
        p_arr(ci).stim_dur      = combos(ci,1);
        p_arr(ci).r_stim_max    = combos(ci,2);
        p_arr(ci).stim_min_isi  = combos(ci,3);
        p_arr(ci).stim_waveform = combo_waves{ci};
        h_arr(ci).block_size_fine = combos(ci,4);
        if isempty(p_arr(ci).w_inhib_mean)
            p_arr(ci).w_inhib_mean = 1.5*p_arr(ci).w_excit_mean;
        end
    end

    gr_f1        = nan(n_combos, n_seeds);
    gr_influence = nan(n_combos, n_seeds);

    if isempty(gcp('nocreate'))
        parpool(4);
    end
    t_grid = tic;
    parfor ci = 1:n_combos
        pi   = p_arr(ci);
        hi   = h_arr(ci);
        si_c = mask_cache(int32(hi.block_size_fine)); %#ok
        nsc  = numel(si_c);
        nr   = combo_nreps(ci);
        f1_ci = nan(1,n_seeds); inf_ci = nan(1,n_seeds);
        for si = 1:n_seeds
            try
                [R_occ_t,pat_seq,N_puls,H_occ,W_blk_occ,n_occ] = ...
                    run_sim_and_extract(pi,hi,cfg,si_c,nsc,rng_seeds(si),nr);
                fv = compute_f1_at_reps(R_occ_t,pat_seq,N_puls,H_occ,W_blk_occ,n_occ,nr);
                f1_ci(si) = fv;
                % Network influence score
                R_full = zeros(N_puls,n_occ);
                for pp=1:N_puls
                    tidx=find(pat_seq==pp);
                    R_full(pp,:)=mean(R_occ_t(tidx,:),1);
                end
                C_full=zeros(n_occ,n_occ);
                for j=1:n_occ
                    off=H_occ(:,j)==0;
                    C_full(:,j)=(H_occ(off,:)'*R_full(off,j))/sum(off);
                end
                if any(W_blk_occ(:))
                    inf_ci(si)=mean(abs(C_full(W_blk_occ==1)));
                end
            catch, end
        end
        gr_f1(ci,:)        = f1_ci;
        gr_influence(ci,:) = inf_ci;
    end
    fprintf('Grid sweep done in %.1f min\n', toc(t_grid)/60);

    % Summary table
    fprintf('\n%s\n', repmat('=',1,90));
    fprintf('SUMMARY (budget=%.0fs, N=%d, w=%.2f, spont=%.1fHz, noise=%.3f)\n', ...
            expt.time_budget_s, p.N_cells, p.w_excit_mean, p.r_spont, p.noise_sigma);
    fprintf('%s\n', repmat('=',1,90));
    fprintf('%-10s  %-8s  %-6s  %-6s  %-6s  %-6s  %-14s  %-12s  %-8s\n', ...
            'waveform','dur','r_stim','isi','blk','reps','F1','influence','F1>tgt%');
    for ci = 1:n_combos
        f1m  = mean(gr_f1(ci,:),'omitnan');
        f1s  = std(gr_f1(ci,:),'omitnan');
        infm = mean(gr_influence(ci,:),'omitnan');
        pct  = 100*mean(gr_f1(ci,:)>=F1_target,'omitnan');
        fprintf('%-10s  %-8.2f  %-6.0f  %-6.1f  %-6.0f  %-6.0f  %-14s  %-12.4f  %-8.0f\n', ...
                combo_waves{ci}.type, combos(ci,1), combos(ci,2), combos(ci,3), ...
                combos(ci,4), combo_nreps(ci), ...
                sprintf('%.2f+/-%.2f',f1m,f1s), infm, pct);
    end

    % Plot: F1 vs stim_dur, colored by waveform
    dark = [0.07 0.07 0.10];
    for bsf = unique(combos(:,4))'
        for isi_v = unique(combos(:,3))'
            for rs = unique(combos(:,2))'
                idx_p = combos(:,4)==bsf & combos(:,3)==isi_v & combos(:,2)==rs;
                if sum(idx_p)<2, continue; end
                fig = figure('Name',sprintf('F1 bsf=%d isi=%.1f r=%d',bsf,isi_v,rs), ...
                             'Position',[50 50 900 500],'Color',dark);
                ax  = axes(fig,'Color',dark,'XColor','w','YColor','w'); hold(ax,'on');
                wave_types = unique(cellfun(@(w)w.type, combo_waves(idx_p),'UniformOutput',false));
                cmap = lines(numel(wave_types)); ls = {};
                for k=1:numel(wave_types)
                    wt   = wave_types{k};
                    idx2 = idx_p & cellfun(@(w)strcmp(w.type,wt),combo_waves);
                    dv   = combos(idx2,1);
                    f1m  = mean(gr_f1(idx2,:),2,'omitnan');
                    f1s  = std(gr_f1(idx2,:),0,2);
                    [ds,si2] = sort(dv); col = cmap(k,:);
                    if numel(ds)>1
                        fill(ax,[ds' fliplr(ds')], ...
                             [(f1m(si2)+f1s(si2))' fliplr((f1m(si2)-f1s(si2))')], ...
                             col,'FaceAlpha',0.15,'EdgeColor','none');
                    end
                    plot(ax,ds,f1m(si2),'o-','Color',col,'LineWidth',1.5, ...
                         'MarkerSize',7,'MarkerFaceColor',col);
                    ls{end+1}=wt; %#ok
                end
                yline(ax,F1_target,'w--','LineWidth',1.2);
                xlabel(ax,'Stim duration (s)'); ylabel(ax,'F1');
                title(ax,sprintf('F1 vs stim duration  |  r\\_stim=%dHz  ISI=%.1fs  blk=%dpx', ...
                      rs,isi_v,bsf),'Color','w','FontWeight','normal');
                legend(ax,ls,'TextColor','w','Color',dark,'EdgeColor',[0.3 0.3 0.3], ...
                       'Location','southeast');
                ylim(ax,[0 1.05]); ax.XGrid='on'; ax.YGrid='on'; ax.GridAlpha=0.1;
                set(fig,'Color',dark);
            end
        end
    end

    save('sweep_results_grid.mat','gr_f1','gr_influence','combo_nreps','combo_npulses', ...
         'combos','combo_waves','F1_target','expt','p','bio','sweep_grid');
    fprintf('Saved sweep_results_grid.mat\n');
end

%% ══════════════════════════════════════════════════════════════════════════════
%% BAYESIAN MINIMIZATION: find shortest protocol achieving F1 >= target
%% ══════════════════════════════════════════════════════════════════════════════
if ismember(RUN_MODE, {'bayes','both'})

    fprintf('=== BAYESIAN PROTOCOL MINIMIZATION ===\n');
    fprintf('Goal: minimize total experiment time s.t. F1 >= %.2f\n', F1_target);
    fprintf('N_cells=%d  block=%dpx  ~%d patterns per rep\n\n', ...
            p.N_cells, h_fixed.block_size, N_pulses_typical);

    seeds_bayes = rng_seeds(1:min(expt.n_seeds_bayes, numel(rng_seeds)));

    % n_reps is FREE — not derived from a time budget
    bayes_vars = [
        optimizableVariable('stim_dur',     expt.bounds.stim_dur,     'Transform','log')
        optimizableVariable('r_stim_max',   expt.bounds.r_stim_max,   'Transform','log')
        optimizableVariable('stim_min_isi', expt.bounds.stim_min_isi, 'Transform','log')
        optimizableVariable('n_reps',       expt.bounds.n_reps,       'Type','integer')
    ];

    all_results = struct();

    for wi = 1:numel(expt.waveforms)
        wv = expt.waveforms{wi};
        fprintf('--- Waveform: %s ---\n', wv.type);

        obj_fn = @(x) minimize_time_objective( ...
            x, wv, p, h, cfg, scale_info_fixed, n_scales_fixed, ...
            seeds_bayes, F1_target, expt.max_total_time, N_pulses_typical);

        if isempty(gcp('nocreate')), parpool; end

        bo = bayesopt(obj_fn, bayes_vars, ...
            'MaxObjectiveEvaluations', expt.max_evals, ...
            'IsObjectiveDeterministic', false, ...
            'UseParallel', true, ...
            'AcquisitionFunctionName', 'expected-improvement-plus', ...
            'Verbose', 1);

        best  = bo.XAtMinEstimatedObjective;
        best_t = bo.MinEstimatedObjective;
        total_time = N_pulses_typical * best.n_reps * (best.stim_dur + best.stim_min_isi);

        fprintf('\n=== RESULT: %s ===\n', wv.type);
        if best_t >= expt.max_total_time
            fprintf('WARNING: F1 target not achieved — increase bounds.n_reps or relax F1_target\n');
        else
            fprintf('Minimum protocol achieving F1>=%.2f:\n', F1_target);
            fprintf('  stim_dur:     %.3f s\n',  best.stim_dur);
            fprintf('  r_stim_max:   %.0f Hz\n', best.r_stim_max);
            fprintf('  stim_min_isi: %.3f s\n',  best.stim_min_isi);
            fprintf('  n_reps:       %d\n',       best.n_reps);
            fprintf('  N_pulses:     ~%d\n',      N_pulses_typical);
            fprintf('  total_stims:  ~%d\n',      N_pulses_typical * best.n_reps);
            fprintf('  total_time:   ~%.0f s  (%.1f min)\n', total_time, total_time/60);
        end

        all_results.(wv.type).bo        = bo;
        all_results.(wv.type).best       = best;
        all_results.(wv.type).total_time = total_time;
        all_results.(wv.type).waveform   = wv;

        fname = sprintf('sweep_min_%s.mat', wv.type);
        save(fname, 'bo','best','total_time','F1_target','wv','p','h_fixed');
        fprintf('Saved %s\n\n', fname);
    end

    % ── Cross-waveform summary ────────────────────────────────────────────────
    fprintf('\n%s\n', repmat('=',1,70));
    fprintf('CROSS-WAVEFORM COMPARISON  (F1 >= %.2f)\n', F1_target);
    fprintf('%s\n', repmat('=',1,70));
    fprintf('%-12s  %-10s  %-8s  %-8s  %-6s  %-12s\n', ...
            'waveform','total_min','dur_s','r_stim','reps','total_stims');
    times = nan(1, numel(expt.waveforms));
    for wi = 1:numel(expt.waveforms)
        wt = expt.waveforms{wi}.type;
        if ~isfield(all_results, wt), continue; end
        r  = all_results.(wt);
        b  = r.best;
        tt = r.total_time;
        times(wi) = tt;
        ok = tt < expt.max_total_time;
        fprintf('%-12s  %-10.1f  %-8.3f  %-8.0f  %-6d  %-12.0f  %s\n', ...
                wt, tt/60, b.stim_dur, b.r_stim_max, b.n_reps, ...
                N_pulses_typical*b.n_reps, ...
                select_str(ok,'OK','FAILED'));
    end
    [~, best_wi] = min(times);
    fprintf('\nBest waveform: %s  (%.1f min)\n', ...
            expt.waveforms{best_wi}.type, times(best_wi)/60);

    save('sweep_min_all.mat','all_results','F1_target','p','h_fixed','expt');
    fprintf('All results saved to sweep_min_all.mat\n');
end

fprintf('\nAll done.\n');

%% ══════════════════════════════════════════════════════════════════════════════
%% LOCAL FUNCTIONS
%% ══════════════════════════════════════════════════════════════════════════════

function s = select_str(cond, a, b)
if cond, s=a; else, s=b; end
end

function obj = minimize_time_objective(x, wv, p, h, cfg, scale_info, n_scales, ...
                                        seeds, F1_target, max_time, N_pulses_est)
%MINIMIZE_TIME_OBJECTIVE
% Returns total_time if F1 >= F1_target, else returns max_time (penalty).
% bayesopt minimizes this — finding the shortest protocol that works.

p.stim_dur      = x.stim_dur;
p.r_stim_max    = x.r_stim_max;
p.stim_min_isi  = x.stim_min_isi;
p.stim_waveform = wv;
n_reps          = x.n_reps;
if isempty(p.w_inhib_mean), p.w_inhib_mean = 1.5*p.w_excit_mean; end

% Compute expected total time (N_pulses varies by seed — use estimate)
trial_dur  = x.stim_dur + x.stim_min_isi;
total_time = N_pulses_est * n_reps * trial_dur;

% Hard ceiling — don't even simulate if already over budget
if total_time > max_time
    obj = max_time;
    return;
end

% Run simulation across seeds, compute mean F1
f1_vals = nan(1, numel(seeds));
for si = 1:numel(seeds)
    try
        [R, ps, Np, Ho, Wb, no] = run_sim_and_extract( ...
            p, h, cfg, scale_info, n_scales, seeds(si), n_reps);
        f1_vals(si) = compute_f1_at_reps(R, ps, Np, Ho, Wb, no, n_reps);
    catch
        f1_vals(si) = 0;
    end
end
mean_f1 = mean(f1_vals, 'omitnan');

% Objective: return total_time if F1 achieved, else penalty
if mean_f1 >= F1_target
    obj = total_time;          % minimize this
else
    % Smooth penalty: max_time + how far below target we are
    % This guides bayesopt toward the boundary rather than all-or-nothing
    obj = max_time + (F1_target - mean_f1) * max_time;
end
end

function waveform_vec = make_stim_waveform(stim_waveform, stim_dur, dt)
%MAKE_STIM_WAVEFORM  Build normalized [0,1] waveform vector for one trial.
%
%  stim_waveform: struct with field 'type' and optional params
%  stim_dur:      duration in seconds
%  dt:            timestep in seconds
%  Returns:       column vector, length = round(stim_dur/dt), values in [0,1]

n = round(stim_dur / dt);
t = linspace(0, 1, n)';   % normalized time [0,1]

switch stim_waveform.type
    case 'square'
        waveform_vec = ones(n,1);

    case 'ramp_up'
        waveform_vec = t;

    case 'ramp_down'
        waveform_vec = 1 - t;

    case 'triangle'
        waveform_vec = 1 - abs(2*t - 1);

    case 'sine'
        waveform_vec = sin(pi * t);

    case 'pulse_train'
        n_pulses   = stim_waveform.n_pulses;
        duty_cycle = stim_waveform.duty_cycle;   % fraction of each pulse period that's ON
        period     = 1 / n_pulses;               % in normalized time
        phase      = mod(t, period) / period;    % [0,1] within each pulse period
        waveform_vec = double(phase < duty_cycle);

    case 'custom'
        % User provides a normalized vector — resample to correct length
        raw = stim_waveform.vec(:);
        waveform_vec = interp1(linspace(0,1,numel(raw)), raw, t, 'linear', 0);
        waveform_vec = max(0, min(1, waveform_vec));

    otherwise
        error('Unknown waveform type: %s', stim_waveform.type);
end

waveform_vec = waveform_vec(:);
end




function [R_occ_trials,pattern_seq,N_pulses,H_occ,W_block_occ,n_occ] = ...
    run_sim_and_extract(p, h, cfg, scale_info, n_scales, seed, max_reps)

% Network
rng(seed);
cell_x   = rand(p.N_cells,1)*p.N_px_x;
cell_y   = rand(p.N_cells,1)*p.N_px_y;
is_excit = rand(p.N_cells,1) < p.frac_excit;
W = zeros(p.N_cells);
for i=1:p.N_cells, for j=1:p.N_cells
    if i~=j && rand()<p.conn_prob
        if is_excit(i), W(i,j)=p.w_excit_mean*(1+p.w_std_frac*randn());
        else,           W(i,j)=-p.w_inhib_mean*(1+p.w_std_frac*randn()); end
    end
end, end
if sum(W(:)~=0)==0, error('No edges'); end
D_s=rand(p.N_cells).*(p.syn_delay_max-p.syn_delay_min)+p.syn_delay_min;
D_steps=round(D_s/p.dt); D_steps(W==0)=0;
[pre_e,post_e]=find(W~=0);
w_e=W(sub2ind(size(W),pre_e,post_e));
del_e=D_steps(sub2ind(size(W),pre_e,post_e));

% Cell-to-block
sf=n_scales; bs_pre=scale_info{sf}.block_size;
re_pre=[1:bs_pre:p.N_px_y,p.N_px_y+1]; ce_pre=[1:bs_pre:p.N_px_x,p.N_px_x+1];
nr_pre=numel(re_pre)-1; nc_pre=numel(ce_pre)-1;
cell_block_pre=zeros(p.N_cells,1);
for ci=1:p.N_cells
    rb=min(nr_pre,max(1,ceil((cell_y(ci)-0.5)/bs_pre)));
    cb=min(nc_pre,max(1,ceil((cell_x(ci)-0.5)/bs_pre)));
    cell_block_pre(ci)=(rb-1)*nc_pre+cb;
end

% Hadamard over occupied blocks
occ_blocks_pre=unique(cell_block_pre); n_occ=numel(occ_blocks_pre);
had_n_occ=2^ceil(log2(max(n_occ+1,4*n_occ)));
H_had=hadamard(had_n_occ);
H_occ_design=double((H_had(2:end,2:n_occ+1)+1)/2>0);
N_pulses=size(H_occ_design,1);
cell_occ_idx=zeros(p.N_cells,1);
for ci=1:p.N_cells, cell_occ_idx(ci)=find(occ_blocks_pre==cell_block_pre(ci)); end
stim_profile=H_occ_design(:,cell_occ_idx)';

% Pattern sequence
rng(seed+1); pattern_seq=[];
for r=1:max_reps, pattern_seq=[pattern_seq;randperm(N_pulses)']; end %#ok
n_trials=numel(pattern_seq);
stim_onsets=(1:n_trials)'*p.stim_min_isi;
p.T=ceil(stim_onsets(end)+p.stim_dur+2);

% Precompute waveform for this trial duration
stim_wave = make_stim_waveform(p.stim_waveform, p.stim_dur, p.dt);
n_wave    = numel(stim_wave);   % number of timesteps in one stim window

% Precompute stim onset indices for fast lookup
t_vec=0:p.dt:p.T; N_t=length(t_vec);
onset_idx = round(stim_onsets / p.dt) + 1;   % 1-based indices into t_vec

% Simulate
F_traces=zeros(p.N_cells,N_t,'single');
Ca_fast=zeros(p.N_cells,1); Ca_slow=zeros(p.N_cells,1); syn_in=zeros(p.N_cells,1);
max_delay=max(D_steps(:))+2; spike_buf=false(p.N_cells,max_delay);
af=exp(-p.dt/p.tau_ca_rise); as=exp(-p.dt/p.tau_ca_decay); ay=exp(-p.dt/p.tau_syn);

for ti=1:N_t
    % Waveform-based light drive — look up which trials are active at this step
    r_light=zeros(p.N_cells,1);
    for k=1:n_trials
        offset = ti - onset_idx(k);          % steps since this trial started
        if offset >= 0 && offset < n_wave
            amp = stim_wave(offset+1);        % waveform amplitude at this offset
            if amp > 0
                pp = pattern_seq(k);
                r_light = r_light + p.r_stim_max * amp * stim_profile(:,pp);
            end
        end
    end
    if ~isempty(pre_e)
        past_idx=mod(ti-del_e-1,max_delay)+1;
        fired_past=spike_buf(sub2ind(size(spike_buf),pre_e,past_idx));
        syn_drive=accumarray(post_e,w_e.*fired_past,[p.N_cells,1]);
        syn_in=syn_in*ay+syn_drive;
    end
    r_total=p.r_spont+r_light+syn_in;
    fired=rand(p.N_cells,1)<min(0.95,max(0,1-exp(-r_total*p.dt)));
    spike_buf(:,mod(ti-1,max_delay)+1)=fired;
    Ca_fast=Ca_fast*af+fired; Ca_slow=Ca_slow*as+fired;
    Ca=max(Ca_slow-Ca_fast,0);
    F_traces(:,ti)=single(p.F_baseline+p.dF_F_max*Ca+p.noise_sigma*randn(p.N_cells,1));
end

% Block measurements
si_s=scale_info{sf}; nb=si_s.n_blocks; bs=si_s.block_size;
row_edges=[1:bs:p.N_px_y,p.N_px_y+1]; col_edges=[1:bs:p.N_px_x,p.N_px_x+1];
n_rows_b=numel(row_edges)-1; n_cols_b=numel(col_edges)-1;
sq2=sqrt(2)*p.PSF_sigma_px; M_bc=zeros(nb,p.N_cells);
for r=1:n_rows_b
    y0=row_edges(r)-1; y1=row_edges(r+1)-1;
    for cb2=1:n_cols_b
        x0=col_edges(cb2)-1; x1=col_edges(cb2+1)-1; bidx=(r-1)*n_cols_b+cb2;
        ey=(erf((y1-cell_y)/sq2)-erf((y0-cell_y)/sq2))/2;
        ex=(erf((x1-cell_x)/sq2)-erf((x0-cell_x)/sq2))/2;
        M_bc(bidx,:)=(ex.*ey)';
    end
end
F_cell_dff=(double(F_traces)-p.F_baseline)/p.F_baseline;
F_rec=si_s.H_pinv*(double(si_s.H_exp)*M_bc*F_cell_dff);

% R_occ_trials
H_occ=H_occ_design;
n_es=round(cfg.n_early_start_s/p.dt); n_ee=round(cfg.n_early_end_s/p.dt);
n_ls=round(cfg.n_late_start_s/p.dt);  n_le=round(cfg.n_late_end_s/p.dt);
R_occ_trials=zeros(n_trials,n_occ);
for k=1:n_trials
    t0=round(stim_onsets(k)/p.dt);
    ei=t0+n_es:min(N_t,t0+n_ee); li=t0+n_ls:min(N_t,t0+n_le);
    if isempty(ei)||isempty(li), continue; end
    baseline=mean(F_rec(occ_blocks_pre,ei),2);
    resp=mean(F_rec(occ_blocks_pre,li),2)-baseline;
    pp=pattern_seq(k); resp(H_occ(pp,:)'==1)=0;
    R_occ_trials(k,:)=resp';
end

% Ground truth
W_block=zeros(nb,nb);
for i=1:p.N_cells, for j=1:p.N_cells
    if i~=j&&W(i,j)~=0, W_block(cell_block_pre(i),cell_block_pre(j))=1; end
end, end
W_block_occ=W_block(occ_blocks_pre,occ_blocks_pre);
end


function f1=compute_f1_at_reps(R_occ_trials,pattern_seq,N_pulses,H_occ, ...
                                 W_block_occ,n_occ,n_reps)
R_occ_sub=zeros(N_pulses,n_occ);
for pp=1:N_pulses
    tidx=find(pattern_seq==pp); tidx=tidx(1:min(n_reps,numel(tidx)));
    R_occ_sub(pp,:)=mean(R_occ_trials(tidx,:),1);
end
C_sub=zeros(n_occ,n_occ);
for j=1:n_occ
    off=H_occ(:,j)==0;
    C_sub(:,j)=(H_occ(off,:)'*R_occ_sub(off,j))/sum(off);
end
r_flat=R_occ_sub(R_occ_sub~=0);
if isempty(r_flat), f1=0; return; end
null_std=std(r_flat)/sqrt(round(N_pulses/2));
thresh=3*null_std; best_f1=0;
for thr=thresh*[0.25 0.5 0.75 1.0 1.25 1.5 2.0 3.0]
    Ce=abs(C_sub)>thr; Ce(logical(eye(n_occ)))=0;
    tp=sum(Ce(:)&W_block_occ(:)); fp=sum(Ce(:)&~W_block_occ(:));
    fn=sum(~Ce(:)&W_block_occ(:));
    p2=tp/max(tp+fp,1); r2=tp/max(tp+fn,1);
    f1t=2*p2*r2/max(p2+r2,eps);
    if f1t>best_f1, best_f1=f1t; end
end
f1=best_f1;
end


%% ── Hadamard helpers ─────────────────────────────────────────────────────────
function [mask_stack,scale_info,corr_results]=hadamard_multiscale_optimised( ...
        img_dims,block_size_coarse,block_size_fine,n_patterns_per_scale,D_max_px,shift_seed)
assert(block_size_coarse>=block_size_fine);
ratio=block_size_coarse/block_size_fine;
assert(abs(log2(ratio)-round(log2(ratio)))<1e-9);
n_scales=3; block_sizes=block_size_coarse./(2.^(0:n_scales-1));
if nargin<4||isempty(n_patterns_per_scale), n_pat=repmat({[]},1,n_scales);
elseif isscalar(n_patterns_per_scale), n_pat=repmat({n_patterns_per_scale},1,n_scales);
else, assert(numel(n_patterns_per_scale)==n_scales); n_pat=num2cell(n_patterns_per_scale); end
if nargin<5||isempty(D_max_px), D_max_px=[]; end
if nargin<6||isempty(shift_seed), shift_seed=42; end
scale_info=[]; corr_results=[]; all_stacks=cell(1,n_scales);
for s=1:n_scales
    bs=block_sizes(s);
    [ms_o,si,cr]=had_build_scale(img_dims,bs,n_pat{s},D_max_px,[0 0],true);
    rng(shift_seed+s); dc=4;
    dy=floor(bs/2)+randi([-dc dc]); dx=floor(bs/2)+randi([-dc dc]);
    [ms_s,si_s,~]=had_build_scale(img_dims,bs,n_pat{s},D_max_px,[dy dx],false);
    O=had_overlap(si,si_s,img_dims); H_eff=double(si_s.H_exp)*O;
    Hpj=pinv([double(si.H_exp);H_eff]);
    offset=sum(cellfun(@(x)size(x,3),all_stacks(1:s-1)));
    si.pattern_range=[offset+1,offset+si.n_patterns*2];
    si.block_map_shift=si_s.block_map; si.shift_yx=[dy dx];
    si.H_exp_shift_eff=H_eff; si.H_pinv_joint=Hpj; si.corr_shift=cr;
    all_stacks{s}=cat(3,ms_o,ms_s); scale_info{s}=si; corr_results{s}=cr;
end
mask_stack=cat(3,all_stacks{:});
end

function [mask_stack,fine_info,corr_results]=had_build_scale( ...
        img_dims,block_size,n_patterns_target,D_max_px,shift_yx,use_greedy)
img_h=img_dims(1); img_w=img_dims(2); sy=shift_yx(1); sx=shift_yx(2);
if nargin<6, use_greedy=true; end
if sy==0&&sx==0
    row_edges=[1:block_size:img_h,img_h+1]; col_edges=[1:block_size:img_w,img_w+1];
else
    row_edges=unique([1,sy+1:block_size:img_h,img_h+1]);
    col_edges=unique([1,sx+1:block_size:img_w,img_w+1]);
end
n_rows_b=numel(row_edges)-1; n_cols_b=numel(col_edges)-1; n_blocks=n_rows_b*n_cols_b;
block_map=zeros(img_h,img_w,'uint8'); block_rc=zeros(n_blocks,2); block_edges=zeros(n_blocks,4);
for r=1:n_rows_b, for c=1:n_cols_b
    b=(r-1)*n_cols_b+c; r1=row_edges(r); r2=row_edges(r+1)-1;
    c1=col_edges(c); c2=col_edges(c+1)-1;
    block_map(r1:r2,c1:c2)=b; block_rc(b,:)=[r,c]; block_edges(b,:)=[r1,r2,c1,c2];
end, end
had_n=2^ceil(log2(n_blocks+1));
if isempty(n_patterns_target), n_patterns_target=max(8,floor(had_n/4)); end
n_patterns_target=min(n_patterns_target,had_n);
H=hadamard(had_n); Hbin=uint8((H+1)/2); greedy_max=256;
if ~use_greedy
    perm=randperm(had_n-1)+1; col_assignment=perm(1:n_blocks)';
elseif n_blocks<=greedy_max
    if isempty(D_max_px), D_max_blocks=sqrt(2); else, D_max_blocks=D_max_px/block_size; end
    H_pm1=double(H)*2-1; avail=2:had_n; dist_mat=zeros(n_blocks);
    for bi=1:n_blocks, for bj=1:n_blocks
        dr=block_rc(bi,1)-block_rc(bj,1); dc=block_rc(bi,2)-block_rc(bj,2);
        dist_mat(bi,bj)=sqrt(dr^2+dc^2);
    end, end
    col_assignment=zeros(n_blocks,1); used=false(had_n,1); used(1)=true;
    for bidx=1:n_blocks
        asgn=find(col_assignment>0); inr=asgn(dist_mat(bidx,asgn)<=D_max_blocks);
        if isempty(inr), c=avail(find(~used(avail),1));
        else
            ua=avail(~used(avail)); dots=H_pm1(:,ua)'*H_pm1(:,col_assignment(inr));
            [~,best]=min(sum(dots,2)/had_n); c=ua(best);
        end
        col_assignment(bidx)=c; used(c)=true;
    end
else
    n_bits=ceil(log2(had_n)); morton=zeros(n_blocks,1,'uint32');
    for b=1:n_blocks
        ri=block_rc(b,1)-1; ci=block_rc(b,2)-1; code=uint32(0);
        for bit=0:ceil(n_bits/2)-1
            code=bitor(code,bitor(bitshift(uint32(bitand(ri,2^bit)),bit), ...
                                  bitshift(uint32(bitand(ci,2^bit)),bit+1)));
        end, morton(b)=code;
    end
    br=zeros(n_blocks,1,'uint32');
    for b=1:n_blocks
        code=morton(b); rev=uint32(0);
        for bit=0:n_bits-1
            rev=bitor(rev,bitshift(uint32(bitand(code,uint32(2^bit))),n_bits-1-2*bit));
        end, br(b)=rev;
    end
    col_assignment=mod(br,had_n-1)+2; used=false(had_n,1); used(1)=true; fc=zeros(n_blocks,1);
    [~,ord]=sort(col_assignment);
    for b=ord'
        c=col_assignment(b);
        if ~used(c), fc(b)=c; used(c)=true;
        else
            for d=1:had_n-2, c2=mod(c-2+d,had_n-1)+2;
                if ~used(c2), fc(b)=c2; used(c2)=true; break; end
            end
        end
    end, col_assignment=fc;
end
H_pm1=H(:,col_assignment); seq=sum(abs(diff(H_pm1,1,2)),2)/2;
[~,ro]=sortrows([-seq,(1:had_n)']); row_sel=sort(ro(1:n_patterns_target));
H_exp=Hbin(row_sel,col_assignment); H_pinv=pinv(double(H_exp));
cols_f=double(H_exp); cv=var(cols_f,0,1); vi=cv>0; R_within=nan(n_blocks);
if sum(vi)>=2, Rv=corrcoef(cols_f(:,vi)); idx=find(vi); R_within(idx,idx)=Rv; end
ut=R_within(triu(true(n_blocks),1));
mean_r_all=mean(ut,'omitnan'); median_r_all=median(ut,'omitnan');
r_horiz=[]; r_vert=[];
for b=1:n_blocks
    rb=block_rc(b,1); cb=block_rc(b,2);
    if cb<n_cols_b, nb2=(rb-1)*n_cols_b+cb+1;
        r_horiz(end+1)=had_safe_corr(cols_f(:,b),cols_f(:,nb2)); end %#ok
    if rb<n_rows_b, nb2=rb*n_cols_b+cb;
        r_vert(end+1)=had_safe_corr(cols_f(:,b),cols_f(:,nb2)); end %#ok
end
mean_r_nbr=mean([r_horiz r_vert],'omitnan');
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
corr_results.mean_r_horiz=mean(r_horiz,'omitnan'); corr_results.mean_r_vert=mean(r_vert,'omitnan');
corr_results.mean_r_diag=NaN; corr_results.r_horiz=r_horiz; corr_results.r_vert=r_vert;
corr_results.r_diag=[]; corr_results.r_by_dist=[]; corr_results.dist_bins=[];
corr_results.cross_scale={};
end

function O=had_overlap(si_o,si_s,~)
no=si_o.n_blocks; ns=si_s.n_blocks; O=zeros(ns,no);
for bs=1:ns
    r1s=si_s.block_edges(bs,1); r2s=si_s.block_edges(bs,2);
    c1s=si_s.block_edges(bs,3); c2s=si_s.block_edges(bs,4);
    as=(r2s-r1s+1)*(c2s-c1s+1); if as==0, continue; end
    for bo=1:no
        r1o=si_o.block_edges(bo,1); r2o=si_o.block_edges(bo,2);
        c1o=si_o.block_edges(bo,3); c2o=si_o.block_edges(bo,4);
        ovr=max(0,min(r2s,r2o)-max(r1s,r1o)+1); ovc=max(0,min(c2s,c2o)-max(c1s,c1o)+1);
        O(bs,bo)=(ovr*ovc)/as;
    end
end
end

function r=had_safe_corr(a,b)
if var(a)==0||var(b)==0, r=NaN; else, rv=corrcoef(a,b); r=rv(1,2); end
end