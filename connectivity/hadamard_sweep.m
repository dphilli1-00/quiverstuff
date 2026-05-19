%% hadamard_sweep.m
%
% Two-mode parameter sweep for Hadamard connectivity analysis:
%
%   MODE 1 — GRID SWEEP (parfor parallel)
%     Maps F1 vs reps across a grid of (w_excit, r_spont, noise_sigma).
%     Each combo runs ONE long sim, then subsamples to find min reps for F1>target.
%     Multiple seeds give statistics. Results plotted and saved.
%
%   MODE 2 — BAYESIAN BOUNDARY SEARCH
%     Finds the surface where F1 crosses F1_target as a function of
%     (w_excit, r_spont, noise_sigma, n_reps) using bayesopt.
%     Much more efficient than grid search for characterizing the boundary.
%     Requires Statistics and Machine Learning Toolbox.
%
% Set RUN_MODE below to select.

clear; close all; clc;

%% ── RUN MODE ─────────────────────────────────────────────────────────────────
RUN_MODE = 'grid';   % 'grid' | 'bayes' | 'both'
if isempty(gcp('nocreate'))
    parpool(8);
end

%% ── SHARED FIXED PARAMETERS ─────────────────────────────────────────────────
p.frac_excit    = 0.80;
p.w_inhib_mean  = [];      % [] = auto: 1.5 * w_excit_mean
p.w_std_frac    = 0.20;
p.conn_prob     = 0.30;
p.N_cells       = 5;
p.N_px_x        = 400;
p.N_px_y        = 80;
p.dt            = 0.001;   % 1 kHz
p.tau_syn       = 0.25;
p.syn_delay_min = 0.04;
p.syn_delay_max = 0.18;
p.stim_dur      = 0.1;
p.stim_min_isi  = 3.0;
p.r_stim_max    = 30;
p.tau_ca_rise   = 0.05;
p.tau_ca_decay  = 1.20;
p.dF_F_max      = 2.5;
p.F_baseline    = 1.0;
p.PSF_sigma_px  = 2.5;

h.block_size_coarse = 64;
h.block_size_fine   = 16;
h.D_max_px          = 40;
h.shift_seed        = 42;

cfg.n_early_start_s = 0.01;
cfg.n_early_end_s   = 0.03;
cfg.n_late_start_s  = 0.30;
cfg.n_late_end_s    = 0.70;

F1_target  = 0.80;
rng_seeds  = [7 42 123];

%% ── BUILD HADAMARD MASKS ONCE (shared across all runs) ───────────────────────
fprintf('Building Hadamard masks...\n');
img_dims = [p.N_px_y, p.N_px_x];
[~, scale_info, ~] = hadamard_multiscale_optimised( ...
    img_dims, h.block_size_coarse, h.block_size_fine, [16 64 128], ...
    h.D_max_px, h.shift_seed);
n_scales = numel(scale_info);
fprintf('Done.\n\n');

%% ══════════════════════════════════════════════════════════════════════════════
%% MODE 1: GRID SWEEP (parfor)
%% ══════════════════════════════════════════════════════════════════════════════
if ismember(RUN_MODE, {'grid','both'})

    sweep_grid.w_excit_mean = [0.5 1.0 2.0];
    sweep_grid.r_spont      = [0.0 0.5];
    sweep_grid.noise_sigma  = [0.0 0.03];
    max_reps_grid     = 40;
    reps_test         = [5 10 20 40];
    reps_test         = reps_test(reps_test <= max_reps_grid);
    n_seeds           = numel(rng_seeds);

    [G_w, G_r, G_n]   = ndgrid(sweep_grid.w_excit_mean, sweep_grid.r_spont, sweep_grid.noise_sigma);
    combos             = [G_w(:), G_r(:), G_n(:)];
    n_combos           = size(combos,1);

    fprintf('=== GRID SWEEP ===\n');
    fprintf('%d combos x %d seeds = %d runs  (parfor)\n', ...
            n_combos, n_seeds, n_combos*n_seeds);
    fprintf('Reps tested: [%s]  target F1: %.2f\n\n', num2str(reps_test), F1_target);

    % Pack per-combo p structs for parfor
    p_arr = repmat(p, n_combos, 1);
    for ci = 1:n_combos
        p_arr(ci).w_excit_mean = combos(ci,1);
        p_arr(ci).r_spont      = combos(ci,2);
        p_arr(ci).noise_sigma  = combos(ci,3);
        p_arr(ci).w_inhib_mean = 1.5 * combos(ci,1);
    end

    gr_min_reps = nan(n_combos, n_seeds);
    gr_f1_curve = nan(n_combos, n_seeds, numel(reps_test));
    gr_best_f1  = nan(n_combos, n_seeds);

    t_grid = tic;
    parfor ci = 1:n_combos
        pi = p_arr(ci);
        min_reps_ci = nan(1, n_seeds);
        f1_curve_ci = nan(n_seeds, numel(reps_test));
        best_f1_ci  = nan(1, n_seeds);

        for si = 1:n_seeds
            try
                [R_occ_t, pat_seq, N_puls, H_occ, W_blk_occ, n_occ] = ...
                    run_sim_and_extract(pi, h, cfg, scale_info, n_scales, ...
                                        rng_seeds(si), max_reps_grid);
                f1c   = zeros(1, numel(reps_test));
                minr  = nan;
                for ri = 1:numel(reps_test)
                    fv = compute_f1_at_reps(R_occ_t, pat_seq, N_puls, ...
                             H_occ, W_blk_occ, n_occ, reps_test(ri));
                    f1c(ri) = fv;
                    if fv >= F1_target && isnan(minr), minr = reps_test(ri); end
                end
                min_reps_ci(si)    = minr;
                f1_curve_ci(si,:)  = f1c;
                best_f1_ci(si)     = f1c(end);
            catch
                % leave as nan
            end
        end
        gr_min_reps(ci,:)   = min_reps_ci;
        gr_f1_curve(ci,:,:) = f1_curve_ci;
        gr_best_f1(ci,:)    = best_f1_ci;
    end
    fprintf('Grid sweep done in %.1f min\n', toc(t_grid)/60);

    % Summary table
    fprintf('\n%s\n', repmat('=',1,85));
    fprintf('SUMMARY: min reps for F1>%.2f (mean+/-std, %d seeds, N=%d)\n', ...
            F1_target, n_seeds, p.N_cells);
    fprintf('%s\n', repmat('=',1,85));
    fprintf('%-8s  %-8s  %-8s  %-14s  %-12s  %-8s\n', ...
            'w_excit','r_spont','noise','min_reps','best_F1','never%');
    for ci = 1:n_combos
        mr   = gr_min_reps(ci,:);
        bf   = gr_best_f1(ci,:);
        nevp = 100*mean(isnan(mr));
        mrf  = mr(~isnan(mr));
        if isempty(mrf), mrs='never';
        else, mrs=sprintf('%.0f+/-%.0f',mean(mrf),std(mrf)); end
        fprintf('%-8.2f  %-8.1f  %-8.3f  %-14s  %-12s  %-8.0f\n', ...
                combos(ci,1), combos(ci,2), combos(ci,3), mrs, ...
                sprintf('%.2f+/-%.2f',mean(bf,'omitnan'),std(bf,'omitnan')), nevp);
    end

    % F1 vs reps plot
    dark = [0.07 0.07 0.10];
    for noise_plot = unique(combos(:,3))'
        idx_p = abs(combos(:,3)-noise_plot)<1e-6;
        fig   = figure('Name',sprintf('F1 vs reps noise=%.3f',noise_plot), ...
                       'Position',[50 50 960 560],'Color',dark);
        ax    = axes(fig,'Color',dark,'XColor','w','YColor','w');
        hold(ax,'on');
        cp    = find(idx_p); cmap = lines(numel(cp)); ls = {};
        for k = 1:numel(cp)
            ci  = cp(k);
            f1m = squeeze(mean(gr_f1_curve(ci,:,:),2));
            f1s = squeeze(std(gr_f1_curve(ci,:,:),0,2));
            col = cmap(k,:);
            fill(ax,[reps_test fliplr(reps_test)], ...
                 [f1m'+f1s' fliplr(f1m'-f1s')], ...
                 col,'FaceAlpha',0.15,'EdgeColor','none');
            plot(ax,reps_test,f1m,'o-','Color',col, ...
                 'LineWidth',1.5,'MarkerSize',6,'MarkerFaceColor',col);
            ls{end+1}=sprintf('w=%.1f spont=%.1f',combos(ci,1),combos(ci,2)); %#ok
        end
        yline(ax,F1_target,'w--','LineWidth',1.2);
        xlabel(ax,'Reps'); ylabel(ax,'F1');
        title(ax,sprintf('F1 vs reps  noise=%.3f  N=%d  %d seeds', ...
              noise_plot,p.N_cells,n_seeds),'Color','w','FontWeight','normal');
        legend(ax,ls,'TextColor','w','Color',dark,'EdgeColor',[0.3 0.3 0.3], ...
               'Location','southeast');
        xlim(ax,[0 max(reps_test)+3]); ylim(ax,[0 1.05]);
        ax.XGrid='on'; ax.YGrid='on'; ax.GridAlpha=0.1;
    end

    save('sweep_results_grid.mat','gr_min_reps','gr_f1_curve','gr_best_f1', ...
         'combos','reps_test','F1_target','p','grid');
    fprintf('Saved sweep_results_grid.mat\n');
end

%% ══════════════════════════════════════════════════════════════════════════════
%% MODE 2: BAYESIAN BOUNDARY SEARCH
%% ══════════════════════════════════════════════════════════════════════════════
if ismember(RUN_MODE, {'bayes','both'})

    fprintf('\n=== BAYESIAN BOUNDARY SEARCH ===\n');
    fprintf('Finding surface where F1=%.2f as fn of (w, spont, noise, reps)\n\n', ...
            F1_target);

    bayes_vars = [
        optimizableVariable('w_excit',      [0.1 2.0], 'Transform','log')
        optimizableVariable('r_spont',      [0.0 3.0])
        optimizableVariable('noise_sigma',  [0.0 0.2])
        optimizableVariable('n_reps',       [5 80], 'Type','integer')
    ];

    seeds_bayes = rng_seeds(1:2);   % 2 seeds per eval — bayesopt handles exploration
    obj_fn = @(x) bayes_objective(x, p, h, cfg, scale_info, n_scales, ...
                                   seeds_bayes, F1_target);

    t_bayes = tic;
    bo_result = bayesopt(obj_fn, bayes_vars, ...
        'MaxObjectiveEvaluations', 60, ...
        'IsObjectiveDeterministic', false, ...
        'UseParallel', true, ...
        'AcquisitionFunctionName', 'expected-improvement-plus', ...
        'PlotFcn', {@plotObjectiveModel, @plotMinObjective}, ...
        'Verbose', 1);
    fprintf('Bayesian search done in %.1f min\n', toc(t_bayes)/60);

    best = bo_result.XAtMinEstimatedObjective;
    fprintf('\n--- Estimated boundary (F1=%.2f) ---\n', F1_target);
    fprintf('  w_excit:     %.3f\n', best.w_excit);
    fprintf('  r_spont:     %.2f Hz\n', best.r_spont);
    fprintf('  noise_sigma: %.3f\n', best.noise_sigma);
    fprintf('  n_reps:      %d\n', best.n_reps);

    save('sweep_results_bayes.mat','bo_result','F1_target','p');
    fprintf('Saved sweep_results_bayes.mat\n');
end

fprintf('\nAll done.\n');

%% ══════════════════════════════════════════════════════════════════════════════
%% LOCAL FUNCTIONS
%% ══════════════════════════════════════════════════════════════════════════════

function obj = bayes_objective(x, p, h, cfg, scale_info, n_scales, seeds, F1_target)
p.w_excit_mean = x.w_excit;
p.r_spont      = x.r_spont;
p.noise_sigma  = x.noise_sigma;
p.w_inhib_mean = 1.5 * x.w_excit;
n_reps         = x.n_reps;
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
obj = F1_target - mean(f1_vals,'omitnan');
end


function [R_occ_trials, pattern_seq, N_pulses, H_occ, W_block_occ, n_occ] = ...
    run_sim_and_extract(p, h, cfg, scale_info, n_scales, seed, max_reps)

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

% Cell-to-block assignment
sf=n_scales; bs_pre=scale_info{sf}.block_size;
re_pre=[1:bs_pre:p.N_px_y,p.N_px_y+1]; ce_pre=[1:bs_pre:p.N_px_x,p.N_px_x+1];
nr_pre=numel(re_pre)-1; nc_pre=numel(ce_pre)-1;
cell_block_pre=zeros(p.N_cells,1);
for ci=1:p.N_cells
    rb=min(nr_pre,max(1,ceil((cell_y(ci)-0.5)/bs_pre)));
    cb=min(nc_pre,max(1,ceil((cell_x(ci)-0.5)/bs_pre)));
    cell_block_pre(ci)=(rb-1)*nc_pre+cb;
end

% Small Hadamard over occupied blocks
occ_blocks_pre=unique(cell_block_pre); n_occ=numel(occ_blocks_pre);
had_n_occ=2^ceil(log2(max(n_occ+1,4*n_occ)));
H_had=hadamard(had_n_occ);
H_occ_design=double((H_had(2:end,2:n_occ+1)+1)/2>0);
N_pulses=size(H_occ_design,1);

cell_occ_idx=zeros(p.N_cells,1);
for ci=1:p.N_cells, cell_occ_idx(ci)=find(occ_blocks_pre==cell_block_pre(ci)); end
stim_profile=H_occ_design(:,cell_occ_idx)';

rng(seed+1); pattern_seq=[];
for r=1:max_reps, pattern_seq=[pattern_seq;randperm(N_pulses)']; end %#ok
n_trials=numel(pattern_seq);
stim_onsets=(1:n_trials)'*p.stim_min_isi;
p.T=ceil(stim_onsets(end)+p.stim_dur+2);

% Simulate
t_vec=0:p.dt:p.T; N_t=length(t_vec);
F_traces=zeros(p.N_cells,N_t,'single');
Ca_fast=zeros(p.N_cells,1); Ca_slow=zeros(p.N_cells,1); syn_in=zeros(p.N_cells,1);
max_delay=max(D_steps(:))+2; spike_buf=false(p.N_cells,max_delay);
af=exp(-p.dt/p.tau_ca_rise); as=exp(-p.dt/p.tau_ca_decay); ay=exp(-p.dt/p.tau_syn);

for ti=1:N_t
    r_light=zeros(p.N_cells,1);
    for k=1:n_trials
        pp=pattern_seq(k);
        if t_vec(ti)>=stim_onsets(k)&&t_vec(ti)<stim_onsets(k)+p.stim_dur
            r_light=r_light+p.r_stim_max*stim_profile(:,pp); end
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
    if i~=j&&W(i,j)~=0
        W_block(cell_block_pre(i),cell_block_pre(j))=1; end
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
thresh=3*null_std;
best_f1=0;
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


%% ── Hadamard helpers (inline) ────────────────────────────────────────────────
function [mask_stack,scale_info,corr_results]=hadamard_multiscale_optimised( ...
        img_dims,block_size_coarse,block_size_fine,n_patterns_per_scale,D_max_px,shift_seed)
assert(block_size_coarse>=block_size_fine);
ratio=block_size_coarse/block_size_fine;
assert(abs(log2(ratio)-round(log2(ratio)))<1e-9);
n_scales=log2(ratio)+1; block_sizes=block_size_coarse./(2.^(0:n_scales-1));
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
