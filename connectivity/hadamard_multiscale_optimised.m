function [mask_stack, scale_info, corr_results] = hadamard_multiscale_optimised( ...
        img_dims, block_size_coarse, block_size_fine, n_patterns_per_scale, D_max_px, shift_seed)
% hadamard_multiscale_optimised
%
% Generates optimised Hadamard illumination masks across multiple spatial
% scales (coarse to fine, powers of 2).  At each scale TWO acquisitions are
% generated: an original tiling and a shifted tiling (bs/2 + small random
% dither in each axis).  A joint pseudo-inverse is computed that uses both
% acquisitions together, giving better reconstruction conditioning and
% reducing the effect of cells split across block boundaries.
%
% USAGE
%   [mask_stack, scale_info, corr_results] = ...
%       hadamard_multiscale_optimised([160,800], 80, 10)
%
%   [mask_stack, scale_info, corr_results] = ...
%       hadamard_multiscale_optimised([160,800], 80, 10, 64, 40, 7)
%       % 64 patterns/scale, 40 px connection range, shift seed 7
%
% INPUTS
%   img_dims             - [height, width] in pixels, e.g. [160, 800]
%   block_size_coarse    - largest block size in pixels, e.g. 80
%   block_size_fine      - smallest block size in pixels, e.g. 10
%                          block_size_coarse / block_size_fine must be a power of 2
%   n_patterns_per_scale - (optional) scalar or length-n_scales vector
%                          [] or omitted -> auto: 4*ceil(log2(N_blocks))
%   D_max_px             - (optional) max connection distance in pixels.
%                          Column assignment anti-correlates all block pairs
%                          within this distance. [] -> neighbours only.
%   shift_seed           - (optional) RNG seed for the random dither component
%                          of the half-block shift. Default: 42.
%
% OUTPUTS
%   mask_stack     - H x W x N_TOTAL_PATTERNS logical, all scales concatenated.
%                    At each scale: [original patterns | shifted patterns].
%                    Drop-in for protocol:
%                        masks{1} = num2cell(mask_stack, [1 2]);
%                        controlSignals{1}.NumberOfMasks = size(mask_stack, 3);
%
%   scale_info{s}  - struct per scale (s=1 = coarsest):
%       .block_size         block size in px
%       .n_blocks           number of original-grid blocks
%       .n_patterns         patterns per acquisition (original OR shifted)
%       .pattern_range      [first, last] global index into mask_stack
%                           covers BOTH original and shifted (2*n_patterns total)
%       .block_map          H x W uint8 — original tiling block indices
%       .block_map_shift    H x W uint8 — shifted tiling block indices
%       .shift_yx           [shift_y, shift_x] applied to the shifted grid (px)
%       .H_exp              n_patterns x n_blocks  (original acquisition)
%       .H_exp_shift_eff    n_patterns x n_blocks  (shifted, expressed in
%                           terms of original blocks via overlap matrix)
%       .H_pinv_joint       n_blocks x 2*n_patterns  joint reconstruction matrix
%                           F_blocks = H_pinv_joint * F_patterns_both
%       .H_pinv             n_blocks x n_patterns  single-acquisition fallback
%       .col_assignment  .row_selection  .sequency
%
%   corr_results{s} - struct per scale:
%       WITHIN-SCALE: .R_within .mean_r_all .median_r_all .mean_r_neighbour
%                     .mean_r_horiz .mean_r_vert .mean_r_diag
%                     .r_horiz .r_vert .r_diag .r_by_dist .dist_bins
%       CROSS-SCALE:  .cross_scale{sa} for each coarser scale sa
%
% RECONSTRUCTION (after acquisition)
%   For scale s, using joint system:
%       pr = scale_info{s}.pattern_range;          % global pattern indices
%       F_both   = F_patterns(pr(1):pr(2), :);     % 2*n_patterns x T
%       F_blocks = scale_info{s}.H_pinv_joint * double(F_both);
%
%   Single-acquisition fallback (original only):
%       F_orig   = F_patterns(pr(1) : pr(1)+scale_info{s}.n_patterns-1, :);
%       F_blocks = scale_info{s}.H_pinv * double(F_orig);

% ── 1.  Parse inputs ──────────────────────────────────────────────────────────
assert(block_size_coarse >= block_size_fine, ...
    'block_size_coarse must be >= block_size_fine');
ratio = block_size_coarse / block_size_fine;
assert(abs(log2(ratio) - round(log2(ratio))) < 1e-9, ...
    'block_size_coarse / block_size_fine must be a power of 2');

n_scales    = log2(ratio) + 1;
block_sizes = block_size_coarse ./ (2.^(0:n_scales-1));

if nargin < 4 || isempty(n_patterns_per_scale)
    n_pat = repmat({[]}, 1, n_scales);
elseif isscalar(n_patterns_per_scale)
    n_pat = repmat({n_patterns_per_scale}, 1, n_scales);
else
    assert(numel(n_patterns_per_scale) == n_scales, ...
        'n_patterns_per_scale must be scalar or length %d', n_scales);
    n_pat = num2cell(n_patterns_per_scale);
end

if nargin < 5 || isempty(D_max_px),   D_max_px   = []; end
if nargin < 6 || isempty(shift_seed), shift_seed = 42; end

fprintf('=== hadamard_multiscale_optimised ===\n');
fprintf('img_dims : %d x %d px\n', img_dims(1), img_dims(2));
fprintf('Scales   : %s px  (coarse to fine)\n', num2str(block_sizes, '%d  '));
fprintf('\n');

% ── 2.  Build each scale ──────────────────────────────────────────────────────
scale_info   = cell(1, n_scales);
corr_results = cell(1, n_scales);
all_stacks   = cell(1, n_scales);

for s = 1:n_scales
    bs = block_sizes(s);
    fprintf('-- Scale %d / %d  (%d px blocks) --\n', s, n_scales, bs);

    % Original tiling
    [ms_orig, si, cr] = build_one_scale(img_dims, bs, n_pat{s}, D_max_px, [0 0], true);

    % Shifted tiling: bs/2 + small random dither in [-bs/4, bs/4]
    rng(shift_seed + s);
    dither_cap = 4;   % fixed pixel cap — keeps edge partial blocks small at all scales
    dy = floor(bs/2) + randi([-dither_cap, dither_cap]);
    dx = floor(bs/2) + randi([-dither_cap, dither_cap]);
    shift_yx = [dy, dx];
    fprintf('Shift: [%d, %d] px (bs/2 + dither)\n', dy, dx);

    [ms_shift, si_shift, cr_shift] = build_one_scale(img_dims, bs, n_pat{s}, D_max_px, shift_yx, false);

    % Overlap matrix: O(b_shift, b_orig) = overlap_area / area(b_shift)
    % Effective H for shifted acquisition expressed in original-block basis
    O          = compute_overlap(si, si_shift, img_dims);
    H_eff_shft = double(si_shift.H_exp) * O;          % n_pat x n_blocks_orig

    % Joint system: stack both H matrices
    H_joint        = [double(si.H_exp); H_eff_shft];   % 2*n_pat x n_blocks
    H_pinv_joint   = pinv(H_joint);

    % Joint pseudo-inverse check
    chk = max(abs(H_pinv_joint * H_joint - eye(si.n_blocks)), [], 'all');
    fprintf('Joint pseudo-inverse check: max|H_pinv_joint*H_joint - I| = %.2e\n', chk);
    fprintf('(vs single-acq: %.2e)\n', max(abs(si.H_pinv * double(si.H_exp) - eye(si.n_blocks)),[],'all'));

    % Global pattern range covers original + shifted
    offset = sum(cellfun(@(x) size(x,3), all_stacks(1:s-1)));
    n_both = si.n_patterns * 2;
    si.pattern_range    = [offset+1, offset+n_both];
    si.block_map_shift  = si_shift.block_map;
    si.shift_yx         = shift_yx;
    si.H_exp_shift_eff  = H_eff_shft;
    si.H_pinv_joint     = H_pinv_joint;
    si.corr_shift       = cr_shift;   % correlation diagnostics for shifted grid

    all_stacks{s}   = cat(3, ms_orig, ms_shift);
    scale_info{s}   = si;
    corr_results{s} = cr;
    fprintf('\n');
end

% ── 3.  Concatenate ───────────────────────────────────────────────────────────
mask_stack = cat(3, all_stacks{:});

% ── 4.  All-pairs cross-scale correlations ────────────────────────────────────
fprintf('-- Cross-scale correlations (all pairs) --\n');
cross_scale_mean = nan(n_scales, n_scales);

for sb = 2:n_scales
    corr_results{sb}.cross_scale = cell(1, sb-1);
    map_b  = scale_info{sb}.block_map;
    cols_b = double(scale_info{sb}.H_exp);
    n_b    = scale_info{sb}.n_blocks;
    for sa = 1:sb-1
        map_a    = scale_info{sa}.block_map;
        cols_a   = double(scale_info{sa}.H_exp);
        n_common = min(size(cols_b,1), size(cols_a,1));
        r_cross  = nan(n_b, 1);
        for bidx = 1:n_b
            px_mask    = (map_b == bidx);
            parent_ids = unique(map_a(px_mask));
            parent_ids = parent_ids(parent_ids > 0);
            if isempty(parent_ids), continue; end
            overlap   = arrayfun(@(c) sum(map_a(px_mask)==c), parent_ids);
            [~, best] = max(overlap);
            ba        = parent_ids(best);
            r_cross(bidx) = safe_corr( ...
                cols_b(1:n_common,bidx), cols_a(1:n_common,ba));
        end
        mean_r = mean(r_cross, 'omitnan');
        cross_scale_mean(sa,sb) = mean_r;
        cs.r_per_block  = r_cross;  cs.mean_r = mean_r;
        cs.scale_a      = sa;       cs.scale_b = sb;
        cs.block_size_a = scale_info{sa}.block_size;
        cs.block_size_b = scale_info{sb}.block_size;
        corr_results{sb}.cross_scale{sa} = cs;
        fprintf('  Scale %d (%d px) vs Scale %d (%d px): mean r = %+.3f\n', ...
                sa, scale_info{sa}.block_size, sb, scale_info{sb}.block_size, mean_r);
    end
end
corr_results{1}.cross_scale = {};
fprintf('\n');

% ── 5.  Summary table ─────────────────────────────────────────────────────────
fprintf('%-10s  %-8s  %-12s  %-10s  %-12s  %-14s\n', ...
        'BlockSize', 'N_Blocks', 'Patterns(x2)', 'Shift(yx)', 'Mean_r_all', 'Mean_r_nbr');
fprintf('%s\n', repmat('-', 1, 80));
for s = 1:n_scales
    fprintf('%-10d  %-8d  %-12d  [%d,%d]%s  %-12.3f  %-14.3f\n', ...
            scale_info{s}.block_size, ...
            scale_info{s}.n_blocks, ...
            scale_info{s}.n_patterns, ...
            scale_info{s}.shift_yx(1), scale_info{s}.shift_yx(2), ...
            repmat(' ',1,max(0,5-numel(num2str(scale_info{s}.shift_yx)))), ...
            corr_results{s}.mean_r_all, ...
            corr_results{s}.mean_r_neighbour);
end
fprintf('%s\n', repmat('-', 1, 80));
fprintf('TOTAL patterns : %d  (%d original + %d shifted)\n', ...
        size(mask_stack,3), size(mask_stack,3)/2, size(mask_stack,3)/2);
fprintf('mask_stack     : %d x %d x %d\n\n', img_dims(1), img_dims(2), size(mask_stack,3));

fprintf('Cross-scale mean r (row=coarser, col=finer):\n');
fprintf('%-8s', 'px');
for s = 1:n_scales, fprintf('%-8d', scale_info{s}.block_size); end; fprintf('\n');
for sa = 1:n_scales
    fprintf('%-8d', scale_info{sa}.block_size);
    for sb = 1:n_scales
        if isnan(cross_scale_mean(sa,sb)), fprintf('%-8s','-');
        else, fprintf('%-+8.3f', cross_scale_mean(sa,sb)); end
    end
    fprintf('\n');
end

end % ── main ──────────────────────────────────────────────────────────────────


% =============================================================================
%  LOCAL: build_one_scale
%  Builds Hadamard masks for a single spatial scale and optional shift.
% =============================================================================
function [mask_stack, fine_info, corr_results] = build_one_scale( ...
        img_dims, block_size, n_patterns_target, D_max_px, shift_yx, use_greedy)

img_h = img_dims(1);
img_w = img_dims(2);
sy    = shift_yx(1);
sx    = shift_yx(2);
if nargin < 6 || isempty(use_greedy), use_greedy = true; end

% 1. Tile FOV (with optional shift)
if sy == 0 && sx == 0
    row_edges = [1 : block_size : img_h, img_h+1];
    col_edges = [1 : block_size : img_w, img_w+1];
else
    % Partial first block before the shift, then full blocks, last partial
    row_edges = unique([1, sy+1 : block_size : img_h, img_h+1]);
    col_edges = unique([1, sx+1 : block_size : img_w, img_w+1]);
end
n_rows_b = numel(row_edges) - 1;
n_cols_b = numel(col_edges) - 1;
n_blocks = n_rows_b * n_cols_b;

block_map  = zeros(img_h, img_w, 'uint8');
block_rc   = zeros(n_blocks, 2);
block_edges = zeros(n_blocks, 4);  % [r1, r2, c1, c2] — used for overlap
for r = 1:n_rows_b
    for c = 1:n_cols_b
        bidx = (r-1)*n_cols_b + c;
        r1 = row_edges(r);   r2 = row_edges(r+1)-1;
        c1 = col_edges(c);   c2 = col_edges(c+1)-1;
        block_map(r1:r2, c1:c2) = bidx;
        block_rc(bidx,:)    = [r, c];
        block_edges(bidx,:) = [r1, r2, c1, c2];
    end
end

% 2. Hadamard order (skip DC column 1 -> need had_n-1 >= n_blocks)
had_n = 2^ceil(log2(n_blocks + 1));

% 3. Pattern count
if isempty(n_patterns_target)
    n_patterns_target = max(8, floor(had_n / 4));
    fprintf('Auto n_patterns_target = %d  (N/4 = %d/4, had_n=%d)\n', ...
            n_patterns_target, had_n, had_n);
end
n_patterns_target = min(n_patterns_target, had_n);

% 4. Hadamard matrix
H    = hadamard(had_n);
Hbin = uint8((H + 1) / 2);

% 5. Column assignment
% Three strategies depending on grid size and whether this is the shifted grid:
%   a) Shifted grid              -> random permutation (fast, boundary coverage only)
%   b) Original, n_blocks <= 256 -> greedy distance-aware (full optimisation)
%   c) Original, n_blocks >  256 -> Morton/bit-reversal (fast, good neighbour anticorr)
greedy_max_blocks = 256;

if ~use_greedy
    % Shifted grid: random permutation
    perm = randperm(had_n - 1) + 1;
    col_assignment = perm(1:n_blocks)';
    fprintf('Column assignment: random permutation (shifted grid)\n');

elseif n_blocks <= greedy_max_blocks
    % Greedy distance-aware assignment
    if isempty(D_max_px)
        D_max_blocks = sqrt(2);
    else
        D_max_blocks = D_max_px / block_size;
    end

    H_pm1_all  = double(H) * 2 - 1;
    avail_cols = 2:had_n;

    dist_mat = zeros(n_blocks);
    for bi = 1:n_blocks
        for bj = 1:n_blocks
            dr = block_rc(bi,1) - block_rc(bj,1);
            dc = block_rc(bi,2) - block_rc(bj,2);
            dist_mat(bi,bj) = sqrt(dr^2 + dc^2);
        end
    end

    col_assignment = zeros(n_blocks, 1);
    used = false(had_n, 1); used(1) = true;
    for bidx = 1:n_blocks
        assigned     = find(col_assignment > 0);
        in_range     = assigned(dist_mat(bidx, assigned) <= D_max_blocks);
        if isempty(in_range)
            c = avail_cols(find(~used(avail_cols), 1));
        else
            unused_avail = avail_cols(~used(avail_cols));
            nbr_cols     = col_assignment(in_range);
            dots  = H_pm1_all(:, unused_avail)' * H_pm1_all(:, nbr_cols);
            score = sum(dots, 2) / had_n;
            [~, best] = min(score);
            c = unused_avail(best);
        end
        col_assignment(bidx) = c;
        used(c) = true;
    end
    fprintf('Column assignment: greedy anti-corr within %.1f blocks\n', D_max_blocks);

else
    % Morton/bit-reversal — O(N log N), good neighbour anti-correlation
    fprintf('Column assignment: Morton/bit-reversal (n_blocks=%d > %d greedy limit)\n', ...
            n_blocks, greedy_max_blocks);
    n_bits = ceil(log2(had_n));
    morton = zeros(n_blocks, 1, 'uint32');
    for bidx = 1:n_blocks
        r_idx = block_rc(bidx,1) - 1;
        c_idx = block_rc(bidx,2) - 1;
        code  = uint32(0);
        for bit = 0 : ceil(n_bits/2) - 1
            code = bitor(code, bitor( ...
                bitshift(uint32(bitand(r_idx, 2^bit)), bit), ...
                bitshift(uint32(bitand(c_idx, 2^bit)), bit+1)));
        end
        morton(bidx) = code;
    end
    bit_reversed = zeros(n_blocks, 1, 'uint32');
    for bidx = 1:n_blocks
        code = morton(bidx);
        rev  = uint32(0);
        for bit = 0:n_bits-1
            rev = bitor(rev, bitshift(uint32(bitand(code, uint32(2^bit))), n_bits-1-2*bit));
        end
        bit_reversed(bidx) = rev;
    end
    col_assignment = mod(bit_reversed, had_n - 1) + 2;
    % Resolve collisions greedily
    used = false(had_n, 1); used(1) = true;
    final_cols = zeros(n_blocks, 1);
    [~, order] = sort(col_assignment);
    for bidx = order'
        c = col_assignment(bidx);
        if ~used(c)
            final_cols(bidx) = c; used(c) = true;
        else
            for delta = 1:had_n-2
                c2 = mod(c - 2 + delta, had_n - 1) + 2;
                if ~used(c2), final_cols(bidx) = c2; used(c2) = true; break; end
            end
        end
    end
    col_assignment = final_cols;
end

% 6. Row selection — highest sequency first
H_pm1    = H(:, col_assignment);
sequency = sum(abs(diff(H_pm1, 1, 2)), 2) / 2;
[~, row_order]  = sortrows([-sequency, (1:had_n)']);
row_selection   = sort(row_order(1:n_patterns_target));

% 7. H_exp and single-acquisition pseudoinverse
H_exp  = Hbin(row_selection, col_assignment);
H_pinv = pinv(double(H_exp));
check_err = max(abs(H_pinv * double(H_exp) - eye(n_blocks)), [], 'all');
fprintf('Pseudo-inverse check: max|H_pinv*H_exp - I| = %.2e\n', check_err);

% 8. Correlation diagnostics (only computed for original grid, not shifted)
cols_f     = double(H_exp);
col_var    = var(cols_f, 0, 1);
valid_cols = col_var > 0;
n_valid    = sum(valid_cols);
fprintf('Constant-schedule blocks: %d / %d\n', n_blocks - n_valid, n_blocks);

R_within = nan(n_blocks, n_blocks);
if n_valid >= 2
    R_valid = corrcoef(cols_f(:, valid_cols));
    vi = find(valid_cols);
    R_within(vi, vi) = R_valid;
end
upper_tri    = R_within(triu(true(n_blocks), 1));
mean_r_all   = mean(upper_tri,   'omitnan');
median_r_all = median(upper_tri, 'omitnan');

r_horiz = []; r_vert = []; r_diag = [];
for bidx = 1:n_blocks
    rb = block_rc(bidx,1); cb = block_rc(bidx,2);
    if cb < n_cols_b
        r_horiz(end+1) = safe_corr(cols_f(:,bidx), cols_f(:,(rb-1)*n_cols_b+cb+1)); %#ok
    end
    if rb < n_rows_b
        r_vert(end+1)  = safe_corr(cols_f(:,bidx), cols_f(:,rb*n_cols_b+cb));       %#ok
    end
    if rb < n_rows_b && cb < n_cols_b
        r_diag(end+1)  = safe_corr(cols_f(:,bidx), cols_f(:,rb*n_cols_b+cb+1));     %#ok
    end
end
mean_r_horiz     = mean(r_horiz, 'omitnan');
mean_r_vert      = mean(r_vert,  'omitnan');
mean_r_diag      = mean(r_diag,  'omitnan');
mean_r_neighbour = mean([r_horiz, r_vert, r_diag], 'omitnan');

max_dist  = ceil(sqrt(n_rows_b^2 + n_cols_b^2));
dist_bins = 1:max_dist;
r_by_dist = nan(1, max_dist);
for d = dist_bins
    mask_d = false(n_blocks);
    for bi = 1:n_blocks
        for bj = bi+1:n_blocks
            dr = abs(block_rc(bi,1)-block_rc(bj,1));
            dc = abs(block_rc(bi,2)-block_rc(bj,2));
            if round(sqrt(dr^2+dc^2))==d, mask_d(bi,bj)=true; end
        end
    end
    vals = R_within(mask_d);
    if ~isempty(vals), r_by_dist(d) = mean(vals,'omitnan'); end
end

% 9. Build mask_stack
mask_stack = false(img_h, img_w, n_patterns_target);
for p = 1:n_patterns_target
    frame = false(img_h, img_w);
    for b = find(H_exp(p,:)==1)
        frame(block_map == b) = true;
    end
    mask_stack(:,:,p) = frame;
end

% 10. Summary (skip for shifted grid — it prints from main loop)
if sy == 0 && sx == 0
    comp = n_patterns_target / had_n;
    fprintf('--- %d px: %d x %d = %d blocks, order %d, %d patterns (%.0f%%, %.1fx) ---\n', ...
            block_size, n_rows_b, n_cols_b, n_blocks, had_n, n_patterns_target, 100*comp, 1/comp);
    fprintf('  Corr all pairs : mean r = %+.3f  median r = %+.3f\n', mean_r_all, median_r_all);
    fprintf('  Corr neighbours: mean r = %+.3f  (H=%+.3f  V=%+.3f  D=%+.3f)\n', ...
            mean_r_neighbour, mean_r_horiz, mean_r_vert, mean_r_diag);
end

% 11. Package
fine_info.block_size        = block_size;
fine_info.n_blocks          = n_blocks;
fine_info.n_blocks_padded   = had_n;
fine_info.n_patterns        = n_patterns_target;
fine_info.n_patterns_full   = had_n;
fine_info.compression_ratio = n_patterns_target / had_n;
fine_info.block_map         = block_map;
fine_info.block_edges       = block_edges;
fine_info.col_assignment    = col_assignment;
fine_info.row_selection     = row_selection;
fine_info.sequency          = sequency;
fine_info.H_exp             = H_exp;
fine_info.H_pinv            = H_pinv;

corr_results.R_within         = R_within;
corr_results.mean_r_all       = mean_r_all;
corr_results.median_r_all     = median_r_all;
corr_results.mean_r_neighbour = mean_r_neighbour;
corr_results.mean_r_horiz     = mean_r_horiz;
corr_results.mean_r_vert      = mean_r_vert;
corr_results.mean_r_diag      = mean_r_diag;
corr_results.r_horiz          = r_horiz;
corr_results.r_vert           = r_vert;
corr_results.r_diag           = r_diag;
corr_results.r_by_dist        = r_by_dist;
corr_results.dist_bins        = dist_bins;
corr_results.cross_scale      = {};

end % ── build_one_scale ────────────────────────────────────────────────────────


% =============================================================================
%  LOCAL: compute_overlap
%  Returns O(n_shift_blocks, n_orig_blocks): fraction of each shifted block's
%  area that overlaps with each original block.
%  O is used to express the shifted acquisition in the original block basis:
%      H_eff_shift = H_exp_shift * O   (n_patterns x n_orig_blocks)
% =============================================================================
function O = compute_overlap(si_orig, si_shift, img_dims)

n_orig  = si_orig.n_blocks;
n_shift = si_shift.n_blocks;
O = zeros(n_shift, n_orig);

for bs_idx = 1:n_shift
    r1s = si_shift.block_edges(bs_idx,1);
    r2s = si_shift.block_edges(bs_idx,2);
    c1s = si_shift.block_edges(bs_idx,3);
    c2s = si_shift.block_edges(bs_idx,4);
    area_s = (r2s - r1s + 1) * (c2s - c1s + 1);
    if area_s == 0, continue; end

    for bo_idx = 1:n_orig
        r1o = si_orig.block_edges(bo_idx,1);
        r2o = si_orig.block_edges(bo_idx,2);
        c1o = si_orig.block_edges(bo_idx,3);
        c2o = si_orig.block_edges(bo_idx,4);
        ov_r = max(0, min(r2s,r2o) - max(r1s,r1o) + 1);
        ov_c = max(0, min(c2s,c2o) - max(c1s,c1o) + 1);
        O(bs_idx, bo_idx) = (ov_r * ov_c) / area_s;
    end
end

end % ── compute_overlap ────────────────────────────────────────────────────────


% =============================================================================
%  LOCAL: safe_corr
% =============================================================================
function r = safe_corr(a, b)
if var(a) == 0 || var(b) == 0
    r = NaN;
else
    rv = corrcoef(a, b);
    r  = rv(1,2);
end
end