function [mask_stack, fine_info, corr_results] = hadamard_fine_scale_optimised(img_dims, block_size, n_patterns_target, prev_fine_info)
% hadamard_fine_scale_optimised
%
% Generates a compressed subset of Hadamard illumination patterns for a
% single spatial scale, designed so that spatially nearby blocks have
% maximally anti-correlated ON/OFF schedules across patterns.
%
% This replaces the fine-scale section of hadamard_multiscale when you want
% to minimise the number of patterns while preserving reconstruction quality.
%
% KEY IDEAS
% ─────────────────────────────────────────────────────────────────────────
% 1. COLUMN ASSIGNMENT via bit-reversal (Walsh) ordering:
%    Block indices are bit-reversed before being mapped to Hadamard columns.
%    In Walsh-Hadamard order, spatially adjacent blocks get columns whose
%    bit patterns differ in every position — so in any given pattern row,
%    neighbours tend to be in opposite ON/OFF states.
%
% 2. ROW SELECTION — high spatial frequency first:
%    Rows of the Hadamard matrix vary in how rapidly they switch ON/OFF
%    across space.  Rows with more sign changes (high "sequency") are more
%    decorrelating for spatially nearby blocks.  We sort rows by sequency
%    and take the top n_patterns_target, ensuring each selected pattern
%    contributes maximally independent information.
%
% 3. STOPPING CRITERION (compressed sensing):
%    To reconstruct a k-sparse signal from N blocks you need O(k·log(N/k))
%    patterns.  At the fine scale k ≈ 1 (target ≈ one block), giving the
%    default: n_patterns_target = 4 * ceil(log2(N_blocks)).
%    Pass n_patterns_target explicitly to override.
%
% USAGE
%   % Default — auto stopping criterion
%   [mask_stack, fine_info] = hadamard_fine_scale_optimised(img_dims, block_size)
%
%   % Explicit pattern count
%   [mask_stack, fine_info] = hadamard_fine_scale_optimised(img_dims, block_size, 32)
%
% INPUTS
%   img_dims          – [height, width] in pixels, e.g. [160, 800]
%   block_size        – size of one block in pixels (should equal your target size)
%   n_patterns_target – (optional) number of patterns to acquire.
%                       Default: 4 * ceil(log2(N_blocks))
%
% OUTPUTS
%   mask_stack  – H × W × n_patterns logical  —  drop-in for protocol:
%                     masks{1} = num2cell(mask_stack, [1 2]);
%                     controlSignals{1}.NumberOfMasks = size(mask_stack, 3);
%   fine_info   – struct with fields:
%       .block_size          – block size in px
%       .n_blocks            – number of blocks tiling the FOV
%       .n_blocks_padded     – Hadamard order used (next power of 2 > n_blocks)
%       .n_patterns          – number of patterns actually generated
%       .n_patterns_full     – full Hadamard set size (for reference)
%       .compression_ratio   – n_patterns / n_patterns_full
%       .block_map           – H × W uint8, value = block index
%       .col_assignment      – n_blocks × 1, which Hadamard column each block got
%       .row_selection       – n_patterns × 1, which Hadamard rows were selected
%       .sequency            – n_patterns_full × 1, sequency of each row (sign changes)
%       .H_pinv              – n_blocks × n_patterns reconstruction matrix
%       .mean_neighbour_anticorr – mean anti-correlation between adjacent block pairs

img_h = img_dims(1);
img_w = img_dims(2);

% ── 1.  Tile FOV into blocks ──────────────────────────────────────────────────
row_edges = [1 : block_size : img_h, img_h + 1];
col_edges = [1 : block_size : img_w, img_w + 1];
n_rows_b  = numel(row_edges) - 1;
n_cols_b  = numel(col_edges) - 1;
n_blocks  = n_rows_b * n_cols_b;

block_map = zeros(img_h, img_w, 'uint8');
block_rc  = zeros(n_blocks, 2);    % [row, col] grid coords for each block
for r = 1:n_rows_b
    for c = 1:n_cols_b
        bidx = (r-1)*n_cols_b + c;
        block_map(row_edges(r):row_edges(r+1)-1, col_edges(c):col_edges(c+1)-1) = bidx;
        block_rc(bidx, :) = [r, c];
    end
end

% ── 2.  Hadamard order ────────────────────────────────────────────────────────
% Skip column 1 (DC / all-ones) → need had_n - 1 >= n_blocks
had_n = 2^ceil(log2(n_blocks + 1));

% ── 3.  Default stopping criterion ───────────────────────────────────────────
if nargin < 3 || isempty(n_patterns_target)
    % Compressed sensing: O(k * log(N/k)), k=1, N=n_blocks
    % Factor of 4 gives comfortable margin in practice
    n_patterns_target = 4 * ceil(log2(n_blocks));
    fprintf('Auto n_patterns_target = %d  (4·log2(%d), CS criterion)\n', ...
            n_patterns_target, n_blocks);
end
n_patterns_target = min(n_patterns_target, had_n);  % can't exceed full set

% ── 4.  Build Hadamard matrix ─────────────────────────────────────────────────
H    = hadamard(had_n);             % had_n × had_n, entries ±1
Hbin = uint8((H + 1) / 2);         % binarise to 0/1

% ── 5.  Bit-reversal column assignment ───────────────────────────────────────
% Map each block's spatial (row,col) index to a Hadamard column using
% bit-reversal so that spatially adjacent blocks get maximally different
% bit patterns → anti-correlated illumination schedules.
%
% Strategy:
%   a. Interleave row and column grid indices into a single Morton (Z-order)
%      code — this preserves 2D spatial locality.
%   b. Bit-reverse the Morton code to get the Walsh-ordered column index.
%   c. Assign columns 2..had_n (skip column 1, the DC term).

n_bits = ceil(log2(had_n));         % bits needed to address had_n columns

% Morton code: interleave bits of (r-1) and (c-1)
morton = zeros(n_blocks, 1, 'uint32');
for bidx = 1:n_blocks
    r_idx = block_rc(bidx, 1) - 1;     % 0-indexed
    c_idx = block_rc(bidx, 2) - 1;
    code  = uint32(0);
    for bit = 0 : ceil(n_bits/2) - 1
        code = bitor(code, bitor( ...
            bitshift(uint32(bitand(r_idx, 2^bit)), bit),   ...   % row bits → odd positions
            bitshift(uint32(bitand(c_idx, 2^bit)), bit+1) ));    % col bits → even positions
    end
    morton(bidx) = code;
end

% Bit-reverse each Morton code within n_bits
bit_reversed = zeros(n_blocks, 1, 'uint32');
for bidx = 1:n_blocks
    code = morton(bidx);
    rev  = uint32(0);
    for bit = 0:n_bits-1
        rev = bitor(rev, bitshift(uint32(bitand(code, uint32(2^bit))), n_bits-1-2*bit));
    end
    bit_reversed(bidx) = rev;
end

% Map to column indices 2..had_n (avoid column 1 / DC term)
% bit_reversed values are in 0..had_n-1; shift to 2..had_n, wrap if needed
col_assignment = mod(bit_reversed, had_n - 1) + 2;  % guaranteed in 2..had_n

% Resolve any collisions (two blocks mapping to same column) by greedy reassignment
used = false(had_n, 1);
used(1) = true;     % column 1 always reserved (DC)
final_cols = zeros(n_blocks, 1);
[~, order] = sort(col_assignment);
for bidx = order'
    c = col_assignment(bidx);
    if ~used(c)
        final_cols(bidx) = c;
        used(c) = true;
    else
        % Find nearest unused column (wrapping within 2..had_n)
        for delta = 1:had_n-2
            c2 = mod(c - 2 + delta, had_n - 1) + 2;
            if ~used(c2)
                final_cols(bidx) = c2;
                used(c2) = true;
                break
            end
        end
    end
end
col_assignment = final_cols;

% ── 6.  Row selection — high sequency first ──────────────────────────────────
% Sequency = number of sign changes along a row of H (±1 version).
% High-sequency rows alternate ON/OFF rapidly across blocks → maximally
% decorrelating for spatially nearby blocks.
H_pm1    = H(:, col_assignment);    % had_n × n_blocks, reordered to our block assignment
sequency = sum(abs(diff(H_pm1, 1, 2)), 2) / 2;   % sign changes per row

% Sort rows by descending sequency; break ties by row index (deterministic)
[~, row_order] = sortrows([-sequency, (1:had_n)']);
row_selection  = row_order(1:n_patterns_target);
row_selection  = sort(row_selection);   % restore temporal order within acquisition

% ── 7.  Build H_exp (selected rows, assigned columns) ────────────────────────
H_exp  = Hbin(row_selection, col_assignment);   % n_patterns × n_blocks
H_pinv = pinv(double(H_exp));                   % n_blocks × n_patterns

% Verify conditioning
check_err = max(abs(H_pinv * double(H_exp) - eye(n_blocks)), [], 'all');
fprintf('Pseudo-inverse check: max|H_pinv*H_exp - I| = %.2e\n', check_err);

% ── 8.  CORRELATION DIAGNOSTICS ON ILLUMINATION SCHEDULES ────────────────────
% All correlations are Pearson r on the columns of H_exp (0/1 per pattern).
% This is purely a property of the mask design — no fluorescence data needed.
cols_f = double(H_exp);     % n_patterns × n_blocks

% ── 8a.  Full within-scale correlation matrix ─────────────────────────────────
R_within = corrcoef(cols_f);        % n_blocks × n_blocks
upper_tri = R_within(triu(true(n_blocks), 1));
mean_r_all     = mean(upper_tri);
median_r_all   = median(upper_tri);

% ── 8b.  Adjacent-neighbour correlations ──────────────────────────────────────
% Separate horizontal, vertical, and diagonal neighbours
r_horiz = []; r_vert = []; r_diag = [];
for bidx = 1:n_blocks
    rb = block_rc(bidx,1);  cb = block_rc(bidx,2);
    % horizontal neighbour
    if cb < n_cols_b
        nbr = (rb-1)*n_cols_b + cb+1;
        rv  = corrcoef(cols_f(:,bidx), cols_f(:,nbr));
        r_horiz(end+1) = rv(1,2); %#ok
    end
    % vertical neighbour
    if rb < n_rows_b
        nbr = rb*n_cols_b + cb;
        rv  = corrcoef(cols_f(:,bidx), cols_f(:,nbr));
        r_vert(end+1) = rv(1,2); %#ok
    end
    % diagonal neighbour
    if rb < n_rows_b && cb < n_cols_b
        nbr = rb*n_cols_b + cb+1;
        rv  = corrcoef(cols_f(:,bidx), cols_f(:,nbr));
        r_diag(end+1) = rv(1,2); %#ok
    end
end
mean_r_horiz = mean(r_horiz);
mean_r_vert  = mean(r_vert);
mean_r_diag  = mean(r_diag);
mean_r_neighbour = mean([r_horiz, r_vert, r_diag]);

% ── 8c.  Distance-binned correlations ─────────────────────────────────────────
% Average r as a function of block-distance — shows how quickly decorrelation
% falls off with spatial separation.
max_dist  = ceil(sqrt(n_rows_b^2 + n_cols_b^2));
dist_bins = 1:max_dist;
r_by_dist = nan(1, max_dist);
for d = dist_bins
    mask_d = false(n_blocks);
    for bi = 1:n_blocks
        for bj = bi+1:n_blocks
            dr = abs(block_rc(bi,1) - block_rc(bj,1));
            dc = abs(block_rc(bi,2) - block_rc(bj,2));
            if round(sqrt(dr^2+dc^2)) == d
                mask_d(bi,bj) = true;
            end
        end
    end
    vals = R_within(mask_d);
    if ~isempty(vals), r_by_dist(d) = mean(vals); end
end

% ── 8d.  Cross-scale correlation (vs prev_fine_info) ─────────────────────────
% If a previous scale is provided, measure how correlated each block's
% illumination schedule at this scale is with the overlapping blocks at
% the coarser scale.  Overlap is determined by shared pixels in block_map.
cross_scale = [];
if nargin >= 4 && ~isempty(prev_fine_info)
    map_prev    = prev_fine_info.block_map;     % H × W, coarser scale
    cols_prev   = double(prev_fine_info.H_exp); % n_pat_prev × n_blocks_prev

    % For each fine block, find which coarse block(s) overlap most
    r_cross     = nan(n_blocks, 1);
    for bidx = 1:n_blocks
        px_mask    = (block_map == bidx);
        coarse_ids = unique(map_prev(px_mask));
        coarse_ids = coarse_ids(coarse_ids > 0);
        if isempty(coarse_ids), continue; end

        % Take the most-overlapping coarse block
        overlap = arrayfun(@(c) sum(map_prev(px_mask) == c), coarse_ids);
        [~, best] = max(overlap);
        bc = coarse_ids(best);

        % Schedules are different lengths — correlate over whichever
        % is shorter, using the first min(n,m) patterns
        sc_fine   = cols_f(:, bidx);
        sc_coarse = cols_prev(:, bc);
        n_common  = min(numel(sc_fine), numel(sc_coarse));
        rv = corrcoef(sc_fine(1:n_common), sc_coarse(1:n_common));
        r_cross(bidx) = rv(1,2);
    end
    cross_scale.r_per_block   = r_cross;
    cross_scale.mean_r        = mean(r_cross, 'omitnan');
    cross_scale.prev_block_size = prev_fine_info.block_size;
    fprintf('Cross-scale r (%d px → %d px): mean = %.3f  (target: near 0 or negative)\n', ...
            prev_fine_info.block_size, block_size, cross_scale.mean_r);
end

% ── 9.  Build mask_stack ──────────────────────────────────────────────────────
mask_stack = false(img_h, img_w, n_patterns_target);
for p = 1:n_patterns_target
    frame     = false(img_h, img_w);
    on_blocks = find(H_exp(p,:) == 1);
    for b = on_blocks
        frame(block_map == b) = true;
    end
    mask_stack(:,:,p) = frame;
end

% ── 10.  Summary ──────────────────────────────────────────────────────────────
comp = n_patterns_target / had_n;
fprintf('\n--- hadamard_fine_scale_optimised: %d px blocks ---\n', block_size);
fprintf('Grid             : %d × %d = %d blocks\n',   n_rows_b, n_cols_b, n_blocks);
fprintf('Hadamard order   : %d  →  using %d patterns (%.0f%%, %.1fx compression)\n', ...
        had_n, n_patterns_target, 100*comp, 1/comp);
fprintf('Mask correlations (illumination schedules):\n');
fprintf('  All pairs      : mean r = %+.3f  median r = %+.3f\n', mean_r_all, median_r_all);
fprintf('  Neighbours     : mean r = %+.3f  (H=%+.3f  V=%+.3f  D=%+.3f)\n', ...
        mean_r_neighbour, mean_r_horiz, mean_r_vert, mean_r_diag);

% ── 11.  Package outputs ──────────────────────────────────────────────────────
fine_info.block_size          = block_size;
fine_info.n_blocks            = n_blocks;
fine_info.n_blocks_padded     = had_n;
fine_info.n_patterns          = n_patterns_target;
fine_info.n_patterns_full     = had_n;
fine_info.compression_ratio   = comp;
fine_info.block_map           = block_map;
fine_info.col_assignment      = col_assignment;
fine_info.row_selection       = row_selection;
fine_info.sequency            = sequency;
fine_info.H_exp               = H_exp;      % stored so next scale can do cross-scale corr
fine_info.H_pinv              = H_pinv;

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
corr_results.r_by_dist        = r_by_dist;   % mean r as fn of block separation
corr_results.dist_bins        = dist_bins;
corr_results.cross_scale      = cross_scale; % empty [] if no prev_fine_info provided

end