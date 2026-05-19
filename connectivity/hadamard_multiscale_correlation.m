function corr_results = hadamard_multiscale_correlation(F_patterns, scale_info)
% hadamard_multiscale_correlation
%
% Given the raw per-pattern fluorescence traces and the scale_info struct
% from hadamard_multiscale, this function:
%
%   1. Reconstructs per-block traces at every scale  (H_pinv * F_patterns)
%   2. Computes within-scale Pearson correlation matrices between all block pairs
%   3. Computes scale-to-scale correlations two ways:
%        a. Parent→children : correlates each coarse block trace with the
%           mean trace of its constituent fine-scale blocks
%        b. Matrix similarity : Mantel-style Pearson r between the upper
%           triangles of adjacent-scale correlation matrices (how similar
%           is the correlation structure across scales?)
%
% INPUTS
%   F_patterns  – N_TOTAL_PATTERNS × T matrix of fluorescence
%                 (one row per illumination pattern, one column per timepoint)
%   scale_info  – struct array returned by hadamard_multiscale
%
% OUTPUTS
%   corr_results – struct with fields:
%     .F_blocks{s}          – N_blocks(s) × T reconstructed traces at scale s
%     .within{s}.R          – N_blocks × N_blocks Pearson corr matrix at scale s
%     .within{s}.mean_r     – mean of upper triangle (scalar summary)
%     .parent_child{s}      – struct for scale s → s+1 comparison:
%         .coarse_block_idx – which coarse block each comparison refers to
%         .r                – Pearson r between coarse trace and mean of children
%         .mean_r           – mean across all coarse blocks at this scale pair
%     .matrix_similarity(s) – Pearson r between upper triangles of corr matrices
%                             at scale s and scale s+1  (n_scales-1 values)

n_scales = numel(scale_info);

% ── 1.  Reconstruct per-block traces at each scale ───────────────────────────
F_blocks = cell(1, n_scales);
for s = 1:n_scales
    pr      = scale_info(s).pattern_range;          % [first, last] into F_patterns
    F_s     = F_patterns(:,:, pr(1):pr(2));           % n_patterns × T for this scale
    F_blocks{s} = scale_info(s).H_pinv * double(F_s); % n_blocks × T
end

% ── 2.  Within-scale Pearson correlation matrices ────────────────────────────
within = struct('R', cell(1,n_scales), 'mean_r', cell(1,n_scales));
for s = 1:n_scales
    R = corrcoef(F_blocks{s}');     % corrcoef wants observations × variables
                                    % so transpose: T × n_blocks
    within(s).R      = R;
    upper            = R(triu(true(size(R)), 1));   % strict upper triangle
    within(s).mean_r = mean(upper);
    fprintf('Scale %d (%d px): mean within-scale r = %.3f\n', ...
            s, scale_info(s).block_size, within(s).mean_r);
end

% ── 3a.  Parent→children correlation ─────────────────────────────────────────
% For each coarse block at scale s, find which fine blocks at scale s+1
% overlap with it spatially (using the two block_maps), then correlate the
% coarse trace with the mean of those children's traces.
parent_child = struct('coarse_block_idx', cell(1, n_scales-1), ...
                      'r',                cell(1, n_scales-1), ...
                      'mean_r',           cell(1, n_scales-1));

for s = 1:n_scales-1
    map_coarse = scale_info(s).block_map;       % H × W, values 1..n_blocks_coarse
    map_fine   = scale_info(s+1).block_map;     % H × W, values 1..n_blocks_fine
    n_coarse   = scale_info(s).n_blocks;

    coarse_idx = zeros(n_coarse, 1);
    r_vals     = nan(n_coarse, 1);

    for bc = 1:n_coarse
        % pixels belonging to this coarse block
        px_mask     = (map_coarse == bc);

        % which fine blocks overlap with those pixels?
        fine_ids    = unique(map_fine(px_mask));
        fine_ids    = fine_ids(fine_ids > 0);

        if numel(fine_ids) < 2
            % only one child — correlation is trivially 1, skip
            r_vals(bc)     = NaN;
            coarse_idx(bc) = bc;
            continue
        end

        % mean trace of all children
        children_mean = mean(F_blocks{s+1}(fine_ids, :), 1);  % 1 × T

        % Pearson r between coarse block trace and mean-of-children trace
        coarse_trace  = F_blocks{s}(bc, :);                   % 1 × T
        r_mat         = corrcoef(coarse_trace', children_mean');
        r_vals(bc)    = r_mat(1,2);
        coarse_idx(bc)= bc;
    end

    parent_child(s).coarse_block_idx = coarse_idx;
    parent_child(s).r                = r_vals;
    parent_child(s).mean_r           = mean(r_vals, 'omitnan');
    fprintf('Scale %d→%d (%d px → %d px): mean parent-child r = %.3f\n', ...
            s, s+1, scale_info(s).block_size, scale_info(s+1).block_size, ...
            parent_child(s).mean_r);
end

% ── 3b.  Matrix similarity between adjacent scales ───────────────────────────
% Pearson r between vectorised upper triangles of within-scale corr matrices.
% Matrices are different sizes so we can't compare directly — instead we
% compare at the resolution of the coarser scale by averaging fine-block
% correlations within each coarse-block pair.
matrix_similarity = nan(1, n_scales-1);

for s = 1:n_scales-1
    map_coarse = scale_info(s).block_map;
    map_fine   = scale_info(s+1).block_map;
    n_coarse   = scale_info(s).n_blocks;
    R_coarse   = within(s).R;                   % n_coarse × n_coarse

    % Build a coarse-resolution summary of the fine correlation matrix:
    % R_fine_coarsened(i,j) = mean corr between children of block i and children of j
    R_fine_coarsened = nan(n_coarse, n_coarse);
    for bi = 1:n_coarse
        fine_i = unique(map_fine(map_coarse == bi));
        fine_i = fine_i(fine_i > 0);
        for bj = 1:n_coarse
            fine_j = unique(map_fine(map_coarse == bj));
            fine_j = fine_j(fine_j > 0);
            sub    = within(s+1).R(fine_i, fine_j);
            R_fine_coarsened(bi, bj) = mean(sub(:));
        end
    end

    % Pearson r between upper triangles
    mask      = triu(true(n_coarse), 1);
    v_coarse  = R_coarse(mask);
    v_fine    = R_fine_coarsened(mask);
    valid     = ~isnan(v_coarse) & ~isnan(v_fine);
    r_mat     = corrcoef(v_coarse(valid), v_fine(valid));
    matrix_similarity(s) = r_mat(1,2);
    fprintf('Matrix similarity scale %d→%d: r = %.3f\n', s, s+1, matrix_similarity(s));
end

% ── 4.  Package results ───────────────────────────────────────────────────────
corr_results.F_blocks          = F_blocks;
corr_results.within            = within;
corr_results.parent_child      = parent_child;
corr_results.matrix_similarity = matrix_similarity;
corr_results.scale_info        = scale_info;

end