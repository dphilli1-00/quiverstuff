function [mask_stack, scale_info] = hadamard_multiscale(img_dims, block_size_coarse, block_size_fine, RNG_SEED)
% hadamard_multiscale  –  Full Hadamard illumination at multiple spatial scales.
%
% Runs a complete Hadamard experiment at each block size, from coarse to fine,
% stepping by powers of 2.  The mask_stack concatenates all scales in order:
%
%   [ Hadamard patterns at block_size_coarse ]
%   [ Hadamard patterns at block_size_coarse/2 ]
%   [ Hadamard patterns at block_size_coarse/4 ]
%   ...
%   [ Hadamard patterns at block_size_fine ]
%
% At each scale:
%   - The FOV is tiled with blocks of the current size (partial edge blocks
%     are included but clipped to the image boundary)
%   - A full N_BLOCKS × N_BLOCKS Hadamard matrix is generated (padded to the
%     next power of 2 if needed)
%   - Each pixel is ON in exactly 50% of patterns → full √N SNR gain
%   - Reconstruction per scale: F_blocks = H_pinv * F_patterns
%
% USAGE
%   [mask_stack, scale_info] = hadamard_multiscale(img_dims, block_size_coarse, block_size_fine, RNG_SEED)
%
% INPUTS
%   img_dims          – [height, width] in pixels, e.g. [160, 800]
%   block_size_coarse – largest block size in pixels, e.g. 80
%   block_size_fine   – smallest block size in pixels, e.g. 10
%                       Must satisfy: block_size_coarse / block_size_fine = power of 2
%   RNG_SEED          – integer seed for reproducibility
%
% OUTPUTS
%   mask_stack  – H × W × N_TOTAL_PATTERNS logical — drop-in for protocol:
%                     masks{1} = num2cell(mask_stack, [1 2]);
%                     controlSignals{1}.NumberOfMasks = size(mask_stack, 3);
%   scale_info  – struct array (one entry per scale) with fields:
%                     .block_size    – block size in pixels at this scale
%                     .n_blocks      – actual number of blocks tiling the FOV
%                     .n_patterns    – number of Hadamard patterns at this scale
%                     .pattern_range – [first_idx, last_idx] into mask_stack
%                     .block_map     – H × W uint8, value = block index (1..n_blocks)
%                     .H_pinv        – n_blocks × n_patterns reconstruction matrix
%                                      F_blocks = H_pinv * F_patterns
%
% PROTOCOL REPLACEMENT
%   img_dims = movie.size(1:2);
%   [mask_stack, scale_info] = hadamard_multiscale(img_dims, 80, 10, 42);
%   controlSignals{1}.NumberOfMasks = size(mask_stack, 3);
%   masks{1} = num2cell(mask_stack, [1 2]);

img_h = img_dims(1);
img_w = img_dims(2);

% ── 1.  Validate inputs and enumerate scales ──────────────────────────────────
assert(block_size_coarse >= block_size_fine, ...
    'block_size_coarse must be >= block_size_fine');
ratio = block_size_coarse / block_size_fine;
assert(abs(log2(ratio) - round(log2(ratio))) < 1e-9, ...
    'block_size_coarse / block_size_fine must be a power of 2');

n_scales    = log2(ratio) + 1;              % number of scales including both endpoints
block_sizes = block_size_coarse ./ (2.^(0:n_scales-1));   % e.g. [80 40 20 10]

fprintf('img_dims : %d × %d px\n', img_h, img_w);
fprintf('Scales   : %s px\n', num2str(block_sizes, '%d  '));
fprintf('%-10s  %-10s  %-10s  %-10s\n', 'BlockSize', 'N_Blocks', 'Hadamard_N', 'Patterns');
fprintf('%s\n', repmat('-', 1, 45));

% ── 2.  Pre-flight: count total patterns so we can preallocate ────────────────
total_patterns = 0;
for s = 1:n_scales
    bs       = block_sizes(s);
    n_rows_s = ceil(img_h / bs);
    n_cols_s = ceil(img_w / bs);
    n_blocks = n_rows_s * n_cols_s;
    had_n    = 2^ceil(log2(n_blocks + 1));  % +1 to skip DC column 1
    total_patterns = total_patterns + had_n;
end

% ── 3.  Build mask_stack scale by scale ──────────────────────────────────────
mask_stack = false(img_h, img_w, total_patterns);
scale_info = struct('block_size',    cell(1, n_scales), ...
                    'n_blocks',      cell(1, n_scales), ...
                    'n_patterns',    cell(1, n_scales), ...
                    'pattern_range', cell(1, n_scales), ...
                    'block_map',     cell(1, n_scales), ...
                    'H_pinv',        cell(1, n_scales));

pattern_offset = 0;

for s = 1:n_scales
    bs = block_sizes(s);

    % ── 3a.  Tile FOV into blocks of size bs × bs ─────────────────────────────
    % Use edges so partial blocks at the right/bottom edge are included
    row_edges = [1 : bs : img_h, img_h + 1];   % start of each row-band + sentinel
    col_edges = [1 : bs : img_w, img_w + 1];
    n_rows_s  = numel(row_edges) - 1;
    n_cols_s  = numel(col_edges) - 1;
    n_blocks  = n_rows_s * n_cols_s;

    % Build block_map: each pixel gets the index of its block (row-major)
    block_map = zeros(img_h, img_w, 'uint8');
    for r = 1:n_rows_s
        for c = 1:n_cols_s
            bidx  = (r - 1) * n_cols_s + c;
            r1 = row_edges(r);   r2 = row_edges(r+1) - 1;
            c1 = col_edges(c);   c2 = col_edges(c+1) - 1;
            block_map(r1:r2, c1:c2) = bidx;
        end
    end

    % ── 3b.  Hadamard matrix for this scale ───────────────────────────────────
    % Column 1 of H is always all-ones (DC term) — col sum = had_n, not had_n/2.
    % We sample only from columns 2..had_n (the had_n-1 balanced columns).
    % Require had_n - 1 >= n_blocks, i.e. had_n > n_blocks, so bump up if needed.
    had_n = 2^ceil(log2(n_blocks + 1));     % ensures had_n - 1 >= n_blocks
    H     = hadamard(had_n);
    Hbin  = uint8((H + 1) / 2);            % binarise to 0/1

    % Random permutation of balanced columns (2..had_n), then take n_blocks of them
    rng(RNG_SEED + s);                      % different seed per scale
    col_perm    = randperm(had_n - 1) + 1;  % indices into cols 2..had_n
    col_indices = sort(col_perm(1:n_blocks));
    H_exp       = Hbin(:, col_indices);     % had_n × n_blocks

    % Verify 50% ON per block (column sums)
    expected_col_sum = had_n / 2;
    assert(all(sum(H_exp, 1) == expected_col_sum), ...
        'Col sum error at scale %d', s);

    % Reconstruction matrix
    H_pinv = pinv(double(H_exp));           % n_blocks × had_n

    % ── 3c.  Write had_n patterns into mask_stack ─────────────────────────────
    for p = 1:had_n
        frame      = false(img_h, img_w);
        on_blocks  = find(H_exp(p, :) == 1);
        for b = on_blocks
            frame(block_map == b) = true;
        end
        mask_stack(:, :, pattern_offset + p) = frame;
    end

    % ── 3d.  Record scale metadata ────────────────────────────────────────────
    scale_info(s).block_size    = bs;
    scale_info(s).n_blocks      = n_blocks;
    scale_info(s).n_patterns    = had_n;
    scale_info(s).pattern_range = [pattern_offset + 1, pattern_offset + had_n];
    scale_info(s).block_map     = block_map;
    scale_info(s).H_pinv        = H_pinv;

    fprintf('%-10d  %-10d  %-10d  %-10d\n', bs, n_blocks, had_n, had_n);
    pattern_offset = pattern_offset + had_n;
end

fprintf('%s\n', repmat('-', 1, 45));
fprintf('%-10s  %-10s  %-10s  %-10d\n', '', '', 'TOTAL', total_patterns);
fprintf('\nmask_stack : %d × %d × %d  (H × W × patterns)\n', ...
    img_h, img_w, total_patterns);

% ── 4.  Per-pixel illumination count (sanity check) ───────────────────────────
illumination_counts = sum(mask_stack, 3);
fprintf('Illuminations per pixel : min=%d  max=%d  mean=%.1f\n', ...
    min(illumination_counts(:)), max(illumination_counts(:)), mean(illumination_counts(:)));
% Expected: each scale contributes had_n/2 illuminations → total = sum(had_n/2 for all scales)

end