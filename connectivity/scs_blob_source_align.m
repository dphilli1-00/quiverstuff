% ── Load paired .mat and .savefast from the same FOV folder ──────────────
FOV_PATH = 'V:\QNP\2026_QNP\2026-04-13_JenniferGrooms_FireflyOne\PlateNumber_1\FOV_0001'; % Volatile Data

% ── Load savefast ─────────────────────────────────────────────────────────
sf_files = dir(fullfile(FOV_PATH, '*g.savefast'));
if isempty(sf_files)
    error('No savefast file found in %s', FOV_PATH);
end
if length(sf_files) > 1
    [~, idx] = max([sf_files.bytes]);
    sf_files = sf_files(idx);
    fprintf('Multiple savefast files found — using largest: %s\n', sf_files(1).name);
end
sf_path   = fullfile(FOV_PATH, sf_files(1).name);
data_fast = LoadFast(sf_path);
fprintf('Loaded savefast: %s\n  Sources: %d   Samples: %d\n', ...
    sf_files(1).name, ...
    length(data_fast.analysis.sources), ...
    length(data_fast.analysis.sources(1).trace));

% ── Load .mat ─────────────────────────────────────────────────────────────
% Select the blobtraces .mat specifically
mat_files   = dir(fullfile(FOV_PATH, '*.mat'));
blob_mat    = mat_files(~cellfun(@isempty, regexp({mat_files.name}, '\.qsm\.blobtraces\.mat$')));
sources_mat = mat_files(~cellfun(@isempty, regexp({mat_files.name}, '_sources\.mat$')));

if isempty(blob_mat)
    error('No blobtraces .mat file found in %s', FOV_PATH);
end
data_mat = load(fullfile(FOV_PATH, blob_mat(1).name));
fprintf('Loaded blobtraces: %s\n  Blobs: %d\n', ...
    blob_mat(1).name, length(fieldnames(data_mat.blobData)));

% ── Also load sources.mat — may contain neuron-to-blob mapping ────────────
if ~isempty(sources_mat)
    data_sources = load(fullfile(FOV_PATH, sources_mat(1).name));
    fprintf('Loaded sources:    %s\n', sources_mat(1).name);
    disp(fieldnames(data_sources))
end

%% ── Sanity check ──────────────────────────────────────────────────────────
n_sources = length(data_fast.analysis.sources);
n_blobs   = length(fieldnames(data_mat.blobData));
n_samples = length(data_fast.analysis.sources(1).trace);
fprintf('\nSummary:\n');
fprintf('  Sources (neurons) : %d\n', n_sources);
fprintf('  Blobs             : %d\n', n_blobs);
fprintf('  Trace length      : %d samples (%.1f sec)\n', n_samples, n_samples/500);
fprintf('  .mat frames       : %d samples (%.1f sec)\n', ...
    data_mat.metadata.numFramesTotal, data_mat.metadata.numFramesTotal/500);

% labeledBlobs is 160x800 — flatten to 128000x1 to match pixel indices
labeled_flat = double(data_mat.masks.labeledBlobs(:));  % 128000x1

% for each source neuron, find which blob it overlaps with most
n_sources = size(data_sources.sources(1).trace, 2);
source_to_blob = zeros(n_sources, 1);  % 0 = no blob assigned

for s = 1:n_sources
    % get pixel weights for this source
    weights = data_sources.sources(1).pixelWeights(:, s);
    
    % find pixels with non-zero weight
    active_pixels = find(weights > 0);
    if isempty(active_pixels); continue; end
    
    % get blob labels at those pixels
    blob_labels = labeled_flat(active_pixels);
    blob_labels = blob_labels(blob_labels > 0);  % exclude background (0)
    if isempty(blob_labels); continue; end
    
    % assign to most common blob label
    source_to_blob(s) = mode(blob_labels);
end

% summary
assigned = sum(source_to_blob > 0);
fprintf('Sources assigned to a blob: %d / %d\n', assigned, n_sources);
fprintf('Unique blobs represented: %d\n', numel(unique(source_to_blob(source_to_blob > 0))));

% show mapping
for s = 1:min(10, n_sources)
    fprintf('  source %d → blob %d\n', s, source_to_blob(s));
end

%%
% check maskID across blobs — this might be the blob's integer ID
% that directly corresponds to labeledBlobs pixel values
% check maskID and centroids across blobs
blob_names = fieldnames(data_mat.blobData);
fprintf('blob → maskID → centroid:\n')
for i = 1:length(blob_names)
    bn = blob_names{i};
    trial_names = fieldnames(data_mat.blobData.(bn).trials);
    maskID = data_mat.blobData.(bn).trials.(trial_names{1}).maskID;
    crow = data_mat.blobData.(bn).centroidRow;
    ccol = data_mat.blobData.(bn).centroidCol;
   %fprintf('  %s → maskID=%d  centroid=(%.1f, %.1f)\n', bn, maskID, crow, ccol);
end

% check unique values in labeledBlobs
unique_labels = unique(data_mat.masks.labeledBlobs(:));
fprintf('\nlabeledBlobs unique values: min=%d  max=%d  n=%d\n', ...
    min(unique_labels), max(unique_labels), length(unique_labels))

% check if blobData has centroid fields that match source centroids
fprintf('\nblob f_1 centroid: row=%.1f  col=%.1f\n', ...
    data_mat.blobData.f_1.centroidRow, ...
    data_mat.blobData.f_1.centroidCol)

% compare to savefast source positions if available
fieldnames(data_fast.analysis.sources(1))

%%
% check blobInfo and ConnectivityProperties for source 1
disp(data_fast.analysis.sources(1).blobInfo)
fieldnames(data_fast.analysis.sources(1).blobInfo)

disp(data_fast.analysis.sources(1).ConnectivityProperties)
fieldnames(data_fast.analysis.sources(1).ConnectivityProperties)

% also check sampleRate -- confirms 500 Hz
fprintf('sampleRate: %d Hz\n', data_fast.analysis.sources(1).sampleRate)
%%
% build source-to-blob mapping using blobInfo row/col
n_sources = length(data_fast.analysis.sources);
source_to_blob = zeros(n_sources, 1);

for s = 1:n_sources
    r = data_fast.analysis.sources(s).blobInfo.row;
    c = data_fast.analysis.sources(s).blobInfo.col;
    if isnan(r) || isnan(c); continue; end
    % labeledBlobs is 160×800 (w×h)
    blob_id = data_mat.masks.labeledBlobs(r, c);
    source_to_blob(s) = double(blob_id);
end

% summary
fprintf('Sources assigned to a blob: %d / %d\n', sum(source_to_blob > 0), n_sources)
fprintf('Unique blobs represented: %d\n', numel(unique(source_to_blob(source_to_blob > 0))))

% check mapping
for s = 1:n_sources
    fprintf('  source %d → blob %d  (row=%d col=%d)\n', s, source_to_blob(s), ...
        data_fast.analysis.sources(s).blobInfo.row, ...
        data_fast.analysis.sources(s).blobInfo.col)
end

%% 
figure;

% ── Panel 1: blobs with IDs labeled at blob centroid ─────────────────────
subplot(2,1,1)
imagesc(data_mat.masks.labeledBlobs)
colormap(gca, lines(91))
axis image
title('Blobs (colored by ID)')
xlabel('col'); ylabel('row')
hold on
blob_names = fieldnames(data_mat.blobData);
for i = 1:length(blob_names)
    % find centroid of each blob from labeledBlobs
    blob_id = i;
    [rows, cols] = find(data_mat.masks.labeledBlobs == blob_id);
    if isempty(rows); continue; end
    cr = mean(rows); cc = mean(cols);
    text(cc, cr, sprintf('%d', blob_id), 'Color', 'white', ...
        'FontSize', 6, 'HorizontalAlignment', 'center')
end
title('Blobs labeled by ID')

% ── Panel 2: source centroids colored by which blob they map to ───────────
subplot(2,1,2)
imagesc(data_mat.masks.labeledBlobs == 0)  % background only
colormap(gca, gray)
axis image
hold on
for s = 1:length(data_fast.analysis.sources)
    r = data_fast.analysis.sources(s).blobInfo.row;
    c = data_fast.analysis.sources(s).blobInfo.col;
    if isnan(r) || isnan(c); continue; end
    blob_id = data_mat.masks.labeledBlobs(r, c);
    if blob_id > 0
        plot(c, r, '.', 'Color', 'red', 'MarkerSize', 10)
        text(c+1, r, sprintf('S%d→B%d', s, blob_id), ...
            'Color', 'red', 'FontSize', 5)
    else
        plot(c, r, 'b.', 'MarkerSize', 10)  % not inside any blob
        text(c+1, r, sprintf('S%d', s), 'Color', 'cyan', 'FontSize', 5)
    end
end
title('Sources: red=assigned to blob, blue=unassigned')
xlabel('col'); ylabel('row')

sgtitle('Blob ID map (left) vs Source-to-Blob assignment (right)')

%%% count sources per blob
blob_names = fieldnames(data_mat.blobData);
n_blobs = length(blob_names);
sources_per_blob = zeros(n_blobs, 1);

for s = 1:length(data_fast.analysis.sources)
    r = data_fast.analysis.sources(s).blobInfo.row;
    c = data_fast.analysis.sources(s).blobInfo.col;
    if isnan(r) || isnan(c); continue; end
    blob_id = data_mat.masks.labeledBlobs(r, c);
    if blob_id > 0
        sources_per_blob(blob_id) = sources_per_blob(blob_id) + 1;
    end
end

% summary
n_zero     = sum(sources_per_blob == 0);
n_one      = sum(sources_per_blob == 1);
n_multiple = sum(sources_per_blob > 1);
fprintf('Blobs with 0 sources : %d\n', n_zero)
fprintf('Blobs with 1 source  : %d\n', n_one)
fprintf('Blobs with >1 sources: %d\n', n_multiple)
fprintf('Max sources in a blob: %d\n', max(sources_per_blob))

% plot
figure;
histogram(sources_per_blob, 'BinEdges', -0.5:max(sources_per_blob)+0.5, ...
    'FaceColor', '#2874a6', 'EdgeColor', 'white')
xlabel('Number of sources per blob')
ylabel('Number of blobs')
title('Sources per blob distribution')
xline(1, '--r', '1 source', 'LabelHorizontalAlignment', 'left')
xticks(0:max(sources_per_blob))

%%
% blob area: 1 source vs >1 sources
idx_one  = blob_source_count == 1;
idx_mult = blob_source_count > 1;

area_one  = blob_area(idx_one);
area_mult = blob_area(idx_mult);

fprintf('1 source  : n=%d  mean=%.1f  median=%.1f\n', ...
    sum(idx_one),  mean(area_one),  median(area_one))
fprintf('>1 sources: n=%d  mean=%.1f  median=%.1f\n', ...
    sum(idx_mult), mean(area_mult), median(area_mult))

% plot
figure;
boxplot([area_one; area_mult], ...
    [ones(sum(idx_one),1); 2*ones(sum(idx_mult),1)], ...
    'Labels', {'1 source', '>1 sources'})
ylabel('Blob area (pixels)')
title('Blob area: 1 source vs >1 sources')

% overlay individual points
hold on
scatter(ones(sum(idx_one),1)  + 0.05*randn(sum(idx_one),1),  area_one,  30, [0.16 0.45 0.65], 'filled', 'MarkerFaceAlpha', 0.5)
scatter(2*ones(sum(idx_mult),1) + 0.05*randn(sum(idx_mult),1), area_mult, 30, [0.91 0.30 0.24], 'filled', 'MarkerFaceAlpha', 0.5)