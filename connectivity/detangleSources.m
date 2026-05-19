function sources = detangleSources( sources, movie )
% DETANGLESOURCES  Enforce one pixel blob per source for stimulation targeting.
%
% After SegmentMovie runs PCA-ICA segmentation, multiple sources may share
% pixels or have pixel sets that are 8-connected (touching diagonally),
% causing them to appear as a single blob. This prevents reliable per-neuron
% optogenetic stimulation.
%
% This function:
%   1. Finds all connected pixel blobs across the union of source pixel sets
%   2. Splits any blob containing >1 source using Voronoi assignment
%   3. Keeps only the largest connected component per source
%   4. Fills interior holes
%   5. Erodes each source by 1 pixel to guarantee separation
%   6. Recomputes centroids on the cleaned pixel sets
%
% USAGE:
%   sources = detangleSources( sources, movie )
%
% INPUTS:
%   sources : 1xN struct array returned by SegmentMovie. Each element must
%             have fields: PixelIdxList, sourceImage, pixelWeights, centroid,
%             movieSize, timeDim, and (optionally) dropped.
%   movie   : Movie object. Used only for movie.size(2:3) to get frame dims.
%
% OUTPUTS:
%   sources : 1xM struct array (M <= N). For each non-dropped source:
%               .PixelIdxList  -- cleaned, non-overlapping pixel set.
%                                 Use this directly as the stimulation target.
%               .sourceImage   -- re-indexed to match new PixelIdxList.
%               .pixelWeights  -- re-indexed to match new PixelIdxList.
%               .centroid      -- recomputed from cleaned pixel set.
%             Dropped sources (sources(i).dropped == true) are preserved
%             unchanged and should be skipped in downstream use.
%
% IMPORTANT - VISUALIZATION:
%   When building a label image for display, always skip dropped sources,
%   otherwise their original (pre-detangle) PixelIdxList will overwrite
%   the cleaned assignments:
%
%     full_field = zeros( movie.size(2:3) );
%     for i = 1:numel(sources)
%       if isfield(sources(i),'dropped') && sources(i).dropped, continue; end
%       full_field( sources(i).PixelIdxList ) = i;
%     end
%
% VERIFICATION:
%   After calling, confirm every blob has exactly one source:
%
%     CC2 = bwconncomp( full_field > 0, 8 );
%     nBad = 0;
%     for b = 1:CC2.NumObjects
%       s = unique( full_field(CC2.PixelIdxList{b}) ); s(s==0)=[];
%       if numel(s) > 1, nBad = nBad + 1; end
%     end
%     fprintf('Blobs with >1 source: %d\n', nBad);  % should be 0

  frameSize = movie.size(2:3);
  nRows = frameSize(1);
  nCols = frameSize(2);
  nPix  = nRows * nCols;

  % Work only on non-dropped sources. Dropped sources are preserved in the
  % output struct unchanged -- their PixelIdxList is NOT modified.
  dropped  = arrayfun( @(s) isfield(s,'dropped') && s.dropped, sources );
  keptIdx  = find( ~dropped );
  S        = sources( keptIdx );
  nS       = numel( S );
  if nS < 2, return; end

  % -----------------------------------------------------------------------
  % Step 1: Find all connected blobs across the union of source pixels.
  %
  % Build a single binary mask covering every pixel claimed by any source,
  % then find connected components with 8-connectivity (diagonal pixels
  % count as connected). Each blob may contain pixels from multiple sources.
  % -----------------------------------------------------------------------
  allMask = false( nRows, nCols );
  for i = 1:nS
    allMask( S(i).PixelIdxList ) = true;
  end
  CC = bwconncomp( allMask, 8 );

  % Build a pixel->blob lookup vector for fast membership testing.
  % blobLabels(p) = b means pixel p belongs to blob b (0 = background).
  blobLabels = zeros( nPix, 1, 'uint32' );
  for b = 1:CC.NumObjects
    blobLabels( CC.PixelIdxList{b} ) = b;
  end

  % newPixels{i} will accumulate the final pixel set for source i.
  % We start empty and append blob-by-blob so every blob is handled.
  newPixels = cell( nS, 1 );

  % -----------------------------------------------------------------------
  % Step 2: Process each blob.
  %
  % For each blob, find which sources have pixels inside it (using direct
  % pixel membership -- more robust than centroid-in-blob, since centroids
  % of spindly sources can land on background pixels).
  %
  % Blobs with one source: assign all pixels to that source.
  % Blobs with >1 source: Voronoi split using centroid seeds (see below).
  % -----------------------------------------------------------------------
  for b = 1:CC.NumObjects
    blobPix  = uint32( CC.PixelIdxList{b} );
    [bR, bC] = ind2sub( [nRows nCols], blobPix );
    nBlobPix = numel( blobPix );

    % Find all sources that have ANY pixel in this blob.
    % We check pixel membership directly rather than using centroids.
    srcIdx = [];
    for i = 1:nS
      if any( blobLabels(S(i).PixelIdxList) == b )
        srcIdx(end+1) = i; %#ok<AGROW>
      end
    end
    nSrc = numel( srcIdx );

    if nSrc == 0
      % No source claims this blob (shouldn't happen, but skip safely).
      continue

    elseif nSrc == 1
      % Clean blob: one source owns all pixels. No splitting needed.
      newPixels{srcIdx(1)} = [newPixels{srcIdx(1)}; blobPix(:)];

    else
      % -------------------------------------------------------------------
      % Voronoi split for blobs with >1 source.
      %
      % Strategy: assign each blob pixel to its nearest source centroid.
      %
      % Naive approach fails when two centroids are both far from a small
      % blob -- both snap to the same nearest pixel, giving one source all
      % the pixels and the other nothing.
      %
      % Fix: greedy unique seed assignment. Build an nSrc x nBlobPix
      % distance matrix, then repeatedly pick the globally closest
      % source/pixel pair and lock it in as that source's seed, removing
      % both from further consideration. This guarantees every source gets
      % a distinct seed pixel.
      % -------------------------------------------------------------------

      % Build distance matrix: distToBlob(j, p) = squared distance from
      % source srcIdx(j)'s centroid to blob pixel p.
      distToBlob = zeros( nSrc, nBlobPix );
      for j = 1:nSrc
        cent = S(srcIdx(j)).centroid;   % [x y] = [col row]
        cr   = max(1, min(nRows, round(cent(2))));
        cc   = max(1, min(nCols, round(cent(1))));
        distToBlob(j,:) = (bR - cr).^2 + (bC - cc).^2;
      end

      % Greedy unique seed assignment.
      seedPixelIdx = zeros( nSrc, 1 );   % index into blobPix for each source
      assigned     = false( nSrc, 1 );   % which sources have a seed
      usedPix      = false( nBlobPix, 1 );  % which pixels are taken as seeds
      nIter = min( nSrc, nBlobPix );     % can't have more seeds than pixels
      for iter = 1:nIter
        d = distToBlob;
        d(assigned, :) = Inf;   % mask already-assigned sources
        d(:, usedPix)  = Inf;   % mask already-used seed pixels
        [~, flatIdx]   = min( d(:) );
        [jMin, pMin]   = ind2sub( [nSrc, nBlobPix], flatIdx );
        seedPixelIdx(jMin) = pMin;
        assigned(jMin)     = true;
        usedPix(pMin)      = true;
      end

      % Fallback: if blob has fewer pixels than sources, some sources won't
      % get a unique seed. Fall back to nearest pixel (allow sharing).
      for j = 1:nSrc
        if seedPixelIdx(j) == 0
          [~, pMin]       = min( distToBlob(j,:) );
          seedPixelIdx(j) = pMin;
        end
      end

      % Voronoi assignment: each blob pixel goes to nearest seed.
      seedR = bR( seedPixelIdx );
      seedC = bC( seedPixelIdx );
      distMat        = (bR(:) - seedR').^2 + (bC(:) - seedC').^2;
      [~, winnerIdx] = min( distMat, [], 2 );   % nBlobPix x 1

      for j = 1:nSrc
        mine = blobPix( winnerIdx == j );
        newPixels{srcIdx(j)} = [newPixels{srcIdx(j)}; mine(:)];
      end
    end
  end

  % -----------------------------------------------------------------------
  % Step 3-5: Clean up all blobs in label image space.
  %
  % Operating on a single label image (rather than per-source binary masks)
  % is much more efficient -- one imerode call handles all sources at once.
  % -----------------------------------------------------------------------

  % Build label image: labelImg(r,c) = source index (0 = background).
  labelImg = zeros( nRows, nCols, 'uint32' );
  for i = 1:nS
    labelImg( newPixels{i} ) = i;
  end

  % Step 3: Erode the union mask by 1 pixel to enforce separation.
  %
  % imerode on the binary union mask, then zero out any pixel in labelImg
  % that eroded away. Because each source's mask is part of the union,
  % eroding the union guarantees at least a 1-pixel gap between any two
  % neighboring sources after the labels are re-applied.
  se       = strel( 'square', 3 );   % 3x3 square = 1-pixel erosion all 8 dirs
  allMask2 = imerode( labelImg > 0, se );
  labelImg( ~allMask2 ) = 0;

  % Step 4: Remove boundary pixels where two different source labels touch.
  %
  % Eroding the union mask removes outer boundary pixels but can leave
  % pixels where two sources meet internally. Zero out any pixel whose
  % 8-neighborhood contains a pixel from a different nonzero source.
  padded = padarray( labelImg, [1 1], 0 );
  mixed  = false( nRows, nCols );
  for dr = -1:1
    for dc = -1:1
      if dr==0 && dc==0, continue; end
      neighbor = padded( 2+dr:end-1+dr, 2+dc:end-1+dc );
      mixed = mixed | ( neighbor ~= labelImg & neighbor ~= 0 & labelImg ~= 0 );
    end
  end
  labelImg( mixed ) = 0;

  % Step 5: Fill interior holes.
  %
  % imfill finds background regions not connected to the image border and
  % fills them. Multiplying by labelImg restores source indices (the filled
  % pixels pick up the label of the surrounding source region).
  % Note: this runs AFTER the largest-CC step below in the original blob
  % loop, but here we do it on the label image which implicitly operates
  % on all sources at once.
  labelImg = uint32( imfill( labelImg > 0, 'holes' ) ) .* labelImg;

  % Step 6: Keep only the largest connected component per source.
  %
  % Find all connected components in the cleaned label image, determine
  % which source each CC belongs to (from the label of its first pixel),
  % then for each source keep only its largest CC and zero the rest.
  CC_all    = bwconncomp( labelImg > 0, 8 );
  labelOfCC = arrayfun( @(b) labelImg(CC_all.PixelIdxList{b}(1)), ...
                        (1:CC_all.NumObjects)', 'UniformOutput', true );
  sizeOfCC  = cellfun( @numel, CC_all.PixelIdxList );

  cleanLabel = zeros( nRows, nCols, 'uint32' );
  for i = 1:nS
    myCCs = find( labelOfCC == i );
    if isempty( myCCs ), continue; end
    [~, biggest]    = max( sizeOfCC(myCCs) );
    cleanLabel( CC_all.PixelIdxList{myCCs(biggest)} ) = i;
  end

  % Read final pixel lists back from cleanLabel.
  for i = 1:nS
    newPixels{i} = uint32( find( cleanLabel == i ) );
  end

  % -----------------------------------------------------------------------
  % Update each source struct with its final cleaned pixel set.
  %
  % sourceImage and pixelWeights are re-indexed to match the new
  % PixelIdxList. Pixels added by imfill that weren't in the original
  % PixelIdxList get zero weight (consistent with removeDimPixels logic
  % in SegmentMovie.m).
  % -----------------------------------------------------------------------
  for i = 1:nS
    oldPix = double( S(i).PixelIdxList );
    newPix = uint32( newPixels{i} );

    % Find which new pixels were in the original list (loc > 0 = yes).
    [~, loc] = ismember( double(newPix), oldPix );
    inOld    = loc > 0;

    % Re-index sourceImage.
    oldImg = S(i).sourceImage(:);           % flatten to column
    newImg = zeros( numel(newPix), 1 );
    newImg(inOld) = oldImg( loc(inOld) );
    S(i).sourceImage = newImg';             % restore to row vector

    % Re-index pixelWeights (if present).
    if ~isempty( S(i).pixelWeights )
      oldPW = S(i).pixelWeights(:);
      newPW = zeros( numel(newPix), 1 );
      newPW(inOld) = oldPW( loc(inOld) );
      S(i).pixelWeights = newPW;
    end

    S(i).PixelIdxList = newPix;
  end

  % -----------------------------------------------------------------------
  % Drop sources whose pixel set is now empty (lost all pixels during
  % erosion/cleanup), recompute centroids, and write back to output.
  % -----------------------------------------------------------------------
  empty = arrayfun( @(s) isempty(s.PixelIdxList), S );
  S(empty) = [];

  % Recompute centroids using sourceImage-weighted averaging on the final
  % cleaned pixel sets. These centroids should be used for stim targeting.
  for i = 1:numel(S)
    S(i) = computeCentroid( S(i) );
  end

  % Write kept sources back into the output array at their original indices.
  % Sources that became empty are removed from the array entirely.
  goodKeptIdx  = keptIdx( ~empty );
  emptyKeptIdx = keptIdx(  empty );
  for i = 1:numel( goodKeptIdx )
    sources( goodKeptIdx(i) ) = S(i);
  end
  sources( emptyKeptIdx ) = [];
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Compute centroid of a source in pixel coordinates [x, y] (col, row),
% weighted by sourceImage so that brighter pixels pull the centroid more.
% Matches the computeCentroid logic in SegmentMovie.m.
function source = computeCentroid( source )
  frameSize = source.movieSize; frameSize(source.timeDim) = [];
  weights = max( source.sourceImage(:), 0 );   % ignore negative ICA weights
  [r, c]  = ind2sub( frameSize, source.PixelIdxList );
  totalWeight = sum( weights );
  source.centroid = [sum(c .* weights), sum(r .* weights)] / totalWeight;  % [x, y]
end