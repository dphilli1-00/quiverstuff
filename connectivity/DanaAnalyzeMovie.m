% analysis = AnalyzeMovie(movie, varargin)
% Segment movie and extract source traces / spiking info
% INPUTS:
% -movie: object of Movie class
%                 -OR-
%         string, filename of movie
%                 -OR-
%         string, path to start interactive selection of movie file
% OPTIONS: numerous and changing. Open the file to see what's there
% OUTPUTS:
% -analysis: object of MovieAnalysis class
%            contains information about segmentation and sources, as well
%            as movie metadata
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Copyright 2015 Q-State Biosciences   %
% Contact: ted.brookings@qstatebio.com %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%FileDependency foo.m
function varargout = AnalyzeMovie( movie, varargin )
dbstop if error
close all
  % Establish allowed input options
  parser = inputParser();
  parser.KeepUnmatched = true; % allow extra options
  parser.StructExpand = false;
  parser.addParameter('verbosity', 4)% control verbosity of progress messages
  parser.addParameter('verbIndentLevel', 0)
   % ---- Source segmentation options ----
  parser.addParameter('segmentMovie', true) % do automated segmentation?
  % use which image to do blob detection/movie region selection
  parser.addParameter('segmentImage', {'GFP', 'meanFrame'})
  parser.addParameter('getSourceProperties', true) % get source properties
  % ---- Options for segmentation via SegmentMovie ----
  % what type of assay was run to make this movie?
  parser.addParameter( 'assayType', [] )
  % (note, not all options duplicated here, but they can all be passed
  %  through this interface)
  % Get the valid segment, select, and filter methods from SegmentMovie
  [selectMethods, segmentMethods, filterMethods] = ...
    SegmentMovie([], [], 'returnValidMethods', true);
  [selectMethods2, segmentMethods2, filterMethods2] = ...
    SegmentMovie2([], [], 'returnValidMethods', true);
  selectMethods = unique( [selectMethods, selectMethods2] );
  segmentMethods = unique( [segmentMethods; segmentMethods2'] );
  filterMethods = unique( [filterMethods, filterMethods2] );
  % segmentMethod determines how the movie is segmented
  parser.addParameter( 'segmentMethod', '', ...
                       @(s) methodMatches( s, segmentMethods ) )
  % selectMethod determines how the sources are selected (which are kept, and
  % which are discarded as unwanted, e.g. noise)
  parser.addParameter( 'selectMethod', '', ...
                       @(s) methodMatches( s, selectMethods ) )
  % filterMethod determines how the movie is high-pass filtered for
  % segmentation
  parser.addParameter( 'filterMethod', 'gaussian', ...
                       @(s) methodMatches( s, filterMethods ) )
  % randSeed supplies a random seed to reproduce exact results from an
  % earlier analysis. If empty, continue to use the default stream.
  parser.addParameter('randSeed',[])
  % boolean, use startup parallel pool to take advantage of parfor
  parser.addParameter('useParallel', [] )
  parser.addParameter('trackClusterData', false ) % tictoc on Byte transfers
  parser.addParameter('correctMovieMotion', [])
  parser.addParameter('darkLevelBug', [])
  % ------ Options for interfacing with GetSpikes ------
  parser.addParameter('debugPlots', false)
  % ---- Interactive GUI options ----
  parser.addParameter('plot', true) % make plots
  parser.addParameter('buttonWidth', 1.2) % inches
  parser.addParameter('buttonAspect', 0.25) % height = width * aspect
  parser.addParameter('buttonSpacing', 0.05) % spacing in inches
   % do interactive source segmentation? if empty, same as options.plot
  parser.addParameter('doInteractive', [])
  parser.addParameter('dockSelectSources', false)
  parser.addParameter('colorMap', @DefaultColorMap); % colormap for plots
  % such as image correlation length, number of detected blobs...
  parser.addParameter('computeSupplementalImageProperties', false); 
  % Toggle computation of synchrony metrics as a movie-level feature. See
  % GetGlobalSynchronyMeasure.m
  parser.addParameter('computeSynchronyProperties', true); 
  % Fail the movie if the percentage of saturated/near-saturated pixels is
  % above this value. specified in percent
  parser.addParameter('saturationThreshold', 95); 
  
  % get options, load movie if need be
  if ~exist('movie', 'var'), movie = ''; end
  [options, movie, randSeed] = getOptions( parser, movie, varargin{:} );
  if ~isa( movie, 'Movie' )
    varargout = cell( 1, nargout );
    return
  end

  if options.correctMovieMotion
    % set up environment to use parallel processing as desired
    parBlock = ParallelBlock( options );
    movie = CorrectMovieMotion( movie );
  else
    parBlock = [];
  end
  gitStatus = GetAnalysisGitStatus();
  
  % manage verbosity of progress messages
  verbManager = VerboseManager(options.verbosity, options.verbIndentLevel);
  if isfield(movie.metadata, 'fileName')
    verbManager.displayMessage('Analyzing %s', movie.metadata.fileName)
  else
    verbManager.displayMessage('Starting AnalyzeMovie')
  end

  movie.timeDim = 1;
  % get some useful images and traces first
  fprintf( '[%s] - In AM, immediately before GetSupplementalImages\n', NowString() )
  supplementalImages = GetSupplementalImages( movie, options, ...
                                              'getMeanFrame', true );
  fprintf( '[%s] - In AM, immediately after GetSupplementalImages\n', NowString() )
  
  % Calculate quality metrics
  imageFocusMetrics = getFocusQuality( supplementalImages, options );
  
  % call the appropriate analysis routine
  fprintf( '[%s] - In AM, immediately before callAnalysis\n', NowString() )
  if imageFocusMetrics.failedMovieFocusQc
    options.segmentMovie = false;
  end
  
  [sources, parBlock, supplementalTraces, options] = ...
    callAnalysis( movie, supplementalImages, randSeed, gitStatus, parBlock, verbManager, options );
  full_field1 = zeros(movie.size(2:3));
  for index = 1:numel(sources)
      full_field1(sources(index).PixelIdxList) = index;
  end
  sources2 = detangleSources( sources, movie);
    full_field2 = zeros(movie.size(2:3));
  for index = 1:numel(sources2)
      full_field2(sources2(index).PixelIdxList) = index;
  end
figure
% build a colormap: first entry is background (dark), rest are distinct source colors
nSources = numel(sources2);
srcCmap  = distinguishable_colors( nSources, [0 0 0.2] ); % exclude dark blue
cmap     = [ [0 0 0.2]; srcCmap ];  % index 0->dark blue bg, 1..N->source colors

% shift full_field2 up by 1 so background=0 maps to index 1, sources start at 2
dispImg = full_field2 + 1;
imagesc( dispImg, [1, nSources+1] )
colormap( cmap )

hold on
for index = 1:numel(sources2)
    if isfield(sources2(index),'dropped') && sources2(index).dropped, continue; end
    scatter( sources2(index).centroid(1), sources2(index).centroid(2), 'rx' )
end


  figure
  imagesc(full_field1);
  hold on
  for index = 1:numel(sources)
      scatter(sources(index).centroid(1), sources(index).centroid(2), 'rx')
  end
  
  
  fprintf( '[%s] - In AM, immediately after callAnalysis\n', NowString() )

  % store results in MovieAnalysis class object
  analysis = MovieAnalysis( sources, movie.metadata, [], [], ...
                            supplementalImages, supplementalTraces, ...
                            randSeed, options, gitStatus );
  full_field2 = zeros(movie.size(2:3));
  for index = 1:numel(sources)
      full_field2(sources(index).PixelIdxList) = index;
  end
  
  % add properties information if desired
  fprintf( '[%s] - In AM, immediately before getSourceProperties\n', NowString() )
  getSourceProperties( analysis, options );
  fprintf( '[%s] - In AM, immediately after getSourceProperties\n', NowString() )
  if options.computeSupplementalImageProperties
    computeSupplementalImageProperties( analysis, options );
  end
  
  % compute other movie-level properties (e.g. synchrony, # sources)
  fprintf( '[%s] - In AM, immediately before computeMovieProperties\n', NowString() )
  computeMovieProperties( analysis, options );
  fprintf( '[%s] - In AM, immediately after computeMovieProperties\n', NowString() )
  
  % add focus quality properties
  addFocusQuality( analysis, imageFocusMetrics );
  
  verbManager.displayOk()

  if options.doInteractive && ~IsThisDeployed()
    % Create interactive GUI to annotate analysis
    doInteractive( movie, analysis, options, parBlock );
  elseif options.plot && ~IsThisDeployed()
    % Display results of analysis
    fig = PlotAnalysisSummary( analysis );
    fig.WindowStyle = 'docked';
  end

  if nargout >= 1
    varargout = { analysis };
  else
    varargout = {};
    assignin( 'caller', 'analysis', analysis )
  end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Replaces any '-' with spaces, converts to lower-case, and searches for 
% the passed string in the list of allowed methods.
function [mm, ind] = methodMatches( method, allowed )
  [mm, ind] = ismember( lower( strrep( method, '-', ' ' ) ), ...
                        lower( allowed ) );
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [options, movie, randSeed] = getOptions( parser, movie, varargin )
  % parse the passed input, storing matched and unmatched fields in options
  parser.parse( varargin{:} )
  options = parser.Results;
  unmatchedFields = fieldnames( parser.Unmatched );
  for n = 1:numel( unmatchedFields)
    options.(unmatchedFields{n}) = parser.Unmatched.(unmatchedFields{n});
  end
  if isempty( options.doInteractive )
    options.doInteractive = options.plot;
  else
    options.plot = options.plot || options.doInteractive;
  end
  
  % start of analysis:
  % store random seed before any computation on the movie is done
  if isempty( options.randSeed )
    randSeed = rng(); % continue to use default stream
  else
    randSeed = options.randSeed; 
    rng( randSeed ); % reset seed to supplied one
  end
  
  % If user didn't pass a movie, try to load one
  if isempty( movie ) || ~isa( movie, 'Movie' )
    movie = getMovie( movie, options );
    if ~isa( movie, 'Movie' )
      return
    end
  end
  % determine the assay to choose which type of segmentation to use
  % (neuro, cardio, etc.)
  if isempty( options.assayType )
    options.assayType = GetAssayType( movie.metadata, options );
  end
  
  % select options for analysis
  options = GetAnalysisStrategyOptions( movie.metadata, options );
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% If user didn't pass a movie, try to load one
function movie = getMovie( fileName, options )
  if ~ischar( fileName )
    fileName = '';
  end
  movie = LoadMovie( fileName, options );
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% add properties information to sources
function getSourceProperties( analysis, options )
  if ~options.getSourceProperties
    % don't compute, just ensure the sources have a properties field
    if ~isempty( analysis.sources ) ...
        && ~isfield( analysis.sources, 'properties' )
      analysis.sources(1).properties = [];
    end
    if isempty( analysis.dataHash )
      analysis.doHash();
    end
  else
    % compute properties for each source
    % ListFun somehow creates overhead even if parpool is disabled.
    %analysis.sources = ...
    %  ListFun( @(s) GetSourceProperties( s, analysis, options ), ...
    %            analysis.sources );
    for i = 1:numel( analysis.sources )
      if ~isfield( analysis.sources(i), 'properties' )
        analysis.sources(i).properties = [];
      end
      analysis.sources(i) = GetSourceProperties( analysis.sources(i), analysis, options );
    end
    analysis.doHash();
  end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function computeSupplementalImageProperties( analysis, options )
  if strcmp( options.assayType, 'neuro' ) || ...
      strcmp( options.assayType, 'excitability' ) || ...
      strcmp( options.assayType, 'excitatory' ) || ...
      strcmp( options.assayType, 'synaptic' ) || ...
      strcmp( options.assayType, 'spikinghek' )
    movieProps = analysis.movieProperties;
  else
    movieProps = struct();
  end
  suppImNames = analysis.supplementalImages.keys;
  suppImProps = containers.Map();
  for n = 1:numel( suppImNames )
    imName = suppImNames{n};
    suppImProps(imName) = getImProps( analysis.supplementalImages, ...
                                      imName, analysis.metadata );
  end
  movieProps.supplementalImages = suppImProps;
  analysis.movieProperties = movieProps;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function suppImProps = getImProps( suppIm, imName, metadata )
  corrStruct = GetImageAutocorr( imName, suppIm, 'plot', false );
  amp = exp( corrStruct.params(3) );
  scale = -1 / corrStruct.params(2);
  longScale = -1 / corrStruct.params(4);
  intens = amp * pi * scale^2;
  imMean = corrStruct.imMean;
  numCells = numel( corrStruct.im ) * imMean^2 / intens;
  c = corrStruct.c(1);
  
  imSize = size( corrStruct.im );
  if ~isfinite( scale ) || scale > 0.1 * min( imSize )
    scale = ceil( 0.1 * min( imSize ) ); % Why not. I like 10%.
  end
  blobs = DetectBlobs( corrStruct.im, scale );
  numBlobs = numel( blobs );
  
  units = struct( 'correlationAmplitude', 'counts^2', ...
                  'meanBrightness', 'counts', ...
                  'correlationCellScale', metadata.pixelSize_units, ...
                  'correlationNumCells', '', ...
                  'numBlobs', '' );
  suppImProps = struct( 'correlationAmplitude', amp, ...
                        'meanBrightness', imMean, ...
                        'correlationCellScale', scale * metadata.pixelSize, ...
                        'correlationNumCells', numCells, ...
                        'numBlobs', numBlobs, ...
                        'units', units );
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Create interactive GUI to annotate analysis
function analysis = doInteractive( movie, analysis, options, parBlock )
  verbManager = VerboseManager(options.verbosity, options.verbIndentLevel);
  verbManager.displayMessage('Starting interactive session\n')
  screenSize = get( 0, 'ScreenSize' );
  screenResolution = get( 0, 'ScreenPixelsPerInch' );
  paperSize = screenSize(3:4) ./ screenResolution;
  topBufferInches = 0.85;
  bottomBufferInches = 0.5;
  bufferInches = topBufferInches + bottomBufferInches;
  paperSize(2) = paperSize(2) - bufferInches;
  fig = PlotAnalysisSummary( analysis, 'FigName', 'Select Sources', ...
                             'PaperSize', paperSize, ...
                             'PaperMargin', 0, ...
                             'numArrangeIterations', 0 );
  
  if options.dockSelectSources
    fig.WindowStyle = 'docked';
  else
    bufferScale = topBufferInches * screenResolution / screenSize(4);
    fig.Units = 'normalized';
    fig.Position(1:2) = [0, 1 - fig.Position(4) - bufferScale];
  end
  % store important data in fig's UserData
  fig.UserData = struct( 'movie', movie, 'analysis', analysis, ...
                         'verbManager', verbManager, 'options', options,...
                         'clickyRegion', [], ...
                         'parBlock', parBlock );
  % add controls to summary figure
  fig = addControls( fig );
  
  figure( fig )
  %set( 0, 'CurrentFigure', fig )
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% add controls to summary figure
function fig = addControls( fig )
  % find tracesPanel, sourceImageAxes
  tags = arrayfun( @(c) c.Tag, fig.Children, 'UniformOutput', false );
  tracesPanel = fig.Children( strcmp( 'Analysis Traces Panel', tags ) );
  sourceImageAxes = fig.Children( strcmp( 'Analysis Images Axes', tags ) );
  
  % figure out proper orientation of controlPanel
  tracesPanel.Units = 'normalized';
  if tracesPanel.Position(3) == 1.0
    % traces panel is on the bottom
    controlOrientation = 'vertical';
  else % traces panel is on the right
    controlOrientation = 'horizontal';
  end
  % draw the control panel
  drawControlPanel( fig, controlOrientation );
  
  % resize fig and set its SizeChangedFcn so it is arranged correctly on
  % resize
  resizeFigure( fig );
  fig.SizeChangedFcn = @resizeFigure;
  
  % add callbacks for sourceImageAxes, tracesPanel
  addCallbacks( tracesPanel, sourceImageAxes )
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function controlPanel = drawControlPanel( fig, controlOrientation )
  % create the panel
  foregroundColor = abs( 0.8 - fig.Color );
  backgroundColor = 1.0 - foregroundColor;
  controlPanel = uipanel( 'Parent', fig, ...
                          'Tag', 'Analysis Control Panel', ...
                          'BorderType', 'none', ...
                          'BackgroundColor', backgroundColor,...
                          'Title', '', ...
                          'Units', 'inches', ...
                          'UserData', struct( 'orientation', ....
                                              controlOrientation ) );

  % Get the valid segment and select methods from SegmentMovie
  [selectMethods, segmentMethods, filterMethods] = ...
    SegmentMovie([], [], 'returnValidMethods', true);
  
  % add widgets:
  %   drop-down for segmentMethod
  options = fig.UserData.options;
  [~, value] = methodMatches( options.segmentMethod, segmentMethods );
  uicontrol( 'Style', 'popupmenu', ...
             'Parent', controlPanel, ...
             'BackgroundColor', backgroundColor, ...
             'ForegroundColor', foregroundColor, ...
             'String', segmentMethods, ...
             'Value', value, ...
             'Units', controlPanel.Units, ...
             'Tag', 'Segmentation Method Menu', ...
             'TooltipString', 'Method of segmenting sources' );
  %   drop-down for selectMethod
  [~, value] = methodMatches( options.selectMethod, selectMethods );
  uicontrol( 'Style', 'popupmenu', ...
             'Parent', controlPanel, ...
             'BackgroundColor', backgroundColor, ...
             'ForegroundColor', foregroundColor, ...
             'String', selectMethods, ...
             'Value', value, ...
             'Units', controlPanel.Units, ...
             'Tag', 'Select Method Menu', ...
             'TooltipString', 'Method of selecting good sources' );
  %   button to re-segment whole movie
  uicontrol( 'Style', 'pushbutton', ...
            'Parent', controlPanel, ...
            'BackgroundColor', backgroundColor, ...
            'ForegroundColor', foregroundColor, ...
            'String', 'Re-segment', ...
            'Units', controlPanel.Units, ...
            'Tag', 'Re-segment Button', ...
            'TooltipString', 'Re-segment the whole movie', ...
            'Callback', @resegmentButtonCallback);
  [~, value] = methodMatches( options.filterMethod, filterMethods );
  %   drop-down for filtering movie
  uicontrol( 'Style', 'popupmenu', ...
             'Parent', controlPanel, ...
             'BackgroundColor', backgroundColor, ...
             'ForegroundColor', foregroundColor, ...
             'String', filterMethods, ...
             'Value', value, ...
             'Units', controlPanel.Units, ...
             'Tag', 'Filter Method Menu', ...
             'TooltipString', 'Method of high-pass filtering movie' );
  %   checkbox for debugPlots
  uicontrol( 'Style', 'checkbox', ...
             'Parent', controlPanel, ...
             'BackgroundColor', backgroundColor, ...
             'ForegroundColor', foregroundColor, ...
             'String', 'Debug plots', ...
             'Value', options.debugPlots, ...
             'Units', controlPanel.Units, ...
             'Tag', 'Debug Plots Checkbox', ...
             'TooltipString', 'Draw extra debug plots?' );

  % arrange and resize widgets, and add them to a Map stored in
  % fig.UserData
  buttonWidth = options.buttonWidth;
  buttonHeight = buttonWidth * options.buttonAspect;
  padWidth = options.buttonSpacing; padHeight = options.buttonSpacing;
  widgets = flip( controlPanel.Children ); numWidgets = numel(widgets);
  fig.UserData.widgets = containers.Map();
  
  x = padWidth; y = padHeight;
  if strcmpi( controlOrientation, 'horizontal' )
    for n = 1:numWidgets
      widget = widgets(n);
      fig.UserData.widgets(widget.Tag) = widget;
      widget.Position = [ x y buttonWidth buttonHeight ];
      x = x + widget.Position(3) + padWidth;
    end
    panelWidth = x; panelHeight = y + widget.Position(4) + padHeight;
  else % vertical orientation
    for n = numWidgets:-1:1
      widget = widgets(n);
      fig.UserData.widgets(widget.Tag) = widget;
      widget.Position = [ x y buttonWidth buttonHeight ];
      y = y + widget.Position(4) + padHeight;
    end
    panelWidth = x + widget.Position(3) + padWidth; panelHeight = y;
  end
  
  % update control panel position
  controlPanel.Position = [ 1.0 - panelWidth, 1.0 - panelHeight, ...
                            panelWidth, panelHeight ];
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function resizeFigure( fig, sizeChangedData ) %#ok<INUSD>
  if ~isa( fig, 'matlab.ui.Figure' )
    return
  end
  tags = arrayfun( @(c) c.Tag, fig.Children, 'UniformOutput', false );
  tracesPanel = fig.Children( strcmp( 'Analysis Traces Panel', tags ) );
  sourceImageAxes = fig.Children( strcmp( 'Analysis Images Axes', tags ) );
  controlPanel = fig.Children( strcmp( 'Analysis Control Panel', tags ) );
  
  fig.Units = controlPanel.Units; figPos = fig.Position;
  x = figPos(3) - controlPanel.Position(3); y = 0;
  controlPanel.Position(1:2) = [x y];
  buttonSpacing = fig.UserData.options.buttonSpacing;
  
  fig.Units = 'normalized'; x = x ./ figPos(3); y = y ./ figPos(4);
  if strcmpi( controlPanel.UserData.orientation, 'horizontal' )
  %if strcmpi( controlPanel.UserData.orientation, 'vertical' )
    tracesPanel.Position(2) = y + buttonSpacing / figPos(4);
    tracesPanel.Position(4) = sourceImageAxes.Position(2) - y;
  else
    tracesPanel.Position(3) = x - buttonSpacing / figPos(3);
  end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% add callbacks for sourceImageAxes, tracesPanel
function addCallbacks( tracesPanel, sourceImageAxes )
  % add clicky callback to sourceImageAxes
  children = sourceImageAxes.Children();
  isIm = arrayfun( @(c) isa(c, 'matlab.graphics.primitive.Image'), ...
                   children );
  sourceImageObj = children( isIm );
  sourceImageObj.ButtonDownFcn = @clickyCallback;
  % add clickTrace callback to tracesPanel
  for n = 1:numel(tracesPanel.Children)
    ax = tracesPanel.Children(n);
    % turn off ButtonDownFcn for all the axes elements
    for m = 1:numel(ax.Children)
      ax.Children(m).PickableParts = 'none';
    end
    % set ButtonDownFcn for the axes to clickTraceCallback
    ax.ButtonDownFcn = @clickTraceCallback;
  end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% resegmentButtonCallback activates when user clicks re-segment button
function resegmentButtonCallback( buttonObj, actionEventData ) %#ok<INUSD>
  % first check that user REALLY wants to do this
  doReseg = questdlg( 'Re-segment movie, replacing ALL exisiting sources?', ...
                      'Re-segment?', 'Yes', 'No', 'No' );
  if strcmp( doReseg, 'No' )
    return
  end
  fig = buttonObj.Parent.Parent;
  verbManager = fig.UserData.verbManager;
  verbManager.displayMessage('Re-segmenting whole movie')
  % get the segmentation options
  options = getSegmentationOptions( fig );
  % re-segment the movie
  analysis = fig.UserData.analysis;
  movie = fig.UserData.movie;
  region = [];
  analysis.sources = SegmentMovie( movie, region, options, ...
                         'verbIndentLevel', verbManager.childIndentLevel );
  analysis.dataHash = [];
  % add properties information if desired
  getSourceProperties( analysis, options );

  % re-draw the figure
  redrawFigure( fig )
  
  verbManager.displayOk()
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function options = getSegmentationOptions( fig )
  options = fig.UserData.options;
  segMenu = fig.UserData.widgets('Segmentation Method Menu');
  options.segmentMethod = segMenu.String{ segMenu.Value };
  selectMenu = fig.UserData.widgets('Select Method Menu');
  options.selectMethod = selectMenu.String{ selectMenu.Value };
  filterMenu = fig.UserData.widgets('Filter Method Menu');
  options.filterMethod = filterMenu.String{ filterMenu.Value };
  debugPlotsCheckbox = fig.UserData.widgets('Debug Plots Checkbox');
  options.debugPlots = debugPlotsCheckbox.Value;
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% redraw the figure and reapply callback functions
function redrawFigure( fig )
  % call PlotAnalysisSummary to redraw the plots
  PlotAnalysisSummary( fig.UserData.analysis, 'figure', fig, ...
                       'numArrangeIterations', 0);
  
  % add callbacks for sourceImageAxes, tracesPanel
  tags = arrayfun( @(c) c.Tag, fig.Children, 'UniformOutput', false );
  sourceImageAxes = fig.Children( strcmp( 'Analysis Images Axes', tags ) );
  tracesPanel = fig.Children( strcmp( 'Analysis Traces Panel', tags ) );
  addCallbacks( tracesPanel, sourceImageAxes )
  
  %set(0, 'CurrentFigure', fig )
  figure( fig )
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% clickyCallback activates when user clicks on the source overview image
function clickyCallback( imageObj, hitEventData )
  % get the selectionType and number of clicks
  %   normal: left click
  %   extend: shift was pressed
  %   alt: Ctrl was pressed, or right-click
  %   open: double-click (either button)
  ax = imageObj.Parent;
  fig = ax.Parent;
  selectionType = fig.SelectionType;
  if strcmp( selectionType, 'open' )
    % don't allow this
    return
  end
  %pause(0.2) % pause briefly to distinguish single click from double-click
  %selectionType2 = fig.SelectionType;
  %if strcmp( selectionType2, 'open' )
  %  numClicks = 2;
  %else
    numClicks = 1;
  %end
  % get the button number
  %  1: left click / regular press on touchscreen
  %  3: right-click / long press on touchscreen
  buttonNumber = hitEventData.Button;
  % get the x,y coordinates of click
  x = round( hitEventData.IntersectionPoint(1) );
  y = round( hitEventData.IntersectionPoint(2) );
  
  % carry out the clicky proceedure
  clickyProc( imageObj, ax, fig, selectionType, buttonNumber, ...
              numClicks, x, y )
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% carry out the clicky procedure
function clickyProc( imageObj, ax, fig, selectionType, buttonNumber, ...
                     numClicks, x, y )

  color = 1.0 - fig.Color;
  if strcmpi( selectionType, 'normal' )
    % User did normal left-click.
    % Draw that point as a dot in the foreground color:
    hold( ax, 'on' )
    h = plot( ax, x, y, 'o', 'MarkerFaceColor', color, ...
              'MarkerEdgeColor', 'none' );
    h.PickableParts = 'none';
    if ~isempty( fig.UserData.clickyRegion )
      % draw the line segment that was just added in the foreground color
      xOld = fig.UserData.clickyRegion(1,end);
      yOld = fig.UserData.clickyRegion(2,end);
      h = plot( ax, [ xOld x ], [ yOld y ], '-', 'Color', color );
      h.PickableParts = 'none';
    end
    % add the new point to the clicky region
    fig.UserData.clickyRegion = [ fig.UserData.clickyRegion, [ x ; y ] ];
  elseif strcmpi( selectionType, 'alt' )
    % User did a right-click, or pressed Ctrl while left-clicking
    if isempty( fig.UserData.clickyRegion )
      return % no defined region is possible
    end
    % complete drawing of polygon
    polygon = fig.UserData.clickyRegion;
    xOld = polygon(1,end); yOld = polygon(2,end);
    xFirst = polygon(1,1); yFirst = polygon(2,1);
    h = plot( ax, x, y, 'o', 'MarkerFaceColor', color, ...
              'MarkerEdgeColor', 'none' );
    h.PickableParts = 'none';
    h = plot( ax, [ xOld x xFirst ], [ yOld y yFirst ], '-', ...
              'Color', color );
    h.PickableParts = 'none';
    drawnow
    % add the new point to the clicky region
    fig.UserData.clickyRegion = [ polygon, [x ; y ] ];
    % perform segmentation on the region selected by clicky
    segmentClicky( fig )
  elseif strcmpi( selectionType, 'extend' )
    % User pressed Shift while clicking
    if ~isempty( fig.UserData.clickyRegion )
      % clicky region in process, clear it and redraw
      fig.UserData.clickyRegion = [];
      redrawFigure( fig )
    else
      % delete source under cursor
      sourceNum = imageObj.UserData.hitTest(y,x);
      if sourceNum > 0
        analysis = fig.UserData.analysis;
        deleteDebugPlots( analysis.sources(sourceNum) )
        analysis.sources(sourceNum) = [];
        redrawFigure( fig )
      end
    end
  else
    % This is probably not possible to actually happen, since 'open' is the
    % only other selection type, but I explicitly trap double-clicks
    fprintf( [ 'No action defined for:\n', ...
               ' selectionType = %s\n', ...
               ' buttonNumber = %d\n', ...
               ' numClicks = %d\n' ], ...
             selectionType, buttonNumber, numClicks )
  end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% delete debug plots associated with 1 or more sources to be removed
function deleteDebugPlots( sources )
  allFigs = findobj('Type', 'figure');
  for n = 1:numel(sources)
    plotSubject = Hash( sources(n).trace );
    m = 1;
    while m < numel(allFigs)
      f_m = allFigs(m);
      if startsWith( f_m.Name, plotSubject )
        allFigs(m) = [];
        delete( f_m );
      else
        m = m + 1;
      end
    end
  end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% clickTraceCallback activates when user clicks on a trace
function clickTraceCallback( ax, hitEventData )
  % get the selectionType and number of clicks
  %   normal: left click
  %   extend: shift was pressed
  %   alt: Ctrl was pressed, or right-click
  %   open: double-click (either button)
  tracesPanel = ax.Parent;
  fig = tracesPanel.Parent;
  selectionType = fig.SelectionType;
  pause(0.2) % pause briefly to distinguish single click from double-click
  selectionType2 = fig.SelectionType;
  if strcmp( selectionType2, 'open' )
    numClicks = 2;
  else
    numClicks = 1;
  end
  % get the button number
  %  1: left click / regular press on touchscreen
  %  3: right-click / long press on touchscreen
  buttonNumber = hitEventData.Button;
  % get the x,y coordinates of click
  x = round( hitEventData.IntersectionPoint(1) );
  y = round( hitEventData.IntersectionPoint(2) );
  
  % respond to click on trace
  clickTraceProc( ax, tracesPanel, fig, selectionType, buttonNumber, ...
                  numClicks, x, y )
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% respond to click on trace
function clickTraceProc( ax, tracesPanel, fig, selectionType, buttonNumber, ...
                         numClicks, x, y ) %#ok<INUSD>

  if strcmpi( selectionType, 'extend' )
    % User pressed Shift while clicking, delete trace
    sourceNum = find( tracesPanel.Children == ax, 1 );
    analysis = fig.UserData.analysis;
    deleteDebugPlots( analysis.sources(sourceNum) )
    analysis.sources(sourceNum) = [];
    redrawFigure( fig )
  else
    % This is probably not possible to actually happen, since 'open' is the
    % only other selection type, but I explicitly trap double-clicks
    fprintf( [ 'No action defined for:\n', ...
               ' selectionType = %s\n', ...
               ' buttonNumber = %d\n', ...
               ' numClicks = %d\n' ], ...
             selectionType, buttonNumber, numClicks )
  end
end


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% perform segmentation on the region selected by clicky
function segmentClicky( fig )
  verbManager = fig.UserData.verbManager;
  verbManager.displayMessage('Segmenting selected region of movie')
  % find selected region
  polygon = fig.UserData.clickyRegion;
  % remove the polygon from UserData
  fig.UserData.clickyRegion = [];
  frameSize = fig.UserData.movie.size;
  frameSize( fig.UserData.movie.timeDim ) = [];
  [yQ, xQ] = ind2sub( frameSize, 1:prod(frameSize) );
  pixelList = find( inpolygon( xQ, yQ, polygon(1,:), polygon(2,:) ) );
  if ~iscolumn( pixelList )
    pixelList = pixelList';
  end
  region = struct( 'PixelIdxList', pixelList, ...
                   'userSelected', true, ...
                   'region', struct( 'name', 'polygon', ...
                                     'polygon', polygon ) );
  % get the segmentation options
  options = getSegmentationOptions( fig );
  % delete old debug plots
  analysis = fig.UserData.analysis;
  deleteDebugPlots( analysis.sources )
  % re-segment the movie
  movie = fig.UserData.movie;
  sources = SegmentMovie( movie, region, options, ...
                         'verbIndentLevel', verbManager.childIndentLevel );
  % add sources to analysis
  analysis.addSources( sources );
  % compute properties information if desired
  getSourceProperties( analysis, options );
  % re-draw the figure
  redrawFigure( fig )
  
  verbManager.displayOk()
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function segmentImage = chooseImage( options, supplementalImages )
  keyNames = supplementalImages.keys();
  for n = numel( keyNames ):-1:1
    key_n = strsplit( keyNames{n}, '_' );
    matchNames{n} = lower( key_n{end} );
  end
  matchMap = containers.Map( {'gfp'}, {'citrine'} );

  segImages = options.segmentImage;
  if iscell( segImages )
    for n = 1:numel( segImages )
      segmentImage = getImage( segImages{n} );
      if ~isempty( segmentImage )
        break
      end
    end
  else
    segmentImage = getImage( segImages );
  end
  
  function im = getImage( imName )
    ind = find( strcmpi( imName, keyNames ), 1 );
    if isempty( ind )
      ind = find( strcmpi( imName, matchNames ), 1 );
    end
    if isempty( ind )
      ind = find( strcmpi( matchMap(lower( imName )), matchNames ), 1 );
    end
    if isempty( ind )
      im = [];
    else
      im = supplementalImages(keyNames{ind});
    end
  end
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [sources, parBlock, supplementalTraces, options] = ...
    callAnalysis( movie, supplementalImages, randSeed, ...
                  gitStatus, parBlock, verbManager, options )
  sources = [];
  
  if strcmpi( options.assayType, 'icc' )
    supplementalTraces = [];
  else
    supplementalTraces = struct( 'meanTrace', ...
                                 movie.getAverageTrace( @mean ) );
  end
  
  if ~options.segmentMovie
    return
  end
  
  switch options.assayType
    case 'cardio'
      % set up environment to use parallel processing as desired
      if isempty( parBlock )
        parBlock = ParallelBlock( options );
      end
      ChopMovieByBadFrames( movie, 'plot', options.plot, ...
                            'meanTrace', supplementalTraces.meanTrace, ...
                            'verbosity', options.verbosity, ...
                            'verbIndentLevel', verbManager.childIndentLevel );
      % after ChopMovieByBadFrames, goodFrames might have changed, so the
      % mean trace should be recomputed:
      supplementalTraces = struct( 'meanTrace', ...
        movie.getAverageTrace( @mean ) );
      options.meanTrace = supplementalTraces.meanTrace;
      options.alignedStimulusPower = GetStimulusCommand( movie.metadata );
      sources = SegmentMovie2( movie, sources, 'gitStatus', gitStatus, ...
                               options );
      options.doInteractive = false;
    
    case {'neuro','excitatory','excitability'}
      % set up environment to use parallel processing as desired
      fprintf( '[%s] - In AM, immediately before ParallelBlock\n', NowString() )
      if isempty( parBlock )
        parBlock = ParallelBlock( options );
        if options.useParallel && options.trackClusterData
          % Start bytes transfer tic toc
          parBlock.poolObj.ticBytes
        end
      end
      fprintf( '[%s] - In AM, immediately after ParallelBlock\n', NowString() )
      % Preprocess movie (find sections of good data, remove noise,
      % de-bleach, etc.)
      fprintf( '[%s] - In AM, immediately before PreprocessMovie\n', NowString() )
      PreprocessMovie( movie, options, ...
                       'verbIndentLevel', verbManager.childIndentLevel );
      fprintf( '[%s] - In AM, immediately after PreprocessMovie\n', NowString() )
      if options.useParallel && options.trackClusterData
        disp('Movie preprocessing byte transfer:')
        % Start bytes transfer tic toc
        parBlock.poolObj.tocBytes
      end
      
      % after PreprocessMovie, goodFrames might have changed, so the
      % mean trace should be recomputed:
      supplementalTraces = struct( 'meanTrace', ...
        movie.getAverageTrace( @mean ) );
      segmentImage = chooseImage( options, supplementalImages );

      fprintf( '[%s] - In AM, immediately before SegmentMovie\n', NowString() )
      if options.useParallel && options.trackClusterData
        % Start bytes transfer tic toc
        parBlock.poolObj.ticBytes
      end
      
      sources = SegmentMovie( movie, sources, options, ...
                         'meanTrace', supplementalTraces.meanTrace, ...
                         'verbIndentLevel', verbManager.childIndentLevel, ...
                         'segmentImage', segmentImage, ...
                         'gitStatus', gitStatus );
      fprintf( '[%s] - In AM, immediately after SegmentMovie\n', NowString() )
     if options.useParallel && options.trackClusterData
       % Report bytes transfer tic toc
       disp('Segmentation parallel bytes transfer: ')
       parBlock.poolObj.tocBytes
     end
     
     
    case 'spikinghek'
      % currently this is the same as the regular excitability pipeline
      if isempty( parBlock )
        parBlock = ParallelBlock( options );
      end
      % these options are forced to false as they break the spiking hek
      % movies
      options.getSourceProperties = false;
      options.plot = false;
      options.doInteractive = false;
      % options.assayType = 'neuro';
      % Preprocess movie (find sections of good data, remove noise,
      % de-bleach, etc.)
      PreprocessMovie( movie, options, ...
                       'verbIndentLevel', verbManager.childIndentLevel );
      % after PreprocessMovie, goodFrames might have changed, so the
      % mean trace should be recomputed:
      supplementalTraces = struct( 'meanTrace', ...
        movie.getAverageTrace( @mean ) );
      
      segmentImage = chooseImage( options, supplementalImages );

      %options.segmentMethod = 'Flat Average';
      sources = SegmentMovie( movie, sources, options, ...
                         'meanTrace', supplementalTraces.meanTrace, ...
                         'verbIndentLevel', verbManager.childIndentLevel, ...
                         'segmentImage', segmentImage, ...
                         'gitStatus', gitStatus);
    case 'synaptic'
      % set up environment to use parallel processing as desired
      if isempty( parBlock )
        parBlock = ParallelBlock( options );
      end
      % Preprocess movie (find sections of good data, remove noise,
      % de-bleach, etc.)
      PreprocessMovie( movie, options, ...
                       'verbIndentLevel', verbManager.childIndentLevel );
      % after PreprocessMovie, goodFrames might have changed, so the
      % mean trace should be recomputed:
      supplementalTraces = struct( 'meanTrace', ...
        movie.getAverageTrace( @mean ) );                     
      
      segmentImage = chooseImage( options, supplementalImages );

      sources = SegmentMovie( movie, sources, options, ...
                         'meanTrace', supplementalTraces.meanTrace, ...
                         'verbIndentLevel', verbManager.childIndentLevel, ...
                         'segmentImage', segmentImage, ...
                         'gitStatus', gitStatus );
    case 'icc'
      options.doInteractive = false; options.plot = false;
      options.getSourceProperties = false;
    otherwise
      error(['Unknown assayType ' options.assayType]);
  end % switch
end

function imageFocusMetrics = getFocusQuality( supplementalImages, options )

  imageFocusMetrics = struct();
  
  if isKey( supplementalImages, 'meanFrame' ) && ...
        sum(size(supplementalImages('meanFrame')) == 1) ~= 2
      % Looks like a movie.
    
    normalizedMeanFrame = supplementalImages('meanFrame')./ 65535;

    % imageFocusMetrics.focusGLCO = ...
    %   FocusMeasure(normalizedMeanFrame, 'GLCO'); % gray-level co-occurrence correlation removed for not being fast and unique enough.
    % imageFocusMetrics.focusGRAS = ...
    %   FocusMeasure(normalizedMeanFrame, 'GRAS'); % Squared gradient (Eskicioglu95) - removed for being too similar to TENG.
    imageFocusMetrics.focusGLVA = ...
      FocusMeasure(normalizedMeanFrame, 'GLVA'); % Graylevel variance (Krotkov86)
    imageFocusMetrics.focusGLVN = ...
      FocusMeasure(normalizedMeanFrame, 'GLVN'); % Normalized GLV (Santos97)
    % analysis.metadata.experiment.focusDCTR = ...
    %   FocusMeasure(normalizedMeanFrame, 'DCTR'); % DCT reduced energy ratio (Lee2009) - removed for taking waaaay longer than the others.
    imageFocusMetrics.focusHELM = ...
      FocusMeasure(normalizedMeanFrame, 'HELM'); % Helmli's mean method (Helmli2001)
    imageFocusMetrics.focusLLSP = ...
      FocusMeasure(normalizedMeanFrame, 'LLSP'); % Power Log-Log Slope
    imageFocusMetrics.focusSATU = ...
      FocusMeasure(normalizedMeanFrame, 'SATU'); % Percent saturated pixels
    imageFocusMetrics.focusTENG = ...
      FocusMeasure(normalizedMeanFrame, 'TENG'); % Tenengrad mean (Krotkov86)
    imageFocusMetrics.focusTENV = ...
      FocusMeasure(normalizedMeanFrame, 'TENV'); % Tenengrad variance (Pech2000)
    
    if imageFocusMetrics.focusSATU > options.saturationThreshold
      imageFocusMetrics.failedMovieFocusQc = true;
    else
      imageFocusMetrics.failedMovieFocusQc = false;
    end
    
  else
    % at least one dimension is only a single pixel (e.g. swarm movies)
    imageFocusMetrics.failedMovieFocusQc = false;
  end
  
  % return imageFocusMetrics
end

function addFocusQuality(analysis, imageFocusMetrics)
  focusFields = fieldnames(imageFocusMetrics);
  for focusKey = focusFields'
    analysis.metadata.experiment.(focusKey{:}) = imageFocusMetrics.(focusKey{:});
  end
end

% compute other movie-level properties
function options = computeMovieProperties( analysis, options )
  if strcmp( options.assayType, 'neuro' ) || ...
      strcmp( options.assayType, 'excitability' ) || ...
      strcmp( options.assayType, 'excitatory' ) || ...
      strcmp( options.assayType, 'synaptic' ) || ...
      strcmp( options.assayType, 'spikinghek' )
    movieProps = analysis.movieProperties;
  else
    movieProps = struct();
  end
  
  % add other properties here:
  % (...)
  
  % global synchrony measure:
  if options.computeSynchronyProperties
    globalSynchronyProps = GetGlobalSynchronyMeasure(analysis.sources,analysis.metadata,options);
    if ~isempty(globalSynchronyProps)
      movieProps.globalSynchronyBinSize = globalSynchronyProps.globalSynchronyBinSize;
      movieProps.globalSynchronyChi2Surprise = globalSynchronyProps.chi2surprise;
      movieProps.globalSynchronyChi2P = globalSynchronyProps.chi2p;
      movieProps.globalSynchronyChi2Stat = globalSynchronyProps.chi2stat;
      movieProps.globalSynchronyKlDiv = globalSynchronyProps.klDiv;
      movieProps.globalSynchronyRMSE = globalSynchronyProps.globalSynchronyRMSE;
      movieProps.globalSynchronySignificantNetworkBurstRatio = ...
        globalSynchronyProps.significantNetworkBurstRatio;

      movieProps.units.globalSynchronyBinSize = 's';
      movieProps.units.globalSynchronyChi2Surprise = 'nats';
      movieProps.units.globalSynchronyChi2P = '';
      movieProps.units.globalSynchronyChi2Stat = '';
      movieProps.units.globalSynchronyKlDiv = 'nats';
      movieProps.units.globalSynchronyRMSE = '';
      movieProps.units.globalSynchronySignificantNetworkBurstRatio = '';
    end
  end
  
  % total number of sources, irrespective of quality:
  movieProps.totalNumberOfSources = numel(analysis.sources);
  movieProps.units.totalNumberOfSources = '';
  
  % total number of sources that pass quality score (>= 1):
  totalNumberOfQualitySources = 0;
  for m = 1:numel( analysis.sources )
    try
      source = analysis.sources(m);
      score = source.properties.quality.score;
      if score > 1 && ~isempty( source.spikes.times )
        totalNumberOfQualitySources = totalNumberOfQualitySources + 1;
      end % if
    catch
    % do nothing
    end % try
  end % for
  movieProps.totalNumberOfQualitySources = totalNumberOfQualitySources;
  movieProps.units.totalNumberOfQualitySources = '';
  
  % put it back into MovieAnalysis object:
  analysis.movieProperties = movieProps;
end