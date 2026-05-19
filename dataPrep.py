# -*- coding: utf-8 -*-
# Data preperation functions for the drug fingerprinting pipeline.

import warnings
import re
from pathlib import Path
import pandas as pd 
import numpy as np
import qstate_ml as qs

def loadTableFromParts(parentFolder, 
                       filePattern:str='bootstrapTable.zip', 
					   fileType:bool=None,
                       recursiveSearch:bool=True, 
					   minimalMetadata:bool=False, 
					   minimalMetaCols:list = ['CellId', 'plate_unique', 'well_unique', 'fov_unique', 'cellPlateBarcode', 'compoundPlateBarcode', 'screeningWellContents'], 
                       **kwargs):
    '''For every subfolder in the given parentFolder, load the tables specified
    by the filePattern and concatenate them into a single file. At present, all
    tables must share a single pattern. Zip, csv, and excel files are supported. 
    If the file type is not part of the pattern (e.g. if the files share an initial
    pattern but not a fileName-final pattern), a fileType must be specified. The
    pattern may include pythonic regular expression symbols. Additional kwargs 
    will be passed down to read_csv or ReadTableFromZip (depending on the file type).
	
	Args:
        parentFolder (str): the root folder containin the tables to load.
		filePattern (str): the filename pattern to search for within the root folder.
		recursiveSearch (bool): toggle recursively searching through the nested folders
			within the root folder.
		minimalMetadata (bool): toggle retention only of desired metadata columns in 
			order to reduce memory footprint. Common use case is for bootstrap data
			sets, where only unique identifiers and some convenience columns are kept.
		minimalMetaCols (list): a list of strings declaring the metadata columns to keep.
			Only used if minimalMetadata is set to True.
	
	Example:
		parentFolder = "C:/Users/Nathaniel.Delaney-Bu/Box/Program Management & Production/Q-State/Grant Funded Projects/Drug Fingerprinting/Data/Full Screen"
		sft = qs.Dfp.loadTableFromParts(parentFolder, filePattern = 'wellTable', fileType='.zip')
	'''
    
    # Input checks and parsing
    pathObject = Path( parentFolder )
    assert pathObject.exists(), "File path not found."
    
    fileExtension = Path(filePattern).suffix
    if not fileExtension:
        fileExtension = fileType
    
    if not fileExtension:
        raise Exception('Extension not found. You must either include a file extension in the pattern or an explicit fileType.')
    elif fileExtension not in ['.csv', '.xlsx', 'xlsm', 'xls', '.zip']:
        raise Exception('Extension not supported. Filetype must be a .csv, .xlsx, or .zip. You passed a {}.'.format(fileExtension))
    elif not Path(filePattern).suffix:
        filePattern = filePattern+'*'+fileType
        
    if minimalMetadata:
        colsToKeep = minimalMetaCols
    
    # Do search
    if recursiveSearch:
        sourceTables = list(pathObject.glob('**/'+filePattern))
    else:
        sourceTables = list(pathObject.glob(filePattern))
    
    if not sourceTables:
        warnings.warn('No files found with that pattern, returning empty table.')
        return 
    
    # Load and assemble table
    if fileExtension=='.zip':
        withMeta = True
    else:
        withMeta = False
        if minimalMetadata:
            raise Exception('Minimal Metadata loading requires metadata information from the json inside the zipped feature tables, {} is not supported for this option.'.format(fileExtension))
    
    featureTable = pd.DataFrame()
    for fileIdx, fileName in enumerate(sourceTables):
        print('Loading {}'.format(fileName.as_posix()))
        # Load file
        if withMeta:
            newTable = qs.ReadTableFromZip( fileName.as_posix(), **kwargs )
        else:
            newTable = qs.load_sft( fileName.as_posix(), **kwargs )
            
        if fileIdx == 0:
            metaStruct = newTable.attrs['UserData'] # save the meta from the first one
        
        # minimal metadata?
        if minimalMetadata:
            qs.clean_sft( newTable )
            metaColumns = newTable.attrs['UserData']['independentFeatures']
            metaColumns = [col for col in metaColumns if col not in colsToKeep]
            newTable.drop( columns=metaColumns, axis=1, inplace=True )

        featureTable = pd.concat( [featureTable, newTable] )
        
    if withMeta:
        # Restore metadata that was overwritten during concatenation
        featureTable.attrs['UserData'] = metaStruct
        qs.updateUserDataFields( featureTable )
    featureTable.reset_index(inplace=True)
    
    return featureTable

def addRelativeToControlValues( sft, 
							   inputCols:list = ['cellsPerGroup'],
                               controlCol:str = 'screeningWellContents', 
							   controlLabels:list = ['negative']):
    '''Computes values of the inputCols as a ratio of the specified controls and 
    adds them to the feature table. By default, it adds cellsPerGroup relative
    to the negative control wells (e.g. where a value of "0.6" means that the
    row had 60% of the sources of the mean control well.)
	
	Args:
		sft (data table): the feature table to operate on (must be in tidy format).
		inpuCols (list): the list of strings naming the columns to use as
			inputs for the normalization.
		controlCol (str): the name of the column containing the control identifiers.
		controlLabels (list): the identities of the controls as specified in the 
			controlCol. Must match exactly. If multiple labels are specified, the
			input columns will be normalized to the means of all rows that match
			a control label.
	
	Example:
		qs.Dfp.addRelativeToControlValues(sft)
	'''
    
    # Input checks
    assert isinstance(inputCols, list), "inputCols must be a list of column names."
    assert isinstance(controlLabels, list), "controlLabels must be a list of control values."
    assert all([column in sft.columns for column in inputCols]), "some of the inputCols are not in the sft: {}".format([column for column in inputCols if column not in sft.columns])
    assert controlCol in sft.columns, "controlCol is not in the sft."
    assert sft[controlCol].isin(controlLabels).any(), "no controls found with those labels. Valid labels include: {}".format(sft[controlCol].unique().tolist())
    
    # Compute
    for colName in inputCols:
        sft[colName+'Relative'] = sft[colName] / sft.loc[sft[controlCol].isin(controlLabels), colName].mean()
    return sft


def getStandardXcols( sft, startingCandidates=None, 
                     extraCandidates=None, includeQuality:bool=True, 
                     returnRemovalDict:bool=False, removeRedundant:bool=True,
                     removeNoVar:bool=True, removeDbSpont:bool=True,
                     removeOptical:bool=True, removeLocation:bool=True, 
                     removeFirst:bool=False, removeFollow:bool=True, 
                     removeAllStim:bool=False, removeCombBlueStimMetadata:bool=True):
    '''Given a standard feature table (e.g. from BuildComprehensiveSft), return 
    a vector of column names. At a minimum, it removes columns that are all nan, 
    or are missing from the table. Even if the metadata specifies dependentFeatures,
    you can pass additional features to consider using extraCandidates. Features
    will not be removed due to colinearity if they are marked in extraCandidates
    (e.g. so that features computed with "addRelativeToControlValues" take priority).
	
	Args:
		sft (data table): the data table to query.
		startingCandidates (list): a list of strings stipulating the initial candidate
			features. If None, will use the attrs['UserData']['dependentFeatures'] of
			the sft, which is populated on the matlab side for many of our feature table
			pipelines and is preserved via ReadTableFromZip data imports.
		extraCandidates (list): additional measures to begin with as candidates even 
			if they don't appear in the data table attr metadata. Should match column
			names of numeric variables.
		includeQuality (bool): appends attrs['UserData']['qualityFeatures'] list to 
			the starting pool of candidate features from attrs['UserData']['dependentFeatures']
		returnRemovalDict (bool): if True, function will return {xCols, xColsRemoved}.
		removeRedundant (bool): toggle the removal of features that are correlated with
			another feature with pearson's correlation > 0.999. Priority is given first
			to features explicitly listed in extraCandidates, then by features listed 
			first in the attrs['UserData']['dependentFeatures'] list.
		removeNoVar (bool): toggle the removal of features with a standard deviation 
			less than 10e-10.
		removeDbSpont (bool): toggle the removal of features starting with "Spontaneous_".
			This is a common export from OptoDb with an idiosyncratic definition - it
			concatenates every unstimulated period in an epoch (e.g. between every step)
			and returns values on average over that non-continugous set of time points. 
			These features are often hard to interpret and not very biologically meaningful.
		removeOptical (bool): toggle the removal of features that essentially measure the
			optical properties of the fluorophore (e.g. QuasAr) in the recorded tissue,
			which may not be of biological significance. Specifically, it removes the 
			"height" and "snr" features (including from each individual time bin and epoch),
			along with the 'dFoverF', 'score', 'snr', 'skew', 'snowiness', 'brightness', 
			'detectionSnr', and 'signalToCrosstalkRatio' quality features.
		removeLocation (bool): toggle the removal of 'somaCenterX', 'somaCenterY', 
			'somaOrientation', and 'snowiness', which are all non-morphological aspects 
			of the phyisical locations of the samples in the field. Ideally, in most 
			experiments, these should be random.
		removeFirst (bool): toggle the removal of "_First" feature columns.
		removeFollow (bool): toggle the removal of the "_Follow" feature columns.
		removeAllStim (bool): toggle the removal of "AllStim" feature columns.
		removeCombBlueStimMetadata (bool): toggle the removal of the Comb frequency
			and numStim columns, both of which describe properties of the blue stimulation
			rather than properties of the sample.
		
		Example:
			xCols, xColsRemoved = qs.Dfp.getStandardXcols(sft.loc[sft.badRow==0], 
                                              extraCandidates=['cellsPerGroupRelative'], 
                                              returnRemovalDict=True)'''
    
    # Initial candidates
    xCols = []
    if isinstance(startingCandidates, list):
        xCols += startingCandidates
    elif ('UserData' in sft.attrs.keys()):
        if ('dependentFeatures' in sft.attrs['UserData'].keys()):
            xCols += sft.attrs['UserData']['dependentFeatures']
        if includeQuality & ('qualityFeatures' in sft.attrs['UserData'].keys()):
            xCols += sft.attrs['UserData']['qualityFeatures']
    else:
         raise Exception( "Feature table is missing UserData and no startingCandidate list was provided. Please pass an initial set of candidate columns to startingCandidates.")   
         
    if isinstance(extraCandidates, list):
        xCols += extraCandidates
    else:
        extraCandidates = []
    
    xCols = list(dict.fromkeys(xCols)) #this is an order-preserving "unique" that uses fast compiled builtins
    
    # Remove all nan
    nonNanCols = sft.dropna(axis=1, how='all').columns.tolist()
    if (not set(xCols).issubset(nonNanCols)):
        removedNan = [cols for cols in xCols if cols not in nonNanCols]
        xCols = [cols for cols in xCols if cols not in removedNan]
        warnings.warn("Some feature colnames were removed because all values were nan: {}".format(removedNan))
    else: 
        removedNan = []
        
    # Remove not in sft
    if not set(xCols).issubset(sft.columns):
        notInTable = [cols for cols in xCols if cols not in sft]
        xCols = [cols for cols in xCols if cols not in notInTable]
        warnings.warn("Some feature colnames were not found in the SFT, using only those features that we can find. Missing Features: {}".format(notInTable))
    else:
        notInTable = []
        
    if removeCombBlueStimMetadata:
        removedCombBlueStimMetadata = [x for x in xCols if re.search('(Comb_[\d]+_frequency)|(Comb_[\d]+_numStim)', x)]
    else:
        removedCombBlueStimMetadata = []
        
    # Remove no var
    if removeNoVar:
        removedLowVar = np.array(xCols)[(sft[xCols].std() < 10e-10).values].tolist()
        if removedLowVar: #if not empty
            xCols = [cols for cols in xCols if cols not in removedLowVar]
            warnings.warn("Features removed for low variance: {}".format(removedLowVar))
    else:
        removedLowVar = []
        
    # Remove follow
    if removeFollow:
        removedFollow = [x for x in xCols if re.search('_Follow$', x)]
        if removedFollow: #if not empty
            xCols = [cols for cols in xCols if cols not in removedFollow]
            warnings.warn("Follow features removed: {}".format(removedFollow))
    else:
        removedFollow = []
        
    # Remove first
    if removeFirst:
        removedFirst = [x for x in xCols if re.search('_First$', x)]
        if removedFirst: #if not empty
            xCols = [cols for cols in xCols if cols not in removedFirst]
            warnings.warn("First features removed: {}".format(removedFirst))
    else:
        removedFirst = []
        
    # Remove AllStim
    if removeAllStim:
        removedAllStim = [x for x in xCols if re.search('_AllStim_', x)]
        if removedAllStim: #if not empty
            xCols = [cols for cols in xCols if cols not in removedAllStim]
            warnings.warn("First features removed: {}".format(removedAllStim))
    else:
        removedAllStim = []
        
    # Remove database "spontaneous" features (these have an idiosyncratic definition)
    if removeDbSpont:
        removedDbSpont = [x for x in xCols if re.search('Spontaneous_', x)]
        if removedDbSpont: #if not empty
            xCols = [cols for cols in xCols if cols not in removedDbSpont]
            warnings.warn("Database spontaneous features removed: {}".format(removedDbSpont))
    else:
        removedDbSpont = []
        
    # Remove fluorescent-dependent metrics (not likely to be on-target)
    if removeOptical:
        removedOptical = [x for x in xCols if re.search('(_height$)|(_height_)|(_snr$)|(_snr_)', x)]
        removedOptical += [x for x in xCols if x in ['dFoverF', 'score', 'snr', 'skew', 'snowiness', 'brightness', 'detectionSnr', 'signalToCrosstalkRatio']]
        if removedOptical: #if not empty
            xCols = [cols for cols in xCols if cols not in removedOptical]
            warnings.warn("Optical metrics removed: {}".format(removedOptical))
    else:
        removedOptical = []

    # Remove trivial measures of physicality
    if removeLocation:
        removedLocation = [x for x in xCols if x in ['somaCenterX', 'somaCenterY', 'somaOrientation', 'snowiness']]
        if removedLocation: #if not empty
            xCols = [cols for cols in xCols if cols not in removedLocation]
            warnings.warn("Location metrics removed: {}".format(removedLocation))
    else:
        removedLocation = []
        
                
    # Remove redundant variables. Should be the last operation.
    if removeRedundant:
        removedRedundant = []
        correlationCandidates = xCols
        for colName in xCols:
            if ( np.abs(sft[correlationCandidates].corrwith(sft[colName], axis = 0) )> 0.999).sum() > 1:
                if colName not in extraCandidates:
                    # prioritize the manually specified columns
                    removedRedundant.append( colName )
                    correlationCandidates.remove(colName)
        if removedRedundant: #if not empty
            xCols = [cols for cols in xCols if cols not in removedRedundant]
            warnings.warn("Features removed for being redundant: {}".format(removedRedundant))
    else:
        removedRedundant = []
    
    # Return
    if returnRemovalDict:
        xColsRemoved = {
            'xColsRemoved': notInTable + removedNan + removedCombBlueStimMetadata + removedLowVar + removedOptical + 
                removedLocation + removedDbSpont + removedFirst + removedFollow + 
                removedAllStim+removedRedundant, 
            'notInTable': notInTable, 
            'removedNan': removedNan, 
            'removedCombBlueStimMetadata': removedCombBlueStimMetadata, 
            'removedLowVar': removedLowVar, 
            'removedOptical': removedOptical,
            'removedLocation': removedLocation,
            'removedDbSpont': removedDbSpont,
            'removedFirst': removedFirst, 
            'removedFollow': removedFollow,
            'removedAllStim': removedAllStim,
            'removedRedundant': removedRedundant
            }
        return xCols, xColsRemoved
    else:
        return xCols

def markBadRows( sft, xCols, 
				newColName:str="badRow", 
				overwrite:bool=False, 
				experimentFailedColumn:str = 'experimentFailed', 
                nanThreshold:float=0.25, 
				sampleSizeCols:list=['cellsPerGroup'], 
				sampleSizeThresholds:list=[15]):
    '''Marks the bad rows of a data frame with the new boolean column. Rows are marked 
	in-place, but it also returns the table. The column name is specifiable and by 
	default will not be overwritten.
	
	Args:
		sft (data frame): the data frame to operate on.
		xCols (list): a list of strings specifying the measurement features.
		newColName (str): the name of the new column created by this function.
		overwrite (bool): a toggle for overwriting existing columns with the newColName
		experimentFailedColumn (str): existing rejection annotations (e.g. from 
			OptoDB metadata browser markups) to be carried over into the new badWell
			annotations. Must be a column of binary values with 1=reject.
		nanThreshold (float): the proportion of xCols that must be nan before a 
			row of data is marked as bad.
		sampleSizeCols (list): a list of strings specifying columns that indicate
			sample sizes behind that data row.
		sampleSizeThresholds (list): a list of numbers indicating the required sample
			sizes for the columns specified in the sampleSizeCols argument. Thresholds
			should be listed in the same order as the sampleSizeCols. E.g. ['n1', 'n2']
			and [10, 20] will require that rows have n1 >= 10 and n2 >= 20.
	
	Example:
		qs.Dfp.markBadRows(sft, xCols)
	'''
    
    # Check overwriting
    if (newColName in sft.columns) and (not overwrite):
        raise Exception('Column "{}" already in feature table. If you want to overwrite, pass overwrite=True.'.format(newColName))
    
    # Initialize column with the default of keeping all rows.
    sft[newColName] = 0
    
    # Mark rows with too many nans
    sft.loc[ sft[xCols].isna().mean(axis=1) > nanThreshold, 'badRow' ] = 1
    
    # Mark rows with sample sizes that are too small
    if isinstance(sampleSizeCols, list) & isinstance(sampleSizeThresholds, list) & len(sampleSizeCols)==len(sampleSizeThresholds):
        for colIdx, colName in enumerate(sampleSizeCols):
            sft.loc[ sft[colName] < sampleSizeThresholds[colIdx], 'badRow' ] = 1
    else:
        warnings.warn('sampleSizeCols and sampleSizeThresholds must be lists of the same size.')
        
    if experimentFailedColumn in sft.columns:
        sft.loc[sft[experimentFailedColumn]==1, 'badRow'] = 1
    
    return sft
