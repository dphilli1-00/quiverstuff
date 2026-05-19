# -*- coding: utf-8 -*-
# General I/O and cleaning functions for our common data formats.

import numpy as np
import pandas as pd 
import warnings
import dill
from sklearn.preprocessing import LabelBinarizer
from sklearn.base import BaseEstimator
import statsmodels.formula.api as smf


def load_sft(filename, sheet_num=0):
    '''Loads the source feature table located at 'filename'. Supports csv, xls, xlsx, and xlsm.'''
    if filename.endswith('.csv'):
        sft = pd.read_csv(filename, header=0, low_memory=False)
    elif filename.endswith('xlsx') or filename.endswith('xlsm'):
        sft = pd.read_excel(filename, sheet_name=sheet_num, header=0, engine='openpyxl' )
    elif filename.endswith('xls'):
        sft = pd.read_excel(filename, sheet_name=sheet_num, header=0)
    else:
        raise Exception('This type of file is not supported. Please pass a csv or xlsx.')
    return sft

def findNestedGroupLevels( sft, levelColumns, previousLevelColumn = 'CellId' ):
    nGroups = 0
    sft['level_unique_number'] = 1
    previousLevelGroup = sft.groupby(previousLevelColumn, sort=False)
    preferredGroup = ''
    for levelColumnName in levelColumns:
        if levelColumnName in sft:
            levelColumnsGroupby = sft.groupby([previousLevelColumn, levelColumnName], sort=False)
            ngroupsCandidate = levelColumnsGroupby.ngroups
            if ngroupsCandidate > nGroups:
                sft.level_unique_number = previousLevelGroup.apply(lambda x: x.groupby(levelColumnName).ngroup() ).T+1
                nGroups = ngroupsCandidate
                preferredGroup = levelColumnName
    level_unique_number = sft.level_unique_number
    sft.drop('level_unique_number', inplace=True, axis=1)
    return level_unique_number, preferredGroup

def clean_sft(sft, sortByTime=True):
    '''Standard source feature table preprocessing.'''
    # Define standard levels
    plateLevelColumns = ['PlateNumber', 'PlateId', 'analyzeHtsPlateTitleString', 'DishId', 'cellPlateBarcode']
    wellLevelColumns = ['WellDescription','wellId']
    fovLevelColumns = ['FOVNumber']
    # Sort?
    if ('ImagingStart' in sft) and (sortByTime):
        sft.sort_values('ImagingStart', inplace=True)
        sft.reset_index(inplace=True, drop=True)
    
    newCols = []
    
    # Name each unique plate
    if 'CellId' in sft:
        plate_unique_number, plateGroup = findNestedGroupLevels( sft, plateLevelColumns )
        if plateGroup in ['PlateNumber', 'PlateId']:
            sft['plate_unique'] = sft.CellId.map(str)+'_plate'+sft[plateGroup].map(str)
            newCols.append('plate_unique')
        else:
            sft['plate_unique'] = sft.CellId.map(str)+'_plate'+plate_unique_number.map(str).values
            newCols.append('plate_unique')
    else:
        warnings.warn('CellId Not present, unable to assign distinct names')
        
    # Name each unique well
    if 'plate_unique' in sft:
        well_unique_number, wellGroup = findNestedGroupLevels( sft, wellLevelColumns, previousLevelColumn='plate_unique' )
        if wellGroup=='WellDescription':
            sft['well_unique'] = sft.plate_unique+'_well'+sft['WellDescription'].map(str)
            newCols.append('well_unique')
        elif wellGroup!='':
            sft['well_unique'] = sft.plate_unique+'_well'+well_unique_number.map(str).values
            newCols.append('well_unique')
    
    # Name each unique fov
    if 'well_unique' in sft:
        fov_unique_number, fovGroup = findNestedGroupLevels( sft, fovLevelColumns, previousLevelColumn='well_unique' )
        if fovGroup=='FOVNumber':
            sft['fov_unique'] = sft.well_unique+'_fov'+sft['FOVNumber'].map(str)
            newCols.append('fov_unique')
        elif fovGroup!='':
            sft['fov_unique'] = sft.well_unique+'_fov'+fov_unique_number.map(str).values
            newCols.append('fov_unique')

    # Assign source names
    if 'fov_unique' in sft and 'SourceNumber' in sft:
        sft['source_unique'] = sft.fov_unique+'_source'+sft.SourceNumber.map(str)
        newCols.append('source_unique')
    elif 'SourceID' in sft:
        sft['source_unique'] = sft.SourceID.map(str)
        newCols.append('source_unique')
        
    if isinstance(sft, pd.DataFrame) and 'UserData' in sft.attrs.keys():
        if 'independentFeatures' in sft.attrs['UserData'].keys():
            newCols = [x for x in newCols if x not in sft.attrs['UserData']['independentFeatures']]
            sft.attrs['UserData']['independentFeatures'] = sft.attrs['UserData']['independentFeatures'] + newCols
        else:
            sft.attrs['UserData']['independentFeatures'] = newCols
    return sft


def updateUserDataFields( sft, updateFields = ['independentFeatures', 'qualityFeatures', 'toxicVariables', 'dependentFeatures', 'numericFeatures'] ):
    '''Cycles through common metadata fields in the table UserData and removes 
    any entries that are not actually in the table.'''
    assert isinstance(sft, pd.DataFrame), "sft must be a pandas dataframe, passed type %r" % type(sft)
    if 'UserData' in sft.attrs.keys():
        UserData = sft.attrs['UserData']
    else:
        raise Exception('This sft does not have a UserData dictionary.')
    
    fieldsToUpdate = [field for field in updateFields if field in UserData.keys()]
    for field in fieldsToUpdate:
        UserData[field] = [col for col in UserData[field] if col in sft.columns]
    sft.attrs['UserData'] = UserData # operation happens in place
    return

def subtractPlateControls( sft, xCols:list, 
                          wellTypeColumn:str = 'screeningWellContents', negativeControlLabels = 'negative', 
                          addMeanOfPlates:bool = True, 
                          plateEstimator:str = 'mean', 
                          returnCorrectionTable:bool = True):
    '''Finds the centrality of the controls on each plate and subtracts it from
    the values on that plate. By default, the mean of all plates is added back in.
    
    sft - a pandas data frame, with a valid "plate_unique" column (from clean_sft).
    xCols - the measurement columns to adjust. Must be a list of strings naming numeric columns.
    wellType Column - the column containing control labels.
    negativeControlLabels - the label(s) of the controls. Can be a string or list of strings.
    addMeanOfPlates - if True, maintain grand mean of all data.
    plateEstimator - type of correction (mean, which is unpooled, or mixed, which is partially pooled)
    returnCorrectionTable - if True, returns {sft, correctionTable}'''
    
    correctionTable = pd.DataFrame(index=sft.plate_unique.unique(), columns=xCols )
    correctionTable.index.name='plate_unique'
    sft['originalIndex'] = sft.index.values
    sft.set_index(['plate_unique','originalIndex'], inplace=True, drop=False)
    sft.sort_index(axis=0, level='originalIndex', inplace=True)
    
    if type(negativeControlLabels)==str:
        negativeControlLabels = [negativeControlLabels]
    
    if plateEstimator == 'mean':
        # subtract mean of each plate
        plateGroupby = sft.loc[sft[wellTypeColumn].isin(negativeControlLabels), xCols].groupby('plate_unique', sort=False)
        correctionTable[xCols] = plateGroupby[xCols].mean()
        
        # Add mean of plates back in? (subtracting plate means would center the data all at 0)
        if addMeanOfPlates:
            meanOfPlates = sft.loc[sft[wellTypeColumn].isin(negativeControlLabels), xCols].groupby('plate_unique', sort=False)[xCols].mean().mean()
            correctionTable = correctionTable - meanOfPlates #correction table will only adjust for plate differences, and will not center data
            
    elif plateEstimator == 'mixed':
        # subtract BLUP of each plate
        for xCol in xCols:
            randEstimates = pd.DataFrame(smf.mixedlm(xCol+" ~ 1", 
                                                     sft.loc[(sft[wellTypeColumn].isin(negativeControlLabels)) & (-sft[xCol].isna())], 
                                                     groups=sft.loc[(sft[wellTypeColumn].isin(negativeControlLabels)) & (-sft[xCol].isna()),"plate_unique"]
                                                     ).fit().random_effects).T
            randEstimates.rename(columns={'Group' : xCol}, inplace=True)
            randEstimates.index.name='plate_unique'
            correctionTable[xCol] =+ randEstimates[xCol]
        
        # subtract mean of plates? (BLUP only finds deviation from average)
        if addMeanOfPlates==False:
            meanOfPlates = sft.loc[sft[wellTypeColumn].isin(negativeControlLabels), xCols].groupby('plate_unique', sort=False)[xCols].mean().mean()
            correctionTable = correctionTable + meanOfPlates #correction table will center data in addition to adjusting for plate differences
            
    sft[xCols] = (sft[xCols] - correctionTable[xCols]).sort_index(axis=0, level='originalIndex')
    sft.reset_index(drop=True, inplace=True)
    
    # Update metadata
    sft.attrs['UserData']['plateCorrectedColumns'] = xCols
    
    if returnCorrectionTable:
        return sft, correctionTable
    else:
        return sft

class SftTransformer(BaseEstimator):
    '''A data normalization class strongly based on the "Standard Scalar" class
    in Scikit-Learn. Extensions here include functionality to handle a standard
    sft, expressed as a Data Frame, such as storing the column names and using 
    those to index into "fit" data.'''
    def __init__(self, *, _do_center=True, _do_rescale=True, _do_robust=False):
        self._do_center = _do_center
        self._do_rescale = _do_rescale
        self._do_robust = _do_robust
        
    def _reset(self):
        """Reset internal data-dependent state of the scaler, if necessary.
        __init__ parameters are not touched.
        """
        # Checking one attribute is enough, becase they are all set together
        # in partial_fit
        if hasattr(self, 'n_samples_seen_'):
            del self.n_samples_seen_
            del self.centrality_
            del self.scale_
            del self.xcols_
            
    def fit(self, sft, xcols):
        # Input checks
        if isinstance(sft, pd.DataFrame) == False:
            raise Exception('SFT does not appear to be a pandas data frame.')
        elif isinstance(xcols, list) == False:
            raise Exception('xcols should be a list of strings corresponding with the desired column names')
        elif set(xcols).issubset(sft.columns) == False:
            missingCols = list( set(xcols) - set(sft.columns) )
            raise Exception('some xcols are not found in the sft: {}'.format(missingCols))
        elif set(xcols).issubset(sft.select_dtypes(include='number').columns) == False:
            missingCols = list( set(xcols) - set(sft.select_dtypes(include='number').columns) )
            raise Exception('some xcols are not numeric: {}'.format(missingCols))
            
        # Reset
        self._reset()
        
        # Get data
        X = sft.loc[:, xcols]
        self.xcols_ = xcols
        
        # Estimate parameters
        self.n_samples_seen_ = X.shape[0]
        if self._do_robust:
            self.centrality_ = X.median(axis=0)
            # self.scale_ = X.mad(axis=0)
            # Pandas no longer supports the .mad() function
            # As a bonus, it never correctly calculated MAD
            # The formula below correctly recapitulates the calculation, but is 
            # a mean of the deviations relative to the mean, instead of median 
            # relative to median - we'll have to fix all that someday, but this
            # is backwards compatible. Follow up with SD-5483
            self.scale_ = np.mean(np.absolute(X - np.mean(X, axis=0)), axis=0)
        else:
            self.centrality_ = X.mean(axis=0)
            self.scale_ = X.std(axis=0)
        
        # TODO: HANDLING OF BINARY DATA
        
        return self
        
    def transform(self, sft):
        # # Fit checks (we are using sklearn style where fitted values end in a _)
        # attrs = [v for v in vars(self) if v.endswith("_") and not v.startswith("__")]
        # if not attrs:
        #     raise Exception('This SftTransformer has not been fitted yet. Pass training data with .fit()')
            
        # Input checks
        if isinstance(sft, pd.DataFrame) == False:
            raise Exception('SFT does not appear to be a pandas data frame.')
        
        # Get data
        X = sft.loc[:, self.xcols_]
        
        # Standardization
        if self._do_center:
            X = X - self.centrality_
        if self._do_rescale:
            X = X / self.scale_
            
         # TODO: HANDLING OF BINARY DATA
         
        return X
    
    def fit_transform(self, sft, xcols):
        return self.fit(sft, xcols).transform(sft)
    
    def inverse_transform(self, X):
        assert X.shape[1]==len(self.xcols_), "Input data must be have {} columns".format(len(self.xcols_))
        
        X = X * self.scale_
        X = X + self.centrality_
        return X
    
    def save(self, filename, allowEmpty=False):
        if (not hasattr(self, "xcols_")) & (not allowEmpty):
            warnings.warn("You should fit the transformer before you save it. If you want to proceed anways, pass allowEmpty=True")
            return
        with open(filename, 'wb+') as pickleFile:
            dill.dump(self.__dict__, pickleFile, protocol=4)
        
    def load(self, filename, overwrite=False):
        if hasattr(self, "xcols_") & (not overwrite):
            warnings.warn("This transformer has already been fit. If you want to proceed anways, pass overwrite=True")
            return
        with open(filename, 'rb+') as pickleFile:
            self.__dict__ = dill.load(pickleFile)
        

def sft_to_xy(sft, xcols, ycol, median_impute=False, standardizeX=False, binarizeY=False, returnScaler=False):
    '''Turn a pandas data frame into X and Y variables for sklearn.'''
    if returnScaler==True:
        assert standardizeX==True, "Only possilbe to return the scaler if standardization is requested"
    if isinstance(sft, pd.DataFrame) and isinstance(xcols, list) and isinstance(ycol, str):
        pass
    elif isinstance(sft, pd.DataFrame) == False:
        try:
            sft = pd.DataFrame(sft)
        except:
            raise Exception('SFT does not appear to be a pandas data frame, and we were unable to coerce it into one.')
    elif isinstance(xcols, list) == False:
        raise Exception('xcols should be a list of strings corresponding with the desired column names')
    elif isinstance(ycol, str)==False:
        if isinstance(ycol, list) and len(ycol)==1:
            ycol = ycol[0]
        if isinstance(ycol, str)==False:
            raise Exception('ycol should be a string (not a list or other type).')
    if ycol in sft:
        if sum(sft[ycol].isna()) > 0:
            warnings.warn('NAs detected in the outcome column, removing rows without a label.')
            sft = sft.loc[-sft[ycol].isna()]
        Y = sft.loc[:, ycol]
        if len(Y.unique()) > 2:
            warnings.warn('Warning: more than two levels detected in outcome variable.')
            print(Y.unique())
        elif binarizeY==True:
            lb = LabelBinarizer()
            Y = lb.fit_transform(Y)
    else:
        raise Exception(str(ycol)+' not found in SFT')  
    if median_impute == True:
        sft = sft.loc[:, xcols].fillna(sft.loc[:, xcols].median())
    if set(xcols).issubset(sft.columns):
        X = sft.loc[:, xcols]
    else:
        warnings.warn("Some feature colnames were not found in the SFT, using only those features that we can find. Missing Features: "+str([cols for cols in xcols if cols not in sft]))
        xcols = [cols for cols in sft if cols in sft and cols in xcols]
        X = sft.loc[:, xcols]
    if standardizeX==True:
        scaler = SftTransformer()
        X = scaler.fit_transform(X, xcols)
        scaler.featureNames = xcols
        if returnScaler==True:
            return X, Y, scaler
    return X, Y
