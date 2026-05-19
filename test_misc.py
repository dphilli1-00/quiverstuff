# -*- coding: utf-8 -*-
"""
Created on Thu Nov 21 16:46:09 2019

@author: Nathaniel.Delaney-Bu
"""

import os
import warnings

import numpy as np
import pandas as pd

from qstate_ml import misc


#%% Make Test Class
class LoaderClass():
    
    def __init__(self, fileName = 'testDF', fileType='csv'):
        print('Loading '+fileType+' for testing.\n')
        self.testDFFolder = os.path.join("S:", "SoftwareTesting", "testQSAAP", "testGetSFT")
        self.testDFName = fileName
        self.fileType = fileType
        if fileType=='zip':
            self.testdf = misc.io_ZipTable.ReadTableFromZip( os.path.join( self.testDFFolder, self.testDFName + '.' + fileType ) )
        else:
            self.testdf = misc.get_sft.load_sft( os.path.join( self.testDFFolder, self.testDFName + '.' + fileType ) )

    def test_df_types(self):
        print('Testing data types')
        df = self.testdf
        assert isinstance(df, pd.DataFrame)
        assert isinstance( df.number1, pd.Series )
        assert df.number1.dtype == 'float'
        assert isinstance( df.numWithNA1, pd.Series )
        assert df.numWithNA1.dtype == 'float'
        assert df.empty1.dtype == 'float'
    
    def test_df_size(self):
        print('Testing data size')
        df = self.testdf
        assert df.columns.size==25
        assert len(df)==29
        
    def test_df_names(self):
        print('Testing data column names parsing')
        df = self.testdf
        assert df.columns[14] == 'Unnamed: 14'
        assert df.columns[23] == 'duplicate'
        assert df.columns[24] == 'duplicate.1'
        
    def test_df_NA(self):   
        print('Testing missing data parsing')
        df = self.testdf
        assert df.number1.isna().sum() == 0
        assert df.string1.isna().sum() == 0
        assert df.percent1.isna().sum() == 0
        assert df.duplicate.isna().sum() == 0
        assert df.numWithNA1.isna().sum() == 10
        assert df.empty1.isna().sum() == 29
    
    def test_all_load(self):
        self.test_df_types()
        self.test_df_size()
        self.test_df_names()
        self.test_df_NA()
        
    def test_df_userdata(self):
        print('Testing zipped UserData recovery')
        df = self.testdf
        assert [key for key in df.attrs['UserData'].keys()] == ['testInt', 'testStr', 'testList']
        UserData = df.attrs['UserData']
        assert isinstance( UserData['testInt'], int )
        assert isinstance( UserData['testStr'], str )
        assert isinstance( UserData['testList'], list )
    
    def test_cleaning(self):
        print('Testing data cleaning')
        cleanedDF = misc.get_sft.clean_sft( self.testdf )
        assert 'plate_unique' in cleanedDF.columns
        assert 'well_unique' in cleanedDF.columns
        assert 'fov_unique' in cleanedDF.columns
        assert 'source_unique' not in cleanedDF.columns
        sampleCol = cleanedDF.sample(1)
        assert sampleCol.CellId.to_string(index=False) + '_plate' + sampleCol.PlateId.to_string(index=False) == sampleCol.plate_unique.to_string(index=False)
        assert (sampleCol.plate_unique+'_'+'well'+sampleCol.WellDescription).to_string(index=False) == sampleCol.well_unique.to_string(index=False)
    
    def test_xy(self, xcols, ycol):
        df = self.testdf
        [X, Y] = misc.get_sft.sft_to_xy( df, xcols, ycol )
        
        # Test shape
        assert X.shape == (len(df), len(xcols))
        assert Y.shape == (len(df),)
        
        # Test equivalence
        assert all( X[xcols[1]] == df[xcols[1]] )
        
        # Test binerizer
        [X2, Y2] = misc.get_sft.sft_to_xy( df, xcols, ycol, binarizeY=True )
        assert Y2.shape == (len(df),1)
        assert len( Y[[bool(x) for x in Y2==0]].unique() ) == 1 #checks that int matches label strings
        if len(Y.unique())>1:
            assert len( Y[[bool(x) for x in Y2==1]].unique() ) == 1 #checks that int matches label strings
        
        # Test median imputation
        rowsWithMissingData = df[xcols].isna().any(axis=1)
        if not any(rowsWithMissingData):
            rowsWithMissingData = df.sample(3).index.tolist()
        df.loc[rowsWithMissingData, xcols] = None
        colMedians = df[xcols].median()
        [X3, Y3] = misc.get_sft.sft_to_xy( df, xcols, ycol, median_impute=True )
        assert all( X3.loc[rowsWithMissingData].mode() == colMedians )
        
        # Test standardization
        [X4, Y4] = misc.get_sft.sft_to_xy( df, xcols, ycol, standardizeX=False )
        [X5, Y5] = misc.get_sft.sft_to_xy( df, xcols, ycol, standardizeX=True )
        for colIdx, colName in enumerate( xcols ):
            backtranslation = X5[colName]*X4[colName].std() + X4[colName].mean()
            assert (X4[colName] - backtranslation).mean() < 1e-10
        

#%% Run loader tests  
def test_csv():
    print('Testing csv loading')
    csvLoader = LoaderClass(fileType = 'csv')
    csvLoader.test_all_load()
    
def test_xls():
    print('Testing xls loading')
    xlsLoader = LoaderClass(fileType = 'xls')
    xlsLoader.test_all_load()
    
def test_xlsx():
    print('Testing xlsx loading')
    xlsxLoader = LoaderClass(fileType = 'xlsx')
    xlsxLoader.test_all_load()

def test_cleaning():
    print('Testing sft cleaning')
    sftLoader = LoaderClass(fileName='testSFT', fileType = 'csv')
    sftLoader.test_cleaning()

def test_xy():
    print('Testing sft to XY')
    sftLoader = LoaderClass(fileName='testSFT', fileType = 'csv')
    xcols=['Frequency5', 'Frequency6', 'Frequency7']
    ycol = 'ScopeName'
    sftLoader.test_xy(xcols, ycol)
    
def test_zip_read():
    print('Testing ReadTableFromZip')
    zipLoader = LoaderClass(fileType = 'zip')
    zipLoader.test_all_load()
    zipLoader.test_df_userdata()
    
def test_zip_write():
    print('Testing read/write to zip using complex SFT')
    zipLoader = LoaderClass(fileName='testDFP_SFT', fileType = 'zip')
    initialSFT = zipLoader.testdf
    misc.io_ZipTable.WriteTableToZip(initialSFT, os.path.join( zipLoader.testDFFolder, zipLoader.testDFName + '_temp.zip' ), overwriteExistingFiles=True )
    loadedSFT = misc.io_ZipTable.ReadTableFromZip( os.path.join( zipLoader.testDFFolder, zipLoader.testDFName + '_temp.zip' ) )
    assert initialSFT.attrs['UserData'] == loadedSFT.attrs['UserData']
    equivalentIndFields = initialSFT[initialSFT.attrs['UserData']['independentFeatures']] == loadedSFT[loadedSFT.attrs['UserData']['independentFeatures']]
    assert all(equivalentIndFields.mean() == 1)
    differenceDepFields = initialSFT[initialSFT.attrs['UserData']['dependentFeatures']] - loadedSFT[loadedSFT.attrs['UserData']['dependentFeatures']]
    assert all( abs(differenceDepFields) < 10e-14 )
    
def test_subtractPlateControls_mean():
    print('Testing plate control subtraction')
    zipLoader = LoaderClass(fileName='testDFP_SFT', fileType = 'zip')
    initialSFT = zipLoader.testdf
    initialSFT = misc.get_sft.clean_sft( initialSFT )
    xcols=['SC_2_frequency', 'SC_3_frequency', 'SC_4_frequency', 'SC_6_frequency']
    misc.get_sft.subtractPlateControls( initialSFT, xcols, 
                          wellTypeColumn = 'screeningWellContents', negativeControlLabels = 'negative', 
                          addMeanOfPlates = True)
    assert all( initialSFT.loc[initialSFT.screeningWellContents.isin(['negative'])].groupby('plate_unique')[xcols].mean().var() < 1e-10 ) # negative controls are aligned across plates
    assert all( initialSFT.loc[initialSFT.screeningWellContents.isin(['positive'])].groupby('plate_unique')[xcols].mean().var() > 1e-10 ) # positive controls are still different across plates
    assert all( initialSFT.loc[initialSFT.screeningWellContents.isin(['negative'])].groupby('plate_unique')[['SC_1_frequency','SC_5_frequency']].mean().var() > 1e-10 ) # negative controls not part of xcols were not adjusted
    
def test_subtractPlateControls_mixed():
    print('Testing plate control subtraction')
    zipLoader = LoaderClass(fileName='testDFP_SFT', fileType = 'zip')
    initialSFT = zipLoader.testdf
    initialSFT = misc.get_sft.clean_sft( initialSFT )
    xcols=['SC_2_frequency', 'SC_3_frequency', 'SC_4_frequency', 'SC_6_frequency']
    initialPlateMeans = initialSFT.loc[initialSFT.screeningWellContents.isin(['negative'])].groupby('plate_unique')[xcols].mean()
    misc.get_sft.subtractPlateControls( initialSFT, xcols, 
                          wellTypeColumn = 'screeningWellContents', negativeControlLabels = 'negative', 
                          addMeanOfPlates = True, plateEstimator='mixed')
    assert all( initialPlateMeans.var() >= initialSFT.loc[initialSFT.screeningWellContents.isin(['negative'])].groupby('plate_unique')[xcols].mean().var() ) # plate correction decreased the variance
    assert all( (initialPlateMeans-initialPlateMeans.mean()).abs() - 
                (initialSFT.loc[initialSFT.screeningWellContents.isin(['negative'])].groupby('plate_unique')[xcols].mean() - initialPlateMeans.mean()).abs() > 0) # every plate shows shrinkage in the plate estimand
    assert all( initialSFT.loc[initialSFT.screeningWellContents.isin(['positive'])].groupby('plate_unique')[xcols].mean().var() > 1e-10 ) # positive controls are still different across plates
    assert all( initialSFT.loc[initialSFT.screeningWellContents.isin(['negative'])].groupby('plate_unique')[['SC_1_frequency','SC_5_frequency']].mean().var() > 1e-10 ) # negative controls not part of xcols were not adjusted
    

def test_SftTransformer():
    print('Testing plate control subtraction')
    zipLoader = LoaderClass(fileName='testDFP_SFT', fileType = 'zip')
    initialSFT = zipLoader.testdf
    initialSFT = misc.get_sft.clean_sft( initialSFT )
    xcols=['SC_2_frequency', 'SC_3_frequency', 'SC_4_frequency', 'SC_6_frequency']
    postFitAttributes = ['n_samples_seen_', 'centrality_', 'scale_', 'xcols_']
    savedFile = os.path.join( zipLoader.testDFFolder, zipLoader.testDFName + '_temp.pkl' )
    # Mean/SD
    zTransformer = misc.get_sft.SftTransformer(_do_robust=False)
    assert all( [attribute not in dir( zTransformer ) for attribute in postFitAttributes] ) # none of the post-fit attributes are populated yet
    with warnings.catch_warnings(record=True) as w:
        # Not fit yet, should throw a warning
        zTransformer.save(savedFile)
        assert len(w) == 1
    zTransformer.fit(initialSFT, xcols)
    assert all( [attribute in dir( zTransformer ) for attribute in postFitAttributes] ) # all of the post-fit attributes are populated
    assert zTransformer.xcols_ == xcols
    zTransformer.n_samples_seen_ == len(initialSFT) #n samples is the data frame length
    assert all( zTransformer.centrality_ == initialSFT[xcols].mean() ) #centrality is the mean
    assert all( zTransformer.scale_ == initialSFT[xcols].std() ) #scale is the sd
    X = zTransformer.transform(initialSFT) 
    assert all( ( X - (initialSFT[xcols] - initialSFT[xcols].mean())/initialSFT[xcols].std() ).max() < 1e-10 ) # correctly does z transformation
    assert all( ( zTransformer.inverse_transform(X) - initialSFT[xcols] ).max() < 1e-10 ) # correctly does back-transformation
    zTransformer.save(savedFile)
    with warnings.catch_warnings(record=True) as w:
        # Already fit, should throw a warning
        zTransformer.load(savedFile)
        assert len(w) == 1
    zTransformer._reset()
    assert all( [attribute not in dir( zTransformer ) for attribute in postFitAttributes] ) # post-fit attributes are cleared
    zTransformer.load(savedFile)
    assert all( [attribute in dir( zTransformer ) for attribute in postFitAttributes] ) # all of the post-fit attributes have been reloaded
    assert all( X == zTransformer.transform(initialSFT) ) # get the same transformation after a save/load cycle
    # Robust
    zTransformer = misc.get_sft.SftTransformer(_do_robust=True)
    assert all( [attribute not in dir( zTransformer ) for attribute in postFitAttributes] ) # none of the post-fit attributes are populated yet
    zTransformer.fit(initialSFT, xcols)
    assert all( [attribute in dir( zTransformer ) for attribute in postFitAttributes] ) # all of the post-fit attributes are populated
    assert all( zTransformer.centrality_ == initialSFT[xcols].median() ) #centrality is the median
    refScale = np.mean(np.absolute(initialSFT[xcols] - np.mean(initialSFT[xcols], axis=0)), axis=0)
    assert all( zTransformer.scale_ == refScale ) #scale is the mad, but pandas computes MAD incorrectly - see SD-5483
    