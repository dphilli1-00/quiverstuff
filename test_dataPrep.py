# -*- coding: utf-8 -*-
"""
Created on Fri Feb  5 11:00:57 2021

@author: Nate
"""

import unittest
from qstate_ml import misc, Dfp
import os
import pandas as pd
import numpy as np

#%% Make Test Class
class LoaderClass():
    '''A class for retrieving test data from the SoftwareTesting folder on 
    the Internal drive. Each test calls the appropriate file so it is loaded fresh
    for that test. The default data file is "testDFP_SFT", which is saved in three
    formats (zip, csv, excel) but contains identical data, used in other unit 
    tests.'''
    def __init__(self, fileName = 'testDFP_SFT', fileType='zip', fromParts=False):
        print('Loading '+fileType+' for testing.\n')
        self.testDFFolder = os.path.join("S:", "SoftwareTesting", "testQSAAP", "testGetSFT")
        self.testDFName = fileName
        self.fileType = fileType
        if fromParts:
            self.testdf = Dfp.loadTableFromParts( self.testDFFolder, filePattern = self.testDFName, fileType='.zip' )
        elif fileType=='zip':
            self.testdf = misc.io_ZipTable.ReadTableFromZip( os.path.join( self.testDFFolder, self.testDFName + '.' + fileType ) )
        else:
            self.testdf = misc.get_sft.load_sft( os.path.join( self.testDFFolder, self.testDFName + '.' + fileType ) )
            
            

#%% Run tests
def test_loadTableFromParts():
    '''Test Dfp.loadTableFromParts by asking the loader for fromParts=True.
    Assert that it returned the correct type, concatenated data rows, and
    has the right number of plates in the assumbled table.'''
    loader = LoaderClass(fileName='wellTable', fileType='zip', fromParts=True)
    assert isinstance(loader.testdf, pd.DataFrame) # constructs the correct object type
    assert loader.testdf.DishId.unique().size == 18 # there are three imaging days for a total of 18 plates
    assert loader.testdf.shape[1] < 1000 #we're concatenating the columns, not adding new ones for each table.
    
def test_addRelativeToControlValues():
    '''Tests  Dfp.addRelativeToControlValues(), which should construct new features
    such that the average level in the positive controls is a "1".'''
    csvLoader = LoaderClass(fileType = 'zip')
    sft = misc.get_sft.clean_sft( csvLoader.testdf )
    sft = Dfp.addRelativeToControlValues(sft)
    assert 'cellsPerGroupRelative' in sft.columns # made the right column
    assert 'cellsPerGroup' in sft.columns # old column is still there
    assert np.abs( 1 - sft.loc[sft.screeningWellContents=='negative', 'cellsPerGroupRelative'].mean() ) < 1e-10 #negative controls are approximately mean=1

def test_getStandardXcols():
    '''Tests Dfp.dataPrep.getStandardXcols(). Goes measure type by measure type
    to test that inclusion or removal of those columns is working as intended.'''
    # For most of these tests, removeRedundant is set to false for speed
    zipLoader = LoaderClass(fileType = 'zip')
    featureTable = zipLoader.testdf
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeRedundant=False) 
    assert 200 < len(xCols) #correctly getting the fields from the metadata
    # Quality
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, includeQuality=True, removeRedundant=False)
    assert 'somaArea' in xCols
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, includeQuality=False, removeRedundant=False)
    assert 'somaArea' not in xCols
    # Low Variance
    featureTable['noVar'] = 1
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeNoVar=True, removeRedundant=False, extraCandidates=['noVar'])
    assert 'noVar' not in xCols
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeNoVar=False, removeRedundant=False, extraCandidates=['noVar'])
    assert 'noVar' in xCols
    # DB Spont
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeDbSpont=True, removeRedundant=False)
    assert 'SC_Spontaneous_ahp' not in xCols
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeDbSpont=False, removeRedundant=False)
    assert 'SC_Spontaneous_ahp' in xCols
    # Optical
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeOptical=True, removeRedundant=False)
    assert 'brightness' not in xCols
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeOptical=False, removeRedundant=False)
    assert 'brightness' in xCols
    # Location
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeLocation=True, removeRedundant=False)
    assert 'somaCenterX' not in xCols
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeLocation=False, removeRedundant=False)
    assert 'somaCenterX' in xCols
    # First
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeFirst=True, removeRedundant=False)
    assert 'SC_2_ahp_First' not in xCols
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeFirst=False, removeRedundant=False)
    assert 'SC_2_ahp_First' in xCols
    # Follow
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeFollow=True, removeRedundant=False)
    assert 'SC_2_ahp_Follow' not in xCols
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeFollow=False, removeRedundant=False)
    assert 'SC_2_ahp_Follow' in xCols
    # AllStim
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeAllStim=True, removeRedundant=False)
    assert 'SC_AllStim_ahp' not in xCols
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeAllStim=False, removeRedundant=False)
    assert 'SC_AllStim_ahp' in xCols
    # Correlated columns
    featureTable['corCol1'] = range(len(featureTable))
    featureTable['corCol2'] = featureTable['corCol1']*2 #linear transform, retains correlation
    featureTable['corCol3'] = featureTable['corCol1']*-2 #negative transform, retains negative correlation
    featureTable['corCol4'] = np.sqrt(featureTable['corCol1'])-featureTable['corCol1']/(np.exp(featureTable['corCol1']/1000)+2) #nonlinear transform, correlated but not as much
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeRedundant=False, startingCandidates=['corCol1', 'corCol2', 'corCol3', 'corCol4'])
    assert len(xCols)==4 #nothing removed
    xCols = Dfp.dataPrep.getStandardXcols(featureTable, removeRedundant=True, startingCandidates=['corCol1', 'corCol2', 'corCol3', 'corCol4'])
    assert 'corCol1' not in xCols  #correlated column removed
    
def test_markBadRows():
    '''Tests Dfp.markBadRows(). Loads standard data simply to provide a canvas for 
    the tests, but then overwrites specific values to things that should trigger
    a rejection (ground truth is known), then checks to ensure that it does.'''
    zipLoader = LoaderClass(fileType = 'zip')
    sft = misc.get_sft.clean_sft( zipLoader.testdf )
    xCols = Dfp.dataPrep.getStandardXcols(sft, removeRedundant=False)
    sft.loc[1,:] = np.nan
    sft.loc[2,'cellsPerGroup'] = 1
    Dfp.markBadRows(sft,xCols)
    assert sft.loc[1,'badRow']==1 #nan checker works
    assert sft.loc[2,'badRow']==1 #source count checker works
    