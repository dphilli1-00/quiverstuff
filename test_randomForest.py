# -*- coding: utf-8 -*-
"""
Created on Fri Nov 22 14:12:42 2019

@author: Nathaniel.Delaney-Bu
"""

import unittest
from qstate_ml import feature_selection, misc
import os

#%% Make Test Class

class LoaderClass():
    
    def __init__(self, fileName = 'testSFT', fileType='csv'):
        print('Loading '+fileType+' for testing.\n')
        self.testDFFolder = os.path.join("S:", "SoftwareTesting", "testQSAAP", "testGetSFT")
        self.testDFName = fileName
        self.fileType = fileType
        self.testdf = misc.get_sft.load_sft( os.path.join( self.testDFFolder, self.testDFName + '.' + fileType ) )
    
    def test_params(self, xcols, ycol ):
        df = self.testdf
        
        # check the vanilla case
        print('Test parameter loading for random forest.\n')
        rf_params = feature_selection.randomforest_featurerank.rf_default_params(for_cv = False)
        assert type(rf_params)==dict
        assert 'n_estimators' in list(rf_params.keys())
        assert 'criterion' in list(rf_params.keys())
        assert 'oob_score' in list(rf_params.keys())
        assert type(rf_params['random_state']) == int
        
        # feed default params into random forest
        feature_selection.randomforest_featurerank.rf_featrank(df, xcols, ycol, rf_params=rf_params)
        
        # check the cv case
        print('Test parameter loading for cross validation of random forests.\n')
        rf_params = feature_selection.randomforest_featurerank.rf_default_params(for_cv = True)
        assert type(rf_params)==dict
        assert 'n_estimators' in list(rf_params.keys())
        assert 'criterion' in list(rf_params.keys())
        assert 'oob_score' not in list(rf_params.keys())
        assert type(rf_params['random_state']) == list
        
        # feed into the cv case
        rf_params['criterion'] = ['gini', 'entropy']
        feature_selection.randomforest_featurerank.rf_cv(df, xcols, ycol, rf_params=rf_params)
    
    def test_rf(self, xcols, ycol):
        df = self.testdf
        
        # Change the parameters so this goes faster.
        rf_params = feature_selection.randomforest_featurerank.rf_default_params(for_cv = False)
        rf_params['n_estimators'] = 200
        rf_params['max_depth'] = 5
        rf_params['min_samples_split'] = 5
        
        # check the different scoring methods
        print('Check gini, entropy, and shap importance metrics.\n')
        rf_params['criterion'] = 'gini'
        feature_selection.randomforest_featurerank.rf_featrank(df, xcols, ycol, rf_params=rf_params)
        
        rf_params['criterion'] = 'entropy'
        feature_selection.randomforest_featurerank.rf_featrank(df, xcols, ycol, rf_params=rf_params)
        
        rf_params['criterion'] = 'shap'
        feature_selection.randomforest_featurerank.rf_featrank(df, xcols, ycol, rf_params=rf_params)
        
        # test multithreading
        print('Test multithreading random forests.\n')
        feature_selection.randomforest_featurerank.rf_featrank(df, xcols, ycol, rf_params='Default', multithread_cores = 2)

    
    def test_rf_plotting(self, xcols, ycol):
        # test plots
        print('Test plotting random forests.\n')
        feature_selection.randomforest_featurerank.rf_featrank(self.testdf, xcols, ycol, plot = True)
    
#%% Run randForest tests  
def test_params():
    print('Testing randomForest parameter loading')
    sftLoader = LoaderClass(fileName='testSFT', fileType = 'csv')
    xcols={'startswith' : 'Frequency'} 
    ycol = 'ScopeName'
    sftLoader.test_params(xcols, ycol)
    
def test_rf():
    print('Testing randomForest algorithm')
    sftLoader = LoaderClass(fileName='testSFT', fileType = 'csv')
    xcols={'startswith' : 'Frequency'} 
    ycol = 'ScopeName'
    sftLoader.test_rf(xcols, ycol)
    
def test_rf_plotting(auto=True):
    if auto:
        raise unittest.SkipTest('Skipping plot tests so nose2 will not pause. Set auto=False if running manually')
    sftLoader = LoaderClass(fileName='testSFT', fileType = 'csv')
    xcols={'startswith' : 'Frequency'} 
    ycol = 'ScopeName'
    sftLoader.test_rf(xcols, ycol)
    