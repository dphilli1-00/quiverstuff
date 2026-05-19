# -*- coding: utf-8 -*-
"""
Created on Fri Nov 22 11:41:48 2019

@author: Nathaniel.Delaney-Bu
"""

import unittest
from qstate_ml import feature_selection, misc
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelBinarizer

#%% Make Test Class
class LoaderClass():
    
    def __init__(self, fileName = 'testDF', fileType='csv'):
        print('Loading '+fileType+' for testing.\n')
        self.testDFFolder = os.path.join("S:", "SoftwareTesting", "testQSAAP", "testGetSFT")
        self.testDFName = fileName
        self.fileType = fileType
        self.testdf = misc.get_sft.load_sft( os.path.join( self.testDFFolder, self.testDFName + '.' + fileType ) )
    
    def test_lasso(self, xcols, ycol):
        df = self.testdf
        
        # check that it runs
        results1 = feature_selection.glm_featurerank.lasso_featrank(df, xcols, ycol)
        assert results1.shape == (len(xcols), 3)
        
        # check that the control of C works
        results2 = feature_selection.glm_featurerank.lasso_featrank(df, xcols, ycol, C=0.01)
        assert results2['Importance'].mean() < results1['Importance'].mean()
        
        # check that it finds a high-signal spike-in
        df['ycolSpike'] = LabelBinarizer().fit_transform(df[ycol]).ravel()
        df['ycolSpike'] = df['ycolSpike']+np.random.normal(0,0.1,len(df['ycolSpike']))
        xcolsWithSpike = xcols+ ['ycolSpike']
        results3 = feature_selection.glm_featurerank.lasso_featrank(df, xcolsWithSpike, ycol)
        spikeImportance = results3.loc[results3.Features=='ycolSpike','Importance']
        otherImportance = results3.loc[results3.Features!='ycolSpike','Importance'].mean()
        assert all( spikeImportance > otherImportance )
        
        # check celer toggle
        results4 = feature_selection.glm_featurerank.lasso_featrank(df, xcols, ycol, celer_algorithm=True)
        assert results4.shape == (len(xcols), 3)
        
    def test_lasso_adaptive(self, xcols, ycol):
        df = self.testdf
        
        # test outputs
        rankings = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='rankings')
        assert rankings.shape == (len(xcols), 3)
        params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='params')
        assert params.size==1
        rankings, params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='both')
        assert rankings.shape == (len(xcols), 3)
        assert params.size==1
        
        # test solver
        params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='params', solver='saga')
        params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='params', solver='liblinear')
        
        # test cross_val_folds
        params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='params', cross_val_folds=2)
        params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='params', cross_val_folds=20)
        
        # test multithreading
        params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='params', cross_val_folds=20, multithread_cores=2)
        
        # test alternative optimization methods
        params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='params', optimization_metric='explained_variance')
        params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='params', optimization_metric='neg_log_loss')
        params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='params', optimization_metric='mutual_info_score')
        params = feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, output='params', optimization_metric='roc_auc')       
        
    def test_enet(self, xcols, ycol):
        df = self.testdf
        
        # check that it runs
        results1 = feature_selection.glm_featurerank.enet_featrank(df, xcols, ycol)
        assert results1.shape == (len(xcols), 3)
        
        # check that the control of alpha works
        results2 = feature_selection.glm_featurerank.enet_featrank(df, xcols, ycol, alpha=0.001)
        assert results2['Importance'].mean() > results1['Importance'].mean()
        
        # check that it finds a high-signal spike-in
        df['ycolSpike'] = LabelBinarizer().fit_transform(df[ycol]).ravel()
        df['ycolSpike'] = df['ycolSpike']+np.random.normal(0,0.1,len(df['ycolSpike']))
        xcolsWithSpike = xcols+ ['ycolSpike']
        results3 = feature_selection.glm_featurerank.enet_featrank(df, xcolsWithSpike, ycol)
        spikeImportance = results3.loc[results3.Features=='ycolSpike','Importance']
        otherImportance = results3.loc[results3.Features!='ycolSpike','Importance'].mean()
        assert all( spikeImportance > otherImportance )
        
        # check l1_ratio
        results4 = feature_selection.glm_featurerank.enet_featrank(df, xcols, ycol, l1_ratio=0.01)
        assert results4.shape == (len(xcols), 3)
        assert results4['Importance'].mean() > results1['Importance'].mean()
        
    def test_enet_cv(self, xcols, ycol):
        df = self.testdf
        
        # test outputs
        rankings = feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, output='rankings')
        assert rankings.shape == (len(xcols), 3)
        params = feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, output='params')
        assert type(params)==dict
        assert ['alpha', 'l1_ratio'] == list(params.keys())
        rankings, params = feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, output='both')
        assert rankings.shape == (len(xcols), 3)
        assert type(params)==dict
        assert ['alpha', 'l1_ratio'] == list(params.keys())
        
        # test cross_val_folds
        params = feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, output='params', cross_val_folds=2)
        params = feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, output='params', cross_val_folds=10)
        
        # test multithreading
        params = feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, output='params', cross_val_folds=4, multithread_cores=2)
        
        # test alternative optimization methods
        params = feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, output='params', optimization_metric='explained_variance')
        params = feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, output='params', optimization_metric='neg_log_loss')
        params = feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, output='params', optimization_metric='mutual_info_score')
        params = feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, output='params', optimization_metric='roc_auc')

    
    def test_glm_plotting(self, xcols, ycol):
        df = self.testdf
        
        # check lasso plotting
        feature_selection.glm_featurerank.lasso_featrank(df, xcols, ycol, plot=True)
                
        # test adaptive cv plotting
        feature_selection.glm_featurerank.lasso_adaptive_cv(df, xcols, ycol, plot=True)
        
        # check enet plotting
        feature_selection.glm_featurerank.enet_featrank(df, xcols, ycol, plot=True) 
        
        # test enet cv plotting
        feature_selection.glm_featurerank.enet_cv(df, xcols, ycol, plot=True)

#%% Run GLM tests  
def test_lasso():
    print('Testing lasso')
    sftLoader = LoaderClass(fileName='testSFT', fileType = 'csv')
    xcols=['Frequency5', 'Frequency6', 'Frequency7']
    ycol = 'ScopeName'
    sftLoader.test_lasso(xcols, ycol)

def test_lassocv():
    print('Testing sft to XY')
    sftLoader = LoaderClass(fileName='testSFT', fileType = 'csv')
    xcols=['Frequency5', 'Frequency6', 'Frequency7']
    ycol = 'ScopeName'
    sftLoader.test_lasso_adaptive(xcols, ycol)
    
def test_enet():
    print('Testing enet')
    sftLoader = LoaderClass(fileName='testSFT', fileType = 'csv')
    xcols=['Frequency5', 'Frequency6', 'Frequency7']
    ycol = 'ScopeName'
    sftLoader.test_enet(xcols, ycol)   

def test_enetcv():
    print('Testing enet cross validation')
    sftLoader = LoaderClass(fileName='testSFT', fileType = 'csv')
    xcols=['Frequency5', 'Frequency6', 'Frequency7']
    ycol = 'ScopeName'
    sftLoader.test_enet_cv(xcols, ycol)     

def test_glm_plotting(auto=True):
    if auto:
        raise unittest.SkipTest('Skipping plot tests so nose2 will not pause. Set auto=False if running manually')
    print('Testing plotting')
    sftLoader = LoaderClass(fileName='testSFT', fileType = 'csv')
    xcols=['Frequency5', 'Frequency6', 'Frequency7']
    ycol = 'ScopeName'
    sftLoader.test_glm_plotting(xcols, ycol)     
    
# test_lasso()
# test_lassocv()
# test_enet()
# test_enetcv()
# test_glm_plotting()