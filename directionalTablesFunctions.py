# -*- coding: utf-8 -*-
"""
Created on Tue Jul 16 12:24:43 2019

@author: Nathaniel.Delaney-Bu
"""

#%% Imports
from __future__ import division as _division, print_function as _print_function

import os
os.chdir('C:/Users/Nathaniel.Delaney-Bu/Documents/MATLAB/Analysis/Python Functions/AdvAnalytics_pypack')
import pandas as pd
import numpy as np
import qstate_ml_27 as qs
import re
from random import shuffle
from statsmodels.stats import multitest
from scipy.stats import percentileofscore
import scipy.cluster.hierarchy as sch
from scipy.stats import wilcoxon
import warnings


#%% Load data
def loadDataFromExpType( cellIds, expType, mainDir ):
    subfolders = [ re.sub( '\\.', '_', cellId ) for cellId in cellIds[expType] ]
    subfolders = [ re.sub( '-', '_', subfolder ) for subfolder in subfolders ]
    
    appendedData = []
    for subfolder in subfolders:
        singleExperimentWFT = qs.load_sft( mainDir+'/'+subfolder+'/data/'+'summaryTable_healthy.csv' )
        singleExperimentWFTExtra = qs.load_sft( mainDir+'/'+subfolder+'/data/'+'summaryTable.csv' )
        singleExperimentWFTExtra['highSpikerProportion'] = singleExperimentWFTExtra.healthySources
        singleExperimentWFT = pd.merge(left=singleExperimentWFT, right=singleExperimentWFTExtra[['ExperimentID', 'highSpikerProportion']], how='left', on='ExperimentID')
        if expType == 'iso':
            singleExperimentWFT['patientPair'] = singleExperimentWFT.parentalLine        
        appendedData.append(singleExperimentWFT)
    wft = pd.concat(appendedData, axis=0)
    wft = wft.reset_index(drop = True )
    wft['replicateRound'] = wft['CellId'].astype('category').cat.codes+1
    return wft


#%% find consistent differences
def findConsistentDifferences( totalDF, dataCols, replicationCutoff = 3, wilcoxonRankSign = False):
    fxsGroups = totalDF.loc[totalDF.diagnosis=='FXS'].groupby(['patientPair', 'replicateRound']).mean()
    ctrlGroups = totalDF.loc[totalDF.diagnosis=='CTRL'].groupby(['patientPair', 'replicateRound']).mean()
    meanDifferences = fxsGroups - ctrlGroups
    meanDifferences = meanDifferences[dataCols]
    roundSigns = np.sign(meanDifferences)
    replicatedSigns = roundSigns.groupby('patientPair').sum()
    replicatedSignsMatrix = np.mat( replicatedSigns )
    replicatedSignsMatrix[abs(replicatedSignsMatrix) < replicationCutoff] = 0
    replicatedSigns = pd.DataFrame( np.sign(replicatedSignsMatrix), index=replicatedSigns.index, columns=replicatedSigns.columns)
    if wilcoxonRankSign:
        crossRoundMeans = meanDifferences.groupby('patientPair').mean()
        return replicatedSigns, crossRoundMeans
    else:
        return replicatedSigns, []

#%% Sort results
def sortResults( replicatedSigns, desiredOrder, clusterSort = False ):
    plotTable = replicatedSigns.T
    plotTable = plotTable[desiredOrder]
    if clusterSort:
        Y = sch.linkage(plotTable, method='centroid')
        Z = sch.dendrogram(Y, orientation='right')
        index = Z['leaves']
        plotTable = plotTable.iloc[index,:]
    return plotTable

#%% Resampling
def do_shuffle(arr):
    result = arr.copy().values
    shuffle(result)
    return result

def singleResample( totalDF, dataCols, desiredOrder, doBoot = True, doPerm = True, wilcoxonRankSign = False, replicationCutoff = 3 ):
    if doBoot:
        bootDF = totalDF.groupby(['patientPair', 'replicateRound', 'Genotype'], group_keys=False).apply(pd.DataFrame.sample, frac=1, replace=True)
    else:
        bootDF = totalDF
    if doPerm:
        genotypeTable = totalDF[['patientPair', 'Genotype', 'diagnosis']].groupby(['patientPair', 'Genotype']).head(1)
        genotypeTable['diagnosisPerm'] = genotypeTable.groupby(['patientPair'])['diagnosis'].transform(do_shuffle)
        bootDF = pd.merge(left=bootDF, right=genotypeTable[['patientPair', 'Genotype', 'diagnosisPerm']], how='left', on=['patientPair', 'Genotype'])
        bootDF['diagnosis'] = bootDF['diagnosisPerm']
    replicatedSigns, crossRoundMeans = findConsistentDifferences( bootDF, dataCols, replicationCutoff = replicationCutoff, wilcoxonRankSign = wilcoxonRankSign )
    plotTable = sortResults( replicatedSigns, desiredOrder )
    if wilcoxonRankSign:
        crossRoundMeans = sortResults( crossRoundMeans, desiredOrder )
    return plotTable, crossRoundMeans

def iterateResample( totalDF, dataCols, desiredOrder, iterations = 10, doBoot = True, doPerm = True, verbosity = 50, wilcoxonRankSign = False ):
    totalMat = np.full([len(dataCols), iterations], np.nan)
    iterPrint = 1
    for iterIdx in range(iterations):
        if iterIdx % verbosity == 0:
            print( ['Finished '+str(iterIdx)+' of '+str(iterations)])
            iterPrint = iterPrint+1
        plotTable, crossRoundMeans = singleResample( totalDF, dataCols, desiredOrder, doBoot = doBoot, doPerm = doPerm, wilcoxonRankSign = wilcoxonRankSign )
        if wilcoxonRankSign:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                filteredTable = crossRoundMeans.multiply( abs( plotTable ) )
                totalMat[ :, iterIdx] = filteredTable.apply(wilcoxon, axis=1, result_type='expand')[0]
        else:
            totalMat[ :, iterIdx] = plotTable.sum(axis=1)
    totalResults = pd.DataFrame( totalMat, index=dataCols )
    return totalResults
        
def computeSignificance( totalDF, dataCols, desiredOrder, iterations = 100, alphaCutoff = 0.05, doBoot = True, doPerm = True, verbosity = 50, wilcoxonRankSign = False, replicationCutoff = 3  ):
    # real values
    replicatedSigns, crossRoundMeans = findConsistentDifferences( totalDF, dataCols, replicationCutoff = replicationCutoff, wilcoxonRankSign = wilcoxonRankSign )
    plotTable = sortResults( replicatedSigns, desiredOrder, False )
   
    # permutated values
    totalResults = iterateResample( totalDF, dataCols, desiredOrder, iterations = iterations, doBoot = doBoot, doPerm = doPerm, verbosity = verbosity, wilcoxonRankSign = wilcoxonRankSign )
    
    if wilcoxonRankSign:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            crossRoundMeans = sortResults( crossRoundMeans, desiredOrder, False )
            filteredTable = crossRoundMeans.multiply( abs( plotTable ) )
            testStatistics = filteredTable.apply(wilcoxon, axis=1, result_type='expand')[0]
            totalPercentiles = np.array( [ percentileofscore( totalResults.iloc[featureIdx,:], testStatistics[featureIdx], kind='rank' ) for featureIdx in range(len(dataCols)) ] )
    else:
        totalPercentiles = np.array( [ percentileofscore( totalResults.iloc[featureIdx,:], replicatedSigns.sum(axis=0)[featureIdx], kind='rank' ) for featureIdx in range(len(dataCols)) ] )
    totalPercentiles[ totalPercentiles > 50 ] = 100 - totalPercentiles[ totalPercentiles > 50 ]
    plotTable['p_total'] = totalPercentiles/100.
    plotTable['p_total_fdrcorrected'] = multitest.multipletests( plotTable.p_total, method = 'fdr_bh' )[1]
    plotTable['p_total_hscorrected'] = multitest.multipletests( plotTable.p_total, method = 'holm-sidak' )[1]
    return plotTable

