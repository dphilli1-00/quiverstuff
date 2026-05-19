# -*- coding: utf-8 -*-
"""
Created on Tue Jul  22 11:39

@author: Nathaniel.Delaney-Busch
"""
#%% Imports
from __future__ import division as _division, print_function as _print_function

import os
import sys
sys.path.append('C:/Users/Nathaniel.Delaney-Bu/Documents/MATLAB/Analysis/Python Functions/AdvAnalytics_pypack')
sys.path.append('T:/Users/nate.delaneybusch/Projects/VFX/Summer2019Phenotyping/Results/directionalTables')
import pandas as pd
import numpy as np
import qstate_ml_27 as qs
import re
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import SparsePCA, PCA
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, GridSearchCV
from sklearn.metrics import f1_score
import pycm

import matplotlib.pyplot as plt
import seaborn as sns

from directionalTablesFunctions import loadDataFromExpType, findConsistentDifferences, sortResults, do_shuffle, singleResample, iterateResample, computeSignificance


#%% Variables and Settings

# What to use for train vs test?
trainingSet = 'Isogenic'

# Folder locations
mainDir = 'T:/Users/nate.delaneybusch/Projects/VFX/Summer2019Phenotyping/Results/';
resultsSubfolder = 'NGN2_DIV30'
cellIds = {'iso': ['VFX-111.01', 'VFX-115.01', 'VFX-119.01'], 'patient': ['VFX-109.01', 'VFX-113.01', 'VFX-117.01'] }

sigmaOutlier = 6
genotypeToRemove = ['010-B', '009-B']

scoreCutoff = 0.5

l1_rs = [0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.94, 0.96, 0.98, 0.99]
alphas = [0.01, 0.03, 0.1, 0.3, 1, 10, 100]
testTolerance = 0.015

alphaCutoff = 0.05


#%% Load data
isoDF = loadDataFromExpType( cellIds, 'iso', mainDir )
patDFraw = loadDataFromExpType( cellIds, 'patient', mainDir )
patDF = patDFraw[~patDFraw.Genotype.isin(genotypeToRemove)]
patDF.reset_index(drop=True, inplace=True)

# Prepare folder
if not os.path.isdir(mainDir + resultsSubfolder):
    os.mkdir( mainDir + resultsSubfolder )
    os.mkdir( mainDir + resultsSubfolder + '/reducedRepresentation' )
    os.mkdir( mainDir + resultsSubfolder + '/directionTable' )
    os.mkdir( mainDir + resultsSubfolder + '/' + trainingSet + 'Train')

# Load data cols
subfolders = [ re.sub( '\\.', '_', cellId ) for cellId in cellIds['iso'] ]
subfolders = [ re.sub( '-', '_', subfolder ) for subfolder in subfolders ]
dataCols = pd.read_csv( mainDir+'/'+'reducedRepresentations/colList_well.csv' )
dataCols.to_csv( mainDir + resultsSubfolder + '/colList_well.csv' )
dataCols = list(dataCols.Var1)
dataCols = [col for col in dataCols if col !='healthySources']
dataCols.append('highSpikerProportion')

#%% Do PCA
pickledScaler = pickle.load( open( mainDir + '/reducedRepresentations' + '/sparsePCA/zScalerPickle.p') )
pickledModel = pickle.load( open( mainDir + '/reducedRepresentations' + '/sparsePCA/sparsePCAModel.p') )

pcaCols = ['sPCA_1', 'sPCA_2', 'sPCA_3', 'sPCA_4', 'sPCA_5', 'sPCA_6', 'sPCA_7', 'sPCA_8', 'sPCA_9', 'sPCA_10']

pcaCoefs = pd.DataFrame( pickledModel.components_, columns=dataCols ).transpose()
easyRead = pcaCoefs[ pcaCoefs > 0.05 ]
easyRead.to_csv( mainDir + resultsSubfolder + '/reducedRepresentation/sPCAWeights.csv' )


# Isogenic --------------------------------------------------------------------
X_iso, Y_iso = qs.sft_to_xy( isoDF, dataCols, 'diagnosis', median_impute = True, standardizeX = False)
X_iso_all_z = pickledScaler.transform(X_iso)
componentScores_all = pickledModel.transform(X_iso_all_z)
componentScoresDataFrame = pd.DataFrame( componentScores_all, columns = pcaCols )
isoDF = pd.concat( [isoDF, componentScoresDataFrame], axis=1 )

## Plot FXS vs CTRL
reds = Y_iso=='FXS'
blues = Y_iso=='CTRL'
plt.figure()
plt.scatter( componentScores_all[reds, 0], componentScores_all[reds, 2], c="red" )
plt.scatter( componentScores_all[blues, 0], componentScores_all[blues, 2], c="blue" )
plt.gca().legend(labels=['FXS', 'CTRL'])
plt.gcf().set_size_inches(9,6)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/iso_fxsMain_sPCA1_sPCA3.png')

## Plot rounds
purples = isoDF.CellId==cellIds['iso'][0]
blues = isoDF.CellId==cellIds['iso'][1]
greens = isoDF.CellId==cellIds['iso'][2]
plt.figure()
plt.scatter( componentScores_all[purples, 0], componentScores_all[purples, 2], c="purple" )
plt.scatter( componentScores_all[blues, 0], componentScores_all[blues, 2], c="blue" )
plt.scatter( componentScores_all[greens, 0], componentScores_all[greens, 2], c="green" )
plt.gca().legend(labels=['round 1', 'round 2', 'round 3'])
plt.gcf().set_size_inches(9,6)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/iso_rounds_sPCA1_sPCA3.png')

## Plot cell types across rounds
sns.set()
my_pal = {"FXS": "r", "CTRL": "b"}
sns.relplot(x="sPCA_1", y="sPCA_3", row="CellId",
            hue="diagnosis", style="parentalLine", palette=my_pal, 
            data=isoDF );
plt.gcf().set_size_inches(12,18)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/iso_fxsPerRound_sPCA1_sPCA3.png')

# Patient ---------------------------------------------------------------------
X_pat, Y_pat = qs.sft_to_xy( patDFraw, dataCols, 'diagnosis', median_impute = True, standardizeX = False)
X_pat_all_z = pickledScaler.transform(X_pat)
componentScores_all = pickledModel.transform(X_pat_all_z)
componentScoresDataFrame = pd.DataFrame( componentScores_all, columns = pcaCols )
patDFraw = pd.concat( [patDFraw, componentScoresDataFrame], axis=1 )
patDF = patDFraw[~patDFraw.Genotype.isin(genotypeToRemove)]
patDF.reset_index(drop=True, inplace=True)

# Plot FXS vs CTRL
reds = Y_pat=='FXS'
blues = Y_pat=='CTRL'
plt.figure()
plt.scatter( componentScores_all[reds, 0], componentScores_all[reds, 2], c="red" )
plt.scatter( componentScores_all[blues, 0], componentScores_all[blues, 2], c="blue" )
plt.gca().legend(labels=['FXS', 'CTRL'])
plt.gcf().set_size_inches(9,6)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/pat_fxsMain_sPCA1_sPCA3.png')

# Plot rounds
purples = patDFraw.CellId==cellIds['patient'][0]
blues = patDFraw.CellId==cellIds['patient'][1]
greens = patDFraw.CellId==cellIds['patient'][2]
plt.figure()
plt.scatter( componentScores_all[purples, 0], componentScores_all[purples, 2], c="purple" )
plt.scatter( componentScores_all[blues, 0], componentScores_all[blues, 2], c="blue" )
plt.scatter( componentScores_all[greens, 0], componentScores_all[greens, 2], c="green" )
plt.gca().legend(labels=['round 1', 'round 2', 'round 3'])
plt.gcf().set_size_inches(9,6)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/pat_rounds_sPCA1_sPCA3.png')

# Plot cell types across rounds
sns.set()
my_pal = {"FXS": "r", "CTRL": "b"}
sns.relplot(x="sPCA_1", y="sPCA_3", row="CellId",
            hue="diagnosis", palette=my_pal, 
            data=patDF );
plt.gcf().set_size_inches(12,18)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/pat_fxsPerRound_sPCA1_sPCA3.png')



#%% Fit new sparse PCA

# Convert X values to Z score to find outliers
X_pat, Y_pat = qs.sft_to_xy( patDF, dataCols, 'diagnosis', median_impute = True, standardizeX = False)
X_pat_all_z = pickledScaler.transform(X_pat)
zScoreScaler = StandardScaler()
zScoreScaler.fit(X_pat)
X_pat_z = zScoreScaler.transform(X_pat)

# Find outliers and replace them with median
outlierLogical = (np.abs(X_pat_z)>sigmaOutlier)
for columnIdx in range(1, outlierLogical.shape[1]):
    columnLogical = outlierLogical[:,columnIdx]
    if any( columnLogical ):
        X_pat.iloc[columnLogical,columnIdx] = np.nan

X_pat = X_pat.fillna(X_pat.median())

# Convert X values to Z score after outlier removal
zScoreScaler = StandardScaler()
zScoreScaler.fit(X_pat)
X_pat_z = zScoreScaler.transform(X_pat)

pickle.dump(zScoreScaler, open( mainDir + '/' + resultsSubfolder + '/reducedRepresentation/zScalerPickle_local.p', "wb" ))

# Make sparse PCA and save
sparse_model = SparsePCA( normalize_components = True, random_state=2019, n_components=10, n_jobs=6 )
sparse_model.fit(X_pat_z)

# Look at components
pcaCoefs = pd.DataFrame( sparse_model.components_, columns=dataCols ).transpose()
easyRead = pcaCoefs[ pcaCoefs > 0.05 ]

# Save PCA
pickle.dump(sparse_model, open( mainDir + '/' + resultsSubfolder + '/reducedRepresentation/sparsePCAModel_local.p', "wb" ))
easyRead.to_csv( mainDir + resultsSubfolder + '/reducedRepresentation/localsPCAWeights.csv' )

localPCACols = ['sPCA_local_1', 'sPCA_local_2', 'sPCA_local_3', 'sPCA_local_4', 'sPCA_local_5', 'sPCA_local_6', 'sPCA_local_7', 'sPCA_local_8', 'sPCA_local_9', 'sPCA_local_10']

# Isogenic --------------------------------------------------------------------
X_iso, Y_iso = qs.sft_to_xy( isoDF, dataCols, 'diagnosis', median_impute = True, standardizeX = False)
X_iso_all_z = zScoreScaler.transform(X_iso)
componentScores_all = sparse_model.transform(X_iso_all_z)
componentScoresDataFrame = pd.DataFrame( componentScores_all, columns = localPCACols )
isoDF = pd.concat( [isoDF, componentScoresDataFrame], axis=1 )

## Plot FXS vs CTRL
reds = Y_iso=='FXS'
blues = Y_iso=='CTRL'
plt.figure()
plt.scatter( componentScores_all[reds, 0], componentScores_all[reds, 3], c="red" )
plt.scatter( componentScores_all[blues, 0], componentScores_all[blues, 3], c="blue" )
plt.gca().legend(labels=['FXS', 'CTRL'])
plt.gcf().set_size_inches(9,6)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/iso_fxsMain_sPCA_local1_sPCA_local4.png')

## Plot rounds
purples = isoDF.CellId==cellIds['iso'][0]
blues = isoDF.CellId==cellIds['iso'][1]
greens = isoDF.CellId==cellIds['iso'][2]
plt.figure()
plt.scatter( componentScores_all[purples, 0], componentScores_all[purples, 3], c="purple" )
plt.scatter( componentScores_all[blues, 0], componentScores_all[blues, 3], c="blue" )
plt.scatter( componentScores_all[greens, 0], componentScores_all[greens, 3], c="green" )
plt.gca().legend(labels=['round 1', 'round 2', 'round 3'])
plt.gcf().set_size_inches(9,6)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/iso_rounds_sPCA_local1_sPCA_local3.png')

## Plot cell types across rounds
sns.set()
my_pal = {"FXS": "r", "CTRL": "b"}
sns.relplot(x="sPCA_local_1", y="sPCA_local_4", row="CellId",
            hue="diagnosis", style="parentalLine", palette=my_pal, 
            data=isoDF );
plt.gcf().set_size_inches(12,18)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/iso_fxsPerRound_sPCA_local1_sPCA_local3.png')

# Patient ---------------------------------------------------------------------
X_pat, Y_pat = qs.sft_to_xy( patDFraw, dataCols, 'diagnosis', median_impute = True, standardizeX = False)
X_pat_all_z = zScoreScaler.transform(X_pat)
componentScores_all = sparse_model.transform(X_pat_all_z)
componentScoresDataFrame = pd.DataFrame( componentScores_all, columns = localPCACols )
patDFraw = pd.concat( [patDFraw, componentScoresDataFrame], axis=1 )
patDF = patDFraw[~patDFraw.Genotype.isin(genotypeToRemove)]
patDF.reset_index(drop=True, inplace=True)

# Plot FXS vs CTRL
reds = Y_pat=='FXS'
blues = Y_pat=='CTRL'
plt.figure()
plt.scatter( componentScores_all[reds, 0], componentScores_all[reds, 3], c="red" )
plt.scatter( componentScores_all[blues, 0], componentScores_all[blues, 3], c="blue" )
plt.gca().legend(labels=['FXS', 'CTRL'])
plt.gcf().set_size_inches(9,6)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/pat_fxsMain_sPCA_local1_sPCA_local3.png')

# Plot rounds
purples = patDFraw.CellId==cellIds['patient'][0]
blues = patDFraw.CellId==cellIds['patient'][1]
greens = patDFraw.CellId==cellIds['patient'][2]
plt.figure()
plt.scatter( componentScores_all[purples, 0], componentScores_all[purples, 3], c="purple" )
plt.scatter( componentScores_all[blues, 0], componentScores_all[blues, 3], c="blue" )
plt.scatter( componentScores_all[greens, 0], componentScores_all[greens, 3], c="green" )
plt.gca().legend(labels=['round 1', 'round 2', 'round 3'])
plt.gcf().set_size_inches(9,6)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/pat_rounds_sPCA_local1_sPCA_local3.png')

# Plot cell types across rounds
sns.set()
my_pal = {"FXS": "r", "CTRL": "b"}
sns.relplot(x="sPCA_local_1", y="sPCA_local_4", row="CellId",
            hue="diagnosis", palette=my_pal, 
            data=patDF );
plt.gcf().set_size_inches(12,18)
plt.savefig(mainDir + '/' + resultsSubfolder + '/reducedRepresentation/pat_fxsPerRound_sPCA_local1_sPCA_local4.png')

#%% Evaluate new sPCA components
plt.matshow(patDF[pcaCols + localPCACols].corr())

localColsToKeep = []
for localCol in localPCACols:
    corrVector = abs(patDF[pcaCols + [localCol]].corr()[localCol][:])
    if sum(corrVector > 0.92) == 1:
        localColsToKeep.append(localCol)
        
combinedCols = dataCols + pcaCols + localColsToKeep
allCols = dataCols + pcaCols + localPCACols

#%% Data Prep
# Subtract groupwise means per round, center at mean of controls for patient-control pairs.
totalDF = pd.concat([patDFraw, isoDF])
totalDF.reset_index(inplace = True, drop = True )
totalDF.to_csv( mainDir + resultsSubfolder + '/dataStack.csv' )
totalDFraw = totalDF
totalDF = totalDF[~totalDF.Genotype.isin(genotypeToRemove)]
totalDF.reset_index(drop=True, inplace=True)

totalCTRL = totalDF.loc[totalDF.diagnosis == 'CTRL' ]
ctrlGroups = totalCTRL.groupby(['patientPair', 'replicateRound']).mean()
ctrlGroups = ctrlGroups.apply(lambda x: x.fillna(x.median()),axis=0)
totalDFCenteredraw = totalDFraw.set_index(['patientPair', 'replicateRound', 'ExperimentID'])
totalDFCenteredraw[allCols] = totalDFCenteredraw[allCols] - ctrlGroups[allCols] + ctrlGroups.loc[['Pair1', 'Pair2', 'Pair3', 'Pair4', 'Pair5'], allCols].mean()
totalDFCenteredraw.reset_index(inplace=True)
totalDFCentered = totalDFCenteredraw[~totalDFCenteredraw.Genotype.isin(genotypeToRemove)]
totalDFCentered.reset_index(drop=True, inplace=True)

isoDF_c = totalDFCentered.loc[totalDFCentered.phenotyping == 'Isogenic']
isoDF_c = isoDF_c.reset_index(drop=True)
patDF_c = totalDFCentered.loc[totalDFCentered.phenotyping == 'Patient']
patDF_c = patDF_c.reset_index(drop=True)

totalDFCenteredraw.to_csv( mainDir + resultsSubfolder + '/centeredDataStack.csv' )

#plot
sns.set()
my_pal = {"FXS": "r", "CTRL": "b"}
sns.relplot(x="sPCA_local_1", y="sPCA_local_4", style="patientPair", 
            hue="diagnosis", palette=my_pal, row = 'replicateRound',
            data=isoDF );
plt.gcf().set_size_inches(10,7)

sns.set()
my_pal = {"FXS": "r", "CTRL": "b"}
sns.relplot(x="sPCA_local_1", y="sPCA_local_4", style="patientPair", 
            hue="diagnosis", palette=my_pal, row = 'replicateRound',
            data=isoDF_c );
plt.gcf().set_size_inches(10,7)

sns.set()
my_pal = {"FXS": "r", "CTRL": "b"}
sns.relplot(x="sPCA_local_1", y="sPCA_local_4", style="patientPair", 
            hue="diagnosis", palette=my_pal, row = 'replicateRound',
            data=patDF );
plt.gcf().set_size_inches(10,7)

sns.set()
my_pal = {"FXS": "r", "CTRL": "b"}
sns.relplot(x="sPCA_local_1", y="sPCA_local_4", style="patientPair", 
            hue="diagnosis", palette=my_pal, row = 'replicateRound',
            data=patDF_c );
plt.gcf().set_size_inches(10,7)

#%% Save plots of PCA components after group mean centering
my_pal = {"FXS": "r", "CTRL": "b"}
g = sns.FacetGrid(totalDFCentered, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "sPCA_1", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA1_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA1_byRound.pdf')

my_pal = {"FXS": "r", "CTRL": "b"}
g = sns.FacetGrid(totalDFCentered, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "sPCA_2", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA2_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA2_byRound.pdf')

my_pal = {"FXS": "r", "CTRL": "b"}
g = sns.FacetGrid(totalDFCentered, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "sPCA_3", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA3_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA3_byRound.pdf')

my_pal = {"FXS": "r", "CTRL": "b"}
g = sns.FacetGrid(totalDFCentered, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "sPCA_4", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA4_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA4_byRound.pdf')

my_pal = {"FXS": "r", "CTRL": "b"}
g = sns.FacetGrid(totalDFCentered, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "sPCA_5", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA5_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA5_byRound.pdf')

g = sns.FacetGrid(totalDFCentered, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "sPCA_6", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA6_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA6_byRound.pdf')

g = sns.FacetGrid(totalDFCentered, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "sPCA_7", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA7_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA7_byRound.pdf')

g = sns.FacetGrid(totalDFCentered, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "sPCA_8", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA8_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA8_byRound.pdf')

g = sns.FacetGrid(totalDFCentered, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "sPCA_9", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA9_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/reducedRepresentation/centeredKDE_sPCA9_byRound.pdf')

#%% Patient phenotyping
# get training data
if trainingSet == 'Patient':
    trainDF = patDF_c[~patDF_c.Genotype.isin(genotypeToRemove)]
elif trainingSet == 'Isogenic':
    trainDF = isoDF_c[~isoDF_c.Genotype.isin(genotypeToRemove)]

# Reduce feature set by correlation
print( 'Reduce features by correlation')
dataColsReduced = qs.eliminateByCorrelation( trainDF, dataCols )
dataColsML = dataColsReduced + pcaCols + localColsToKeep

# Reduce feature set by logistic regression signal
print( 'Reduce features by pairwise signal')
gkf = LeaveOneGroupOut()
featureSignal = pd.DataFrame( index = dataColsML , columns = ['Importance', 'Score'])
featureSignal.reset_index(inplace=True)
for colName in allCols:
    X_train, Y_train = qs.sft_to_xy( trainDF, [colName], 'diagnosis', median_impute = True, standardizeX = False)
    cv_score = []
    cv_beta = []
    for train_index,test_index in gkf.split(X_train, Y_train, groups=trainDF.patientPair):
        xtr,xvl = X_train.loc[train_index],X_train.loc[test_index]
        ytr,yvl = Y_train.loc[train_index],Y_train.loc[test_index]
        
        scaleToTrain = StandardScaler()
        scaleToTrain.fit(xtr)
        xtr_z = scaleToTrain.transform(xtr)
        xvl_z = scaleToTrain.transform(xvl)
        
        lr = LogisticRegression(C=20000)
        lr.fit(xtr_z,ytr)
        score = f1_score(np.array(yvl),lr.predict(xvl_z),pos_label='FXS')
        cv_score.append(score)
        cv_beta.append(float(lr.coef_.ravel()))
    # combine:
    foldWeights = cv_score/sum(cv_score)
    featureSignal.loc[ featureSignal['index'] == colName, 'Importance' ] = abs( np.average( cv_beta, weights = foldWeights ) )
    featureSignal.loc[ featureSignal['index'] == colName, 'Score' ] = np.mean( cv_score )
featureSignal.sort_values(by='Importance', ascending=False, inplace=True)
fig, ax = plt.subplots(figsize=(10,10))   
sns.barplot(y="index", x="Importance", data=featureSignal)
plt.title("Feature importances")
plt.tight_layout()

importanceCutoff = featureSignal.iloc[1,1]*0.1
reducedFeatureSet = featureSignal.loc[ ( featureSignal.Importance > importanceCutoff).values & (featureSignal.Score > scoreCutoff), 'index' ].values.tolist()


# Find optimal enet params
print('Findind Optimal Parameters for Elastic Net')
X_train, Y_train = qs.sft_to_xy( trainDF, reducedFeatureSet, 'diagnosis', median_impute = True, standardizeX = False)
scaleToTrain = StandardScaler()
scaleToTrain.fit(X_train)
X_train_z = scaleToTrain.transform(X_train)

parameters = {
'alpha': alphas, 
'l1_ratio' : l1_rs, 
}
cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
grid_search = GridSearchCV(SGDClassifier(class_weight=None, loss='modified_huber', penalty='elasticnet', max_iter=2000), parameters, scoring='roc_auc', cv=cv, n_jobs=6, return_train_score=True)
grid_search.fit(X_train_z, Y_train)
gridScores = pd.DataFrame( grid_search.cv_results_ )
gridScores['overfitting'] = gridScores.mean_train_score - gridScores.mean_test_score
maxTestScoresPerL1 = gridScores[['param_l1_ratio', 'mean_test_score']].groupby('param_l1_ratio').max().reset_index()
maxTestScoresPerL1['mean_test_score'] = maxTestScoresPerL1['mean_test_score'] - maxTestScoresPerL1['mean_test_score'].max()
maxL1Value = maxTestScoresPerL1.loc[maxTestScoresPerL1.mean_test_score > (0-testTolerance), 'param_l1_ratio'][-1:]

gridScoresWithL1 = gridScores[gridScores.param_l1_ratio.values==maxL1Value.values]
maxAlphaValue = gridScoresWithL1.loc[gridScoresWithL1.mean_test_score > (gridScoresWithL1.mean_test_score.max()-testTolerance*2), 'param_alpha'][-1:]

best_params = {'alpha': maxAlphaValue.values, 'l1_ratio': maxL1Value.values}

# Loop over patient holdouts
print('Looping Over Patient data sets')
patientPairs = trainDF.patientPair.unique()
testKappa = np.zeros(len(patientPairs))
rankingsPerFold = pd.DataFrame( columns = patientPairs, index = reducedFeatureSet )
rankingsPerFold.reset_index( inplace = True )
for pairIdx, holdoutPair in enumerate(patientPairs):
    X_train, Y_train = qs.sft_to_xy( trainDF.loc[trainDF.patientPair!=holdoutPair], reducedFeatureSet, 'diagnosis', median_impute = True, standardizeX = False)
    X_test, Y_test = qs.sft_to_xy( trainDF.loc[trainDF.patientPair==holdoutPair], reducedFeatureSet, 'diagnosis', median_impute = True, standardizeX = False)
    scaleToTrain = StandardScaler()
    scaleToTrain.fit(X_train)
    X_train_z = scaleToTrain.transform(X_train)
    X_test_z = scaleToTrain.transform(X_test)
    
    enetModel = SGDClassifier(class_weight='balanced', loss='modified_huber', penalty='elasticnet', alpha=best_params['alpha'], l1_ratio=best_params['l1_ratio'], n_jobs=2, max_iter=3000)
    enetModel.fit(X_train_z, Y_train)
    
    # get rankings
    rankings =pd.DataFrame(zip(reducedFeatureSet, enetModel.coef_.ravel()), columns=['Features', 'Coefs'])
    rankings['Importance'] = np.abs(rankings.Coefs)
    rankingsPerFold[[holdoutPair]] = rankings[['Importance']]
    
    cm = pycm.ConfusionMatrix(Y_test.ravel(), enetModel.predict(X_test_z),digit=5)
    testKappa[pairIdx] = cm.Kappa


testKappa = np.where(testKappa<0, 0, testKappa)
foldWeights = testKappa/sum(testKappa)
weightedImportances = pd.DataFrame( zip( reducedFeatureSet, rankingsPerFold[patientPairs].apply(np.average, weights = foldWeights, axis=1) ), columns = ['Features', 'weightedImportance'] )
weightedImportances.sort_values(by='weightedImportance', ascending=False, inplace=True)
weightedImportances.reset_index(drop=True, inplace=True)
weightedImportances.to_csv( mainDir + resultsSubfolder + '/' + trainingSet + 'Train' + '/patient_Importances.csv' )

# Plot the feature importances of the elastic net
fig, ax = plt.subplots(figsize=(10,10))   
sns.barplot(y="Features", x="weightedImportance", data=weightedImportances.loc[weightedImportances.weightedImportance>0])
plt.title("Feature importances")
plt.tight_layout()
plt.savefig(mainDir + resultsSubfolder + '/' + trainingSet + 'Train' + '/pat_ImportancePlot.png')
plt.savefig(mainDir + resultsSubfolder + '/' + trainingSet + 'Train' + '/pat_ImportancePlot.pdf')

#%% Direction Tables
desiredOrder = np.concatenate([np.sort( isoDF.patientPair.unique() ), np.sort( patDF.patientPair.unique() )])
totalDF = pd.concat([patDF, isoDF])

plotTable = computeSignificance( totalDF, allCols, desiredOrder, iterations = 50000, alphaCutoff = 0.05, doBoot = False, doPerm = True, verbosity = 100 )
plotTable.to_csv( mainDir + resultsSubfolder + '/directionTable/directionTable_highSpikers.csv' )

passStrongEvidence = plotTable.loc[plotTable.p_total_hscorrected < alphaCutoff].index
passWeakEvidence = plotTable.loc[plotTable.p_total_fdrcorrected < alphaCutoff].index

displayData = sortResults( plotTable[desiredOrder].T, desiredOrder, True )

fig, ax = plt.subplots(figsize=(8,70))
sns.heatmap( displayData, cmap='RdBu', yticklabels =1, linecolor = 'white', linewidths = 0.5 )
ax.xaxis.tick_top()
[i.set_color("orange") for i in ax.get_yticklabels() if i.get_text() in passWeakEvidence]
[i.set_color("green") for i in ax.get_yticklabels() if i.get_text() in passStrongEvidence]
plt.tight_layout()
plt.show()
fig.savefig(mainDir + resultsSubfolder + '/directionTable/directionTable_highSpikers.pdf')
fig.savefig(mainDir + resultsSubfolder + '/directionTable/directionTable_highSpikers.png')

#%% Make PCA of promising exploratory components
wft = patDF[~patDF.Genotype.isin(genotypeToRemove)]

# Get real units for clone values
X_train, Y_train = qs.sft_to_xy( wft, passWeakEvidence.to_list(), 'diagnosis', median_impute = True, standardizeX = False)

# Convert X values to Z score to find outliers
zScoreScaler = StandardScaler()
zScoreScaler.fit(X_train)
X_train_z = zScoreScaler.transform(X_train)

# Find outliers and replace them with median
outlierLogical = (np.abs(X_train_z)>sigmaOutlier)
for columnIdx in range(1, outlierLogical.shape[1]):
    columnLogical = outlierLogical[:,columnIdx]
    if any( columnLogical ):
        X_train.iloc[columnLogical,columnIdx] = np.nan

X_train = X_train.fillna(X_train.median())

# Convert X values to Z score after outlier removal
zScoreScaler = StandardScaler()
zScoreScaler.fit(X_train)
X_train_z = zScoreScaler.transform(X_train)

# Train PCA
PCAmodel = PCA( random_state=2019, n_components=2 )
PCAmodel.fit(X_train_z)

pcaCoefs = pd.DataFrame( PCAmodel.components_, columns=passWeakEvidence.to_list() ).transpose()
easyRead = pcaCoefs[ pcaCoefs > 0.05 ]
print(easyRead)
pcaCoefs.to_csv( mainDir + resultsSubfolder + '/directionTable/PCAweights.csv' )

pickle.dump(zScoreScaler, open( mainDir + '/' + resultsSubfolder + '/reducedRepresentation/zScalerPickle_exploratory.p', "wb" ))
pickle.dump(PCAmodel, open( mainDir + '/' + resultsSubfolder + '/reducedRepresentation/PCAmodel_exploratory.p', "wb" ))

# Plot FXS vs CTRL
componentScores = PCAmodel.transform(X_train_z)
reds = Y_train=='FXS'
blues = Y_train=='CTRL'

plt.figure()
plt.scatter( componentScores[reds, 0], componentScores[reds, 1], c="red" )
plt.scatter( componentScores[blues, 0], componentScores[blues, 1], c="blue" )
plt.gca().legend(labels=['FXS', 'CTRL'])
plt.gcf().set_size_inches(9,6)

# Apply to total data set
totalDFraw.reset_index(inplace=True,drop=True)
X_test, Y_test = qs.sft_to_xy( totalDFraw, passWeakEvidence.to_list(), 'diagnosis', median_impute = True, standardizeX = False)
X_test_z = zScoreScaler.transform(X_test)
componentScores_all = PCAmodel.transform(X_test_z)
componentScoresDataFrame = pd.DataFrame( componentScores_all, columns = ['exploratoryPCA1', 'exploratoryPCA2'] )
outputDF = pd.concat( [totalDFraw, componentScoresDataFrame], axis=1 )
outputDF.to_csv( mainDir + resultsSubfolder + '/dataStack.csv' )

X_test, Y_test = qs.sft_to_xy( totalDFCenteredraw, passWeakEvidence.to_list(), 'diagnosis', median_impute = True, standardizeX = False)
X_test_z = zScoreScaler.transform(X_test)
componentScores_all = PCAmodel.transform(X_test_z)
componentScoresDataFrame = pd.DataFrame( componentScores_all, columns = ['exploratoryPCA1', 'exploratoryPCA2'] )
outputDF = pd.concat( [totalDFCenteredraw, componentScoresDataFrame], axis=1 )
outputDF.to_csv( mainDir + resultsSubfolder + '/centeredDataStack.csv' )

# Plot FXS vs CTRL
reds = Y_test=='FXS'
blues = Y_test=='CTRL'

plt.figure()
plt.scatter( componentScores_all[reds, 0], componentScores_all[reds, 1], c="red" )
plt.scatter( componentScores_all[blues, 0], componentScores_all[blues, 1], c="blue" )
plt.gca().legend(labels=['FXS', 'CTRL'])
plt.gcf().set_size_inches(9,6)
plt.tight_layout()
plt.savefig(mainDir + resultsSubfolder + '/directionTable/centeredScatter_PCA1_PCA2.png')


# Plot cell types across rounds
sns.set()
my_pal = {"FXS": "r", "CTRL": "b"}
sns.relplot(x="exploratoryPCA1", y="exploratoryPCA2", row="patientPair", col="replicateRound", 
            hue="diagnosis", palette=my_pal, 
            data=outputDF );
plt.gcf().set_size_inches(12,30)
plt.tight_layout()
plt.savefig(mainDir + resultsSubfolder + '/directionTable/centeredScatter_PCA1_PCA2_byPair.png')
plt.savefig(mainDir + resultsSubfolder + '/directionTable/centeredScatter_PCA1_PCA2_byPair.pdf')

g = sns.FacetGrid(outputDF, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "exploratoryPCA1", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/directionTable/centeredKDE_PCA1_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/directionTable/centeredKDE_PCA1_byRound.pdf')


