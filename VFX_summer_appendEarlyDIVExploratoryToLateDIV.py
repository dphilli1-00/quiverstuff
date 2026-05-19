# -*- coding: utf-8 -*-
"""
Created on Thu Aug  1 10:39:14 2019

@author: Nathaniel.Delaney-Bu
"""

#%% Imports
from __future__ import division as _division, print_function as _print_function

import sys
sys.path.append('C:/Users/Nathaniel.Delaney-Bu/Documents/MATLAB/Analysis/Python Functions/AdvAnalytics_pypack')
import pandas as pd
import numpy as np
import qstate_ml_27 as qs
import re
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import SparsePCA, PCA

import matplotlib.pyplot as plt
import seaborn as sns

#%% Variables and Settings

# What to use for train vs test?
trainingSubfolder = 'NGN2_DIV30'
trainingSet = 'Isogenic'

# Folder locations
mainDir = 'T:/Users/nate.delaneybusch/Projects/VFX/Summer2019Phenotyping/Results/';
resultsSubfolder = 'NGN2_DIV45'

#%% Load data and models
totalDF = pd.read_csv( mainDir + resultsSubfolder + '/dataStack.csv', index_col=0 )
totalDFcentered = pd.read_csv( mainDir + resultsSubfolder + '/centeredDataStack.csv', index_col=0 )

WeightsTable = pd.read_csv( mainDir + trainingSubfolder + '/directionTable/PCAweights.csv', index_col=0 )
passWeakEvidence = WeightsTable.index.values

pickledDiv30Scaler = pickle.load( open( mainDir + trainingSubfolder + '/reducedRepresentation/zScalerPickle_exploratory.p' ) )
pickledDiv30Model = pickle.load( open( mainDir + trainingSubfolder + '/reducedRepresentation/PCAmodel_exploratory.p' ) )



#%% Add exploratory feature
X_test, Y_test = qs.sft_to_xy( totalDF, passWeakEvidence.tolist(), 'diagnosis', median_impute = True, standardizeX = False)
X_test_z = pickledDiv30Scaler.transform(X_test)
componentScores_all = pickledDiv30Model.transform(X_test_z)
componentScoresDataFrame = pd.DataFrame( componentScores_all, columns = ['D30_exploratoryPCA1', 'D30_exploratoryPCA2'] )
outputDF = pd.concat( [totalDF, componentScoresDataFrame], axis=1 )
outputDF.to_csv( mainDir + resultsSubfolder + '/dataStack.csv' )

X_test, Y_test = qs.sft_to_xy( totalDFcentered, passWeakEvidence.tolist(), 'diagnosis', median_impute = True, standardizeX = False)
X_test_z = pickledDiv30Scaler.transform(X_test)
componentScores_all = pickledDiv30Model.transform(X_test_z)
componentScoresDataFrame = pd.DataFrame( componentScores_all, columns = ['D30_exploratoryPCA1', 'D30_exploratoryPCA2'] )
outputDF = pd.concat( [totalDFcentered, componentScoresDataFrame], axis=1 )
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
plt.savefig(mainDir + resultsSubfolder + '/directionTable/D30_centeredScatter_PCA1_PCA2.png')


# Plot cell types across rounds
sns.set()
my_pal = {"FXS": "r", "CTRL": "b"}
sns.relplot(x="D30_exploratoryPCA1", y="D30_exploratoryPCA2", row="patientPair", col="replicateRound", 
            hue="diagnosis", palette=my_pal, 
            data=outputDF )
plt.gcf().set_size_inches(12,30)
plt.tight_layout()
plt.savefig(mainDir + resultsSubfolder + '/directionTable/D30_centeredScatter_PCA1_PCA2_byPair.png')
plt.savefig(mainDir + resultsSubfolder + '/directionTable/D30_centeredScatter_PCA1_PCA2_byPair.pdf')

g = sns.FacetGrid(outputDF, col="replicateRound", hue="diagnosis", palette=my_pal, 
                  height=4, aspect=1.5)
g.map(sns.distplot, "D30_exploratoryPCA1", hist=False, rug=True);
g.savefig(mainDir + resultsSubfolder + '/directionTable/D30_centeredKDE_PCA1_byRound.png')
g.savefig(mainDir + resultsSubfolder + '/directionTable/D30_centeredKDE_PCA1_byRound.pdf')




