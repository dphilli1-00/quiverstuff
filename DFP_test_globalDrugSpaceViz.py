# -*- coding: utf-8 -*-
"""
Created on Tue May 26 10:46:44 2020

@author: Nate
"""
import os
os.chdir("E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev")
from DFP_devReference import prepareData, efaRotatedTest, getProjections, plotClustermap
os.chdir('C:/Users/Nate/Documents/MATLAB/Analysis/Python Functions/AdvAnalytics_pypack')
import qstate_ml as qs
import pandas as pd
import numpy as np
from factor_analyzer import FactorAnalyzer, Rotator
import matplotlib as mp
import seaborn as sns

#%% Data in
# Load
os.chdir("E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev")
zipFileName = "E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev/Data/combinedPilotData.zip"
featureTable = qs.ReadTableFromZip( zipFileName )
featureTable = qs.clean_sft( featureTable )

drugTable = pd.read_csv('drugInfo.csv')

featureTable['drug1_lower'] = featureTable['drug1'].str.lower()
drugTable['drug1_lower'] = drugTable['drug1'].str.lower()
drugTable.drop('drug1', axis=1, inplace=True)

userData = featureTable.attrs['UserData']
featureTable = pd.merge(featureTable, drugTable, on='drug1_lower' )
featureTable.attrs['UserData'] = userData

# Remove toxic drugs
featureTable = featureTable.loc[~featureTable.drug1.isin(['Tetracaine', 'Ethanol', '3-APPA']),]
featureTable.loc[featureTable.doseSequence=='noDose','doseSequence'] = 0
featureTable.doseSequence = featureTable.doseSequence.astype(int)

# TODO: Mark the low-n wells HERE

# Partitian
trainPlateIds = ['p1', 'p3', 'p5', 'p7', 'p9', 'p11', 'p13', 'p15', 'p17']
trainDF = featureTable.loc[featureTable.PlateId.isin(trainPlateIds),]
testDF = featureTable.loc[~featureTable.PlateId.isin(trainPlateIds),]

# Identify xcols
xCols = featureTable.attrs['UserData']['dependentFeatures']
xCols = np.array(xCols)[(featureTable[xCols].var() > 10e-10).values].tolist()

for colName in xCols:
    if (trainDF[xCols].corrwith(trainDF[colName], axis = 0) > 0.99999).sum() > 1:
        xCols.remove(colName)

xColsNoFollow = [x for x in xCols if '_Follow' not in x]

#%% Data Flow

trainX, trainY, testX, testY = prepareData( trainDF, testDF, xColsNoFollow )
factorScores, fittedModel = efaRotatedTest( trainX, n_components=10, rotation=None )
rotator = Rotator(method='oblimin')
loadings = rotator.fit_transform( fittedModel.loadings_ )
trainfactorScores, testfactorScores = getProjections( trainX, testX, loadings, fittedModel.get_uniquenesses() )

gTrain, gTest = plotClustermap( trainfactorScores, testfactorScores, trainDF, testDF, metric='max')
gTrain.fig.savefig("clustermap_Max_Train.png", dpi=800)
gTest.fig.savefig("clustermap_Max_Test.png", dpi=800)

gTrain, gTest = plotClustermap( trainfactorScores, testfactorScores, trainDF, testDF, metric='max', wiggle=1)
gTrain.fig.savefig("clustermap_Max_wiggle1_Train.png", dpi=800)
gTest.fig.savefig("clustermap_Max_wiggle1_Test.png", dpi=800)

gTrain, gTest = plotClustermap( trainfactorScores, testfactorScores, trainDF, testDF, metric='mean')
gTrain.fig.savefig("clustermap_Mean_Train.png", dpi=800)
gTest.fig.savefig("clustermap_Mean_Test.png", dpi=800)

gTrain, gTest = plotClustermap( trainfactorScores, testfactorScores, trainDF, testDF, metric='mean', wiggle=1)
gTrain.fig.savefig("clustermap_Mean_wiggl1_Train.png", dpi=800)
gTest.fig.savefig("clustermap_Mean_wiggle1_Test.png", dpi=800)

gTrain, gTest = plotClustermap( trainfactorScores, testfactorScores, trainDF, testDF, metric='mse')
gTrain.fig.savefig("clustermap_Mse_Train.png", dpi=800)
gTest.fig.savefig("clustermap_Mse_Test.png", dpi=800)

gTrain, gTest = plotClustermap( trainfactorScores, testfactorScores, trainDF, testDF, metric='mse', wiggle=1)
gTrain.fig.savefig("clustermap_Mse_wiggl1_Train.png", dpi=800)
gTest.fig.savefig("clustermap_Mse_wiggl1_Test.png", dpi=800)

gTrain, gTest = plotClustermap( trainfactorScores, testfactorScores, trainDF, testDF, metric='dcorr')
gTrain.fig.savefig("clustermap_DCorr_Train.png", dpi=800)
gTest.fig.savefig("clustermap_DCorr_Test.png", dpi=800)

gTrain, gTest = plotClustermap( trainfactorScores, testfactorScores, trainDF, testDF, metric='dcorr', wiggle=1)
gTrain.fig.savefig("clustermap_DCorr_wiggl1_Train.png", dpi=800)
gTest.fig.savefig("clustermap_DCorr_wiggl1_Test.png", dpi=800)



#%% TSNE
from sklearn.manifold import TSNE
tsne = TSNE(n_components=2, verbose=1, perplexity=15, n_iter=3000)
tsne_results = tsne.fit_transform(trainfactorScores)

tsne_results = pd.DataFrame(tsne_results, columns=['tsne-2d-one', 'tsne-2d-two'])
tsne_results['target'] = trainDF.target.values
tsne_results['dose'] = trainDF.doseSequence.values
targetColorMap = dict(zip(tsne_results.target.unique(), sns.color_palette("dark", len(tsne_results.target.unique()))))

sns.scatterplot(
    x="tsne-2d-one", y="tsne-2d-two",
    hue='target',
    palette=targetColorMap,
    data=tsne_results.loc[tsne_results.dose.isin( ['0', '4', '5', '6','7','8','9','10'] ) ],
    legend="full",
    alpha=0.7
)

#%% MDS
from sklearn.manifold import MDS
fittedModel = MDS(n_components=2, n_init=12, verbose=1, max_iter=3000, metric=True, n_jobs=4, random_state=2019)
model_results = fittedModel.fit_transform(trainfactorScores)

model_results = pd.DataFrame(model_results, columns=['mds-2d-one', 'mds-2d-two'])
model_results['target'] = trainDF.target.values
model_results['dose'] = trainDF.doseSequence.values
model_results['mechanism'] = trainDF.mechanism.values
targetColorMap = dict(zip(model_results.target.unique(), sns.color_palette("dark", len(model_results.target.unique()))))

sns.scatterplot(
    x="mds-2d-one", y="mds-2d-two",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=model_results.loc[model_results.dose.isin( ['0', '1', '2', '3'] ) ],
    legend=False,
    alpha=0.1
)
sns.scatterplot(
    x="mds-2d-one", y="mds-2d-two",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=model_results.loc[model_results.dose.isin( ['4', '5', '6', '7'] ) ],
    legend=False,
    alpha=0.4
)
sns.scatterplot(
    x="mds-2d-one", y="mds-2d-two",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=model_results.loc[model_results.dose.isin( ['8','9','10'] ) ],
    legend='full',
    alpha=0.8
)

#%% Isomap
from sklearn.manifold import Isomap
fittedModel = Isomap(n_components=2, max_iter=3000, n_jobs=4, n_neighbors=8, eigen_solver='dense')
model_results = fittedModel.fit_transform(trainfactorScores)

model_results = pd.DataFrame(model_results, columns=['lle-2d-one', 'lle-2d-two'])
model_results['target'] = trainDF.target.values
model_results['dose'] = trainDF.doseSequence.values
model_results['mechanism'] = trainDF.mechanism.values
targetColorMap = dict(zip(model_results.target.unique(), sns.color_palette("dark", len(model_results.target.unique()))))

sns.scatterplot(
    x="lle-2d-one", y="lle-2d-two",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=model_results.loc[model_results.dose.isin( ['0', '1', '2', '3'] ) ],
    legend=False,
    alpha=0.1
)
sns.scatterplot(
    x="lle-2d-one", y="lle-2d-two",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=model_results.loc[model_results.dose.isin( ['4', '5', '6', '7'] ) ],
    legend=False,
    alpha=0.4
)
sns.scatterplot(
    x="lle-2d-one", y="lle-2d-two",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=model_results.loc[model_results.dose.isin( ['8','9','10'] ) ],
    legend='full',
    alpha=0.8
)