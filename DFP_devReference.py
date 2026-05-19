# -*- coding: utf-8 -*-
"""
Created on Thu May  7 12:18:53 2020

@author: Nate
"""

#%% Imports
import os
os.chdir('C:/Users/Nate/Documents/MATLAB/Analysis/Python Functions/AdvAnalytics_pypack')
import qstate_ml as qs
import pandas as pd
import numpy as np
from sklearn import decomposition, neighbors
from factor_analyzer import FactorAnalyzer, Rotator
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.cluster.hierarchy import linkage
import matplotlib as mp
import seaborn as sns

mp.rcParams['figure.figsize'] = 10, 7

#%% Define calculation functions

# Prepare data
def prepareData( trainDF, testDF, xCols, accuracyColumn='drug1' ):
    trainX, trainY, transformer = qs.sft_to_xy(trainDF, xCols, accuracyColumn, 
                                 median_impute=True, standardizeX=True, returnScaler=True)
    # Apply to holdout data
    testX, testY = qs.sft_to_xy(testDF, xCols, accuracyColumn, 
                                 median_impute=True, standardizeX=False, returnScaler=False)
    testX = transformer.transform(testX)
    return trainX, trainY, testX, testY

# PCA
def pcaBaseline( xMatrix, n_components=10, screePlot = True ):
    pcaModel = decomposition.PCA(n_components=n_components)
    pcaModel.fit(xMatrix)
    factorScores = pcaModel.transform(xMatrix)
    factorScores = pd.DataFrame(factorScores,columns=['PC'+str(x) for x in range(1,n_components+1)])
    if screePlot==True:
        varExplainedTable = pd.DataFrame({'var':pcaModel.explained_variance_ratio_,
                     'PC':['PC'+str(x) for x in range(1,n_components+1)]})
        sns.barplot(x='PC',y="var", 
                   data=varExplainedTable, color="c")
    return factorScores, pcaModel

# Factor Analysis
def efaRotatedTest( xMatrix, n_components=10, method='minres', rotation=None ):
    efaModel = FactorAnalyzer(n_factors=n_components, method=method, rotation=rotation, is_corr_matrix=False)
    efaModel.fit(xMatrix)
    factorScores = efaModel.transform(xMatrix)
    factorScores = pd.DataFrame(factorScores,columns=['FA'+str(x) for x in range(1,n_components+1)])
    return factorScores, efaModel

# Get projections from 
def getProjections( trainX, testX, loadings, uniquenesses ):
    # this applies Bartlett method
    Smat = loadings
    Ih = np.eye(len(loadings))
    Umat = uniquenesses*Ih
    loadingsSVD = np.linalg.inv( np.matmul( np.matmul(Smat.T, np.linalg.inv(Umat)), Smat) )
    betaWights = np.matmul( np.matmul(loadingsSVD, Smat.T), np.linalg.inv(Umat))
    testfactorScoresBartlett = np.dot(testX, betaWights.T )
    trainfactorScoresBartlett = np.dot(trainX, betaWights.T )
    return trainfactorScoresBartlett, testfactorScoresBartlett

def distcorr(X, Y):
    X = np.atleast_1d(X)
    Y = np.atleast_1d(Y)
    if np.prod(X.shape) == len(X):
        X = X[:, None]
    if np.prod(Y.shape) == len(Y):
        Y = Y[:, None]
    X = np.atleast_2d(X)
    Y = np.atleast_2d(Y)
    n = X.shape[0]
    if Y.shape[0] != X.shape[0]:
        raise ValueError('Number of samples must match')
    a = squareform(pdist(X))
    b = squareform(pdist(Y))
    A = a - a.mean(axis=0)[None, :] - a.mean(axis=1)[:, None] + a.mean()
    B = b - b.mean(axis=0)[None, :] - b.mean(axis=1)[:, None] + b.mean()
    
    dcov2_xy = (A * B).sum()/float(n * n)
    dcov2_xx = (A * A).sum()/float(n * n)
    dcov2_yy = (B * B).sum()/float(n * n)
    dcor = np.sqrt(dcov2_xy)/np.sqrt(np.sqrt(dcov2_xx) * np.sqrt(dcov2_yy))
    return dcor

# Distance Correlation
def getDistanceMatrix( trainfactorScores, testfactorScores, trainDF, testDF, wiggle=0 ):
    colNames = ['dim'+str(x) for x in range(1,trainfactorScores.shape[1]+1)]
    trainfactorScores = pd.DataFrame(trainfactorScores,columns=colNames)
    testfactorScores = pd.DataFrame(testfactorScores,columns=colNames)
    trainfactorScores['drug1'] = trainDF.drug1.values
    trainfactorScores['doseSequence'] = trainDF.doseSequence.values
    testfactorScores['drug1'] = testDF.drug1.values
    testfactorScores['doseSequence'] = testDF.doseSequence.values
    trainfactorScores.sort_values(by=['drug1', 'doseSequence'], inplace=True)
    testfactorScores.sort_values(by=['drug1', 'doseSequence'], inplace=True)
    
    # Make mean tables
    trainingMeans = trainfactorScores.groupby( by=['drug1', 'doseSequence'] ).mean().reset_index()
    testingMeans = testfactorScores.groupby( by=['drug1', 'doseSequence'] ).mean().reset_index()
    
    # Prepare results
    trainingDrugs = trainingMeans.drug1.unique()
    testingDrugs = testingMeans.drug1.unique()
    dCorrelationMatrix = np.zeros([trainingDrugs.shape[0], testingDrugs.shape[0]])
    maxDistanceMatrix = np.zeros([trainingDrugs.shape[0], testingDrugs.shape[0]])
    normalizedMaxDistanceMatrix = np.zeros([trainingDrugs.shape[0], testingDrugs.shape[0]])
    meanDistanceMatrix = np.zeros([trainingDrugs.shape[0], testingDrugs.shape[0]])
    MSEMatrix = np.zeros([trainingDrugs.shape[0], testingDrugs.shape[0]])
    for rowIdx, trainingDrugLabel in enumerate( trainingDrugs ):
        trainMat = trainingMeans.loc[trainingMeans.drug1==trainingDrugLabel, colNames].values
        if trainingDrugLabel=='DMSO':
            trainMat = np.repeat(trainMat, 10, axis=0)
        for colIdx, testingDrugLabel in enumerate( testingDrugs ):
            testMat = testingMeans.loc[testingMeans.drug1==testingDrugLabel, colNames].values
            if testingDrugLabel=='DMSO':
                testMat = np.repeat(testMat, trainMat.shape[0], axis=0)
            localTrainMat = trainMat
            pairwiseDistanceMatrix = cdist(localTrainMat, testMat)
            if wiggle==0:
                pairwiseDistances = np.diagonal( pairwiseDistanceMatrix )
            else:
                pairwiseDistances = np.zeros( pairwiseDistanceMatrix.shape[1] )
                for testDoseIdx in range(0,pairwiseDistanceMatrix.shape[1]):
                    trainDoseMinIdx = max(testDoseIdx-wiggle, 0)
                    trainDoseMaxIdx = min(testDoseIdx+1+wiggle, pairwiseDistanceMatrix.shape[0])
                    trainDoseMinIdx = min( trainDoseMinIdx, trainDoseMaxIdx-1)
                    pairwiseDistances[testDoseIdx] = min(pairwiseDistanceMatrix[trainDoseMinIdx:trainDoseMaxIdx, testDoseIdx])
            maxDistanceMatrix[rowIdx, colIdx] = pairwiseDistances.max()
            normalizedMaxDistanceMatrix[rowIdx, colIdx] = (pairwiseDistances - np.sqrt((testMat**2).sum(axis=1))[0:len(pairwiseDistances)]).max()
            meanDistanceMatrix[rowIdx, colIdx] = pairwiseDistances.mean()
            MSEMatrix[rowIdx, colIdx] = (pairwiseDistances**2).mean()
            if testMat.shape[0] < trainMat.shape[0]:
                localTrainMat = localTrainMat[:testMat.shape[0]]
            elif trainMat.shape[0] < testMat.shape[0]:
                testMat =  testMat[:trainMat.shape[0]]
            dCorrelationMatrix[rowIdx, colIdx] = distcorr(localTrainMat, testMat)
    return trainingDrugs, testingDrugs, dCorrelationMatrix, maxDistanceMatrix, normalizedMaxDistanceMatrix, meanDistanceMatrix, MSEMatrix
            
# Find neighbors
def findNeighbors( trainfactorScores, testfactorScores, trainY, testY, n_preds=5):
    # find neighborhood
    nbrs = neighbors.NearestNeighbors(n_neighbors=trainfactorScores.shape[0], algorithm='brute').fit(trainfactorScores)
    testDistances, testIndices = nbrs.kneighbors(testfactorScores)
    
    # populate results
    colNames = ['dim'+str(x) for x in range(1,trainfactorScores.shape[1]+1)]
    testFactorDF = pd.DataFrame(testfactorScores,columns=colNames)
    trainY.reset_index(drop=True, inplace=True)
    testY.reset_index(drop=True, inplace=True)
    testFactorDF['testLabel'] = testY.values
    testFactorDF['topMatchIdx'] = testIndices[:,0]
    for predIdx in range(1,n_preds+1):
        testFactorDF.loc[:,'labelPred'+str(predIdx)] = trainY.iloc[testIndices[:,predIdx-1]].values
    for rowIdx in range(0,testFactorDF.shape[0]):
        correctLabel = testFactorDF.loc[0,'testLabel']
        testFactorDF.loc[rowIdx,'distanceToCorrect'] = \
            next(testDistances[rowIdx,location] for location, x in enumerate(testIndices[rowIdx,:]) if trainY.iloc[x]==correctLabel)
        if testFactorDF.loc[rowIdx, 'testLabel'] in testFactorDF.loc[rowIdx,['labelPred'+str(x) for x in range(1,n_preds+1)]].values:
            testFactorDF.loc[rowIdx, 'guessTop5Correct'] = True
        else:
            testFactorDF.loc[rowIdx, 'guessTop5Correct'] = False
    testFactorDF['guess1Correct'] = testFactorDF.testLabel == testFactorDF.labelPred1
    testFactorDF['distanceToOrigin'] = (testFactorDF[colNames]**2).sum(axis=1)**(1/2)
    testFactorDF['distanceToTestMean'] = ((testFactorDF[colNames]-testFactorDF[colNames].mean())**2).sum(axis=1)**(1/2)
    testFactorDF['distanceToCorrectNormalized'] = testFactorDF['distanceToCorrect'] / testFactorDF['distanceToTestMean'].mean()
    return testFactorDF

def plotAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, xcols, 
                 accuracyColumn='drug1', referenceModel='PCA', activeFilter=True, activeMultiplier=2, n_components='match' ):
    # Get reference data
    trainX, trainY, testX, testY = prepareData( trainDF, testDF, xcols, accuracyColumn=accuracyColumn )
    _, trainDrug1, _, testDrug1 = prepareData( trainDF, testDF, xcols, accuracyColumn='drug1' )
    # find number of components
    if n_components=='match':
        n_components=trainfactorScores.shape[1]
    if referenceModel=='PCA':
        _, baselineFittedModel = pcaBaseline( trainX, n_components=n_components, screePlot = False )
        baselineTrainFactorScores = baselineFittedModel.transform(trainX)
        baselineTestFactorScores = baselineFittedModel.transform(testX)
    elif referenceModel=='EFA':
        _, baselineFittedModel = efaRotatedTest( trainX, n_components=n_components, rotation=None )
        rotator = Rotator(method='oblimin')
        loadings = rotator.fit_transform( baselineFittedModel.loadings_ )
        baselineTrainFactorScores, baselineTestFactorScores = getProjections( trainX, testX, loadings, baselineFittedModel.get_uniquenesses() )
    
    # Calculate rowwise accuracy
    testResults = findNeighbors( trainfactorScores, testfactorScores, trainY, testY )
    testResults['drug1'] = testDrug1.values
    testBaselineResults = findNeighbors( baselineTrainFactorScores, baselineTestFactorScores, trainY, testY )
    testBaselineResults['drug1'] = testDrug1.values
    
    # Filter for active?
    plotTitle = 'Model Performance - '+accuracyColumn
    if activeFilter:
        factorCutoff = activeMultiplier*testResults.loc[testResults.drug1=='DMSO','distanceToOrigin'].mean()
        activeBool = (testResults.distanceToOrigin>factorCutoff)
        testResults = testResults.loc[activeBool].reset_index(drop=True)
        testBaselineResults = testBaselineResults.loc[activeBool].reset_index(drop=True)
        plotTitle = plotTitle + ' ({} active wells)'.format(activeBool.sum())
        
    # Calculate summary table
    modelList = ['baseline', 'candidate']
    summaryResults = pd.DataFrame(modelList, columns=['model'])
    summaryResults.loc[0, 'BestCorrect'] = testBaselineResults['guess1Correct'].mean()
    summaryResults.loc[0, 'Top5Correct'] = testBaselineResults['guessTop5Correct'].mean()
    summaryResults.loc[0, 'MSE'] = (testBaselineResults['distanceToCorrectNormalized']**2).mean()
    summaryResults.loc[1, 'BestCorrect'] = testResults['guess1Correct'].mean()
    summaryResults.loc[1, 'Top5Correct'] = testResults['guessTop5Correct'].mean()
    summaryResults.loc[1, 'MSE'] = (testResults['distanceToCorrectNormalized']**2).mean()
    print(summaryResults)
    
    # Make barplot
    fig, (ax1, ax2, ax3) = mp.pyplot.subplots(ncols=3)
    sns.barplot(x='model', y='BestCorrect', ax=ax1, data=summaryResults)
    ax1.set(title='Top 1 Accuracy')
    ax1.set(ylim=(0, 1))
    sns.barplot(x='model', y='Top5Correct', ax=ax2, data=summaryResults)
    ax2.set(title='Top 5 Accuracy')
    ax2.set(ylim=(0, 1))
    sns.barplot(x='model', y='MSE', ax=ax3, data=summaryResults)
    ax3.set(title='MSE')
    fig.suptitle(plotTitle)
    fig.show()
    
def plotClustermap( trainfactorScores, testfactorScores, trainDF, testDF, metric='max', method='ward', wiggle=0 ):
    # Fit linkage via training set
    trainingDrugs, _, dCorrelationMatrix, maxDistanceMatrix, normalizedMaxDistanceMatrix, meanDistanceMatrix, MSEMatrix = getDistanceMatrix( trainfactorScores, trainfactorScores, trainDF, trainDF, wiggle=wiggle )
    _, testingDrugs, dCorrelationMatrixTest, maxDistanceMatrixTest, normalizedMaxDistanceMatrixTest, meanDistanceMatrixTest, MSEMatrixTest = getDistanceMatrix( trainfactorScores, testfactorScores, trainDF, testDF, wiggle=wiggle )
    if metric=='max':
        linkageMatrix = linkage(squareform(maxDistanceMatrix, checks=False), method=method)
        distanceMatrix = maxDistanceMatrix
        distanceMatrixTest = maxDistanceMatrixTest
    elif metric=='mean':
        linkageMatrix = linkage(squareform(meanDistanceMatrix, checks=False), method=method)
        distanceMatrix = meanDistanceMatrix
        distanceMatrixTest = meanDistanceMatrixTest
    elif metric=='mse':
        linkageMatrix = linkage(squareform(MSEMatrix, checks=False), method=method)
        distanceMatrix = MSEMatrix
        distanceMatrixTest = MSEMatrixTest
    elif metric=='dcorr':
        dCorrelationMatrix = 1-dCorrelationMatrix
        dCorrelationMatrix[np.isnan(dCorrelationMatrix)] = 0
        dCorrelationMatrixTest = 1-dCorrelationMatrixTest
        linkageMatrix = linkage(squareform(dCorrelationMatrix.round(decimals=4)), method=method)
        distanceMatrix = dCorrelationMatrix
        distanceMatrixTest = dCorrelationMatrixTest

    # Make training colormap
    trainingDrugInfoTable = pd.merge_ordered( pd.Series( trainingDrugs, name='drug1' ), trainDF[['drug1', 'target', 'targetType', 'compoundClass', 'mechanism']].groupby('drug1').agg(pd.Series.mode), how='left', on='drug1' )
    trainingTargetUnique = trainingDrugInfoTable.target.unique()
    targetColorMap = dict(zip(trainingTargetUnique, sns.color_palette("dark", len(trainingTargetUnique))))

    # Make testing colormap
    testingDrugUnique = testDF.drug1.unique()
    testingDrugInfoTable = pd.merge_ordered( pd.Series( testingDrugUnique, name='drug1' ), testDF[['drug1', 'target', 'targetType', 'compoundClass', 'mechanism']].groupby('drug1').agg(pd.Series.mode), how='left', on='drug1' )

    # Make training plot
    distanceDF = pd.DataFrame( distanceMatrix, columns = trainingDrugs )
    distanceDF.index = trainingDrugs
    gTrain = sns.clustermap(distanceDF, row_linkage=linkageMatrix, col_linkage=linkageMatrix, cbar_pos=None, col_cluster=True, row_cluster=True, figsize=(11,11))
    for tick_label in gTrain.ax_heatmap.axes.get_yticklabels():
        tick_text = tick_label.get_text()
        target = trainingDrugInfoTable.loc[trainingDrugInfoTable.drug1==tick_text, 'target'].values
        tick_label.set_color(targetColorMap[target[0]])
        if any(trainingDrugInfoTable.loc[trainingDrugInfoTable.drug1==tick_text, 'mechanism'] == 'activator'):
            tick_label.set(weight='bold')
    for label in trainingDrugInfoTable.target.unique():
        gTrain.ax_col_dendrogram.bar(0, 0, color=targetColorMap[label],
                                label=label, linewidth=0)
    gTrain.ax_col_dendrogram.legend(loc="center", ncol=5)
    gTrain.ax_col_dendrogram.set_title('Compound distance in training set: '+metric, fontsize=20)
    mp.pyplot.subplots_adjust(top=0.94)
    mp.pyplot.show()
    
    # Make testing plot
    distanceDF = pd.DataFrame( distanceMatrixTest, columns = trainingDrugs )
    distanceDF.index = testingDrugs
    gTest = sns.clustermap(distanceDF, row_linkage=linkageMatrix, col_linkage=linkageMatrix, cbar_pos=None, col_cluster=True, row_cluster=True, figsize=(11,11))
    for tick_label in gTest.ax_heatmap.axes.get_yticklabels():
        tick_text = tick_label.get_text()
        target = testingDrugInfoTable.loc[testingDrugInfoTable.drug1==tick_text, 'target'].values
        tick_label.set_color(targetColorMap[target[0]])
        if any(testingDrugInfoTable.loc[testingDrugInfoTable.drug1==tick_text, 'mechanism'] == 'activator'):
            tick_label.set(weight='bold')
    for label in testingDrugInfoTable.target.unique():
        gTest.ax_col_dendrogram.bar(0, 0, color=targetColorMap[label],
                                label=label, linewidth=0)
    gTest.ax_col_dendrogram.legend(loc="center", ncol=5)
    gTest.ax_col_dendrogram.set_title('Test compound (y) distance vs reference (x): '+metric, fontsize=20)
    mp.pyplot.subplots_adjust(top=0.94)
    mp.pyplot.show()
    return gTrain, gTest
    
    

