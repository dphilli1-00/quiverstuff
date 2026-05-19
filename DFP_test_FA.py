# -*- coding: utf-8 -*-
"""
Created on Mon Apr 27 10:35:03 2020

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
import matplotlib as mp
import seaborn as sns

mp.rcParams['figure.figsize'] = 10, 7

#%% Data in
# Load
os.chdir("E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev")
zipFileName = "E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev/Data/combinedPilotData.zip"
featureTable = qs.ReadTableFromZip( zipFileName )
featureTable = qs.clean_sft( featureTable )

# Remove toxic drugs
featureTable = featureTable.loc[~featureTable.drug1.isin(['Tetracaine', 'Ethanol', '3-APPA']),]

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

#%% Preprocess

# Fit training data
trainX, trainY, transformer = qs.sft_to_xy(trainDF, xColsNoFollow, 'drug1', 
                                 median_impute=True, standardizeX=True, returnScaler=True)

# Apply to holdout data
testX, testY = qs.sft_to_xy(testDF, xColsNoFollow, 'drug1', 
                                 median_impute=True, standardizeX=False, returnScaler=False)
testX = transformer.transform(testX)


#%% Dimension Reduction
n_components=10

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
        
pcaFactorScores, pcaModel = pcaBaseline( trainX, n_components=n_components )


# Factor Analysis
def efaTest( xMatrix, n_components=10 ):
    efaModel = decomposition.FactorAnalysis(n_components=n_components, random_state=0, svd_method='lapack', tol=1e-8, max_iter=10000)
    efaModel.fit(xMatrix)
    factorScores = efaModel.transform(xMatrix)
    factorScores = pd.DataFrame(factorScores,columns=['FA'+str(x) for x in range(1,n_components+1)])
    return factorScores, efaModel

efaFactorScores, efaModel = efaTest( trainX, n_components=n_components )

# Rotated Factor Analysis
def efaRotatedTest( xMatrix, n_components=10, method='minres', rotation=None ):
    efaModel = FactorAnalyzer(n_factors=n_components, method=method, rotation=rotation, is_corr_matrix=False)
    efaModel.fit(xMatrix)
    factorScores = efaModel.transform(xMatrix)
    factorScores = pd.DataFrame(factorScores,columns=['FA'+str(x) for x in range(1,n_components+1)])
    return factorScores, efaModel

efaRotatedFactorScores, efaRotatedModel = efaRotatedTest( trainX, n_components=n_components, method='ml', rotation=None )

# Examine EFA factors
fittedComponents = pd.DataFrame(efaModel.components_.T)
fittedComponents['variable'] = xColsNoFollow

# Examine Factor Loadings
efaFactorScores['drug1'] = trainY.values
efaFactorScores['drug1Concentration'] = trainDF.drug1Concentration.values
sns.scatterplot(x='FA1', y='FA2', hue='drug1', data=efaFactorScores )
sns.scatterplot(x='FA1', y='FA2', hue='drug1Concentration', data=efaFactorScores.loc[efaFactorScores.drug1=='CGP 35348'] )
sns.scatterplot(x='FA1', y='FA2', hue='drug1Concentration', data=efaFactorScores.loc[efaFactorScores.drug1=='Amitriptyline'] )
sns.scatterplot(x='FA1', y='FA2', hue='drug1Concentration', data=efaFactorScores.loc[efaFactorScores.drug1=='Linopirdine dihydrochloride'] )
sns.scatterplot(x='FA1', y='FA2', hue='drug1Concentration', data=efaFactorScores.loc[efaFactorScores.drug1=='FPL 64176'] )

# Convenience function
def calculateAccuracy( factorScores, testfactorScores, trainDF, testDF, modelType, n_components, n_preds):
    colNames = [modelType+str(x) for x in range(1,n_components+1)]
    testfactorScores = pd.DataFrame(testfactorScores,columns=colNames)
    nbrs = neighbors.NearestNeighbors(n_neighbors=factorScores.shape[0], algorithm='brute').fit(factorScores)
    testDistances, testIndices = nbrs.kneighbors(testfactorScores)
    testfactorScores['drug1'] = testDF.drug1.values
    testfactorScores['drug1Concentration'] = testDF.drug1Concentration.values
    trainY = trainDF.drug1
    for predIdx in range(1,n_preds+1):
        testfactorScores.loc[:,'drugPred'+str(predIdx)] = trainY.iloc[testIndices[:,predIdx-1]].values
    for rowIdx in range(0,testfactorScores.shape[0]):
        correctLabel = testfactorScores.loc[0,'drug1']
        testfactorScores.loc[rowIdx,'distanceToCorrect'] = \
            next(testDistances[rowIdx,location] for location, x in enumerate(testIndices[rowIdx,:]) if trainY.iloc[x]==correctLabel)
        if testfactorScores.loc[rowIdx, 'drug1'] in testfactorScores.loc[rowIdx,['drugPred'+str(x) for x in range(1,n_preds+1)]].values:
            testfactorScores.loc[rowIdx, 'guessTop5Correct'] = True
        else:
            testfactorScores.loc[rowIdx, 'guessTop5Correct'] = False
    testfactorScores['guess1Correct'] = testfactorScores.drug1 == testfactorScores.drugPred1
    testfactorScores['distanceToOrigin'] = (testfactorScores[colNames]**2).sum(axis=1)**(1/2)
    testfactorScores['distanceToTestMean'] = ((testfactorScores[colNames]-testfactorScores[colNames].mean())**2).sum(axis=1)**(1/2)
    testfactorScores['distanceToCorrectNormalized'] = testfactorScores['distanceToCorrect'] / testfactorScores['distanceToTestMean'].mean()
    return testfactorScores

def getProjections( testX, trainX, loadings, uniquenesses ):
    # this applies sklearn-like transformations to the factor analyzer package.
    Ih = np.eye(len(loadings.T))
    Wpsi = loadings.T / uniquenesses
    cov_z = np.linalg.inv(Ih + np.dot(Wpsi, loadings))
    initialProjection = np.dot(testX, Wpsi.T)
    testfactorScores = np.dot(initialProjection, cov_z)
    initialProjectionTrain = np.dot(trainX, Wpsi.T)
    trainfactorScores = np.dot(initialProjectionTrain, cov_z)
    # # this applies Bartlett method
    Smat = loadings
    Ih = np.eye(len(loadings))
    Umat = uniquenesses*Ih
    loadingsSVD = np.linalg.inv( np.matmul( np.matmul(Smat.T, np.linalg.inv(Umat)), Smat) )
    betaWights = np.matmul( np.matmul(loadingsSVD, Smat.T), np.linalg.inv(Umat))
    testfactorScoresBartlett = np.dot(testX, betaWights.T )
    trainfactorScoresBartlett = np.dot(trainX, betaWights.T )
    return testfactorScores, trainfactorScores, testfactorScoresBartlett, trainfactorScoresBartlett

# Test
def testModel( trainDF, testDF, xCols, modelType='FA', n_components=10, n_preds=5, method='minres' ):
    # Partitian data
    trainX, trainY, transformer = qs.sft_to_xy(trainDF, xCols, 'drug1', 
                                     median_impute=True, standardizeX=True, returnScaler=True)
    testX, testY = qs.sft_to_xy(testDF, xCols, 'drug1', 
                                     median_impute=True, standardizeX=False, returnScaler=False)
    testX = transformer.transform(testX)
    
    # Fit model
    if modelType=='FA':
        factorScores, fittedModel = efaTest( trainX, n_components=n_components )
        testfactorScores = fittedModel.transform(testX)
    elif modelType=='PC':
        factorScores, fittedModel = pcaBaseline( trainX, n_components=n_components )
        testfactorScores = fittedModel.transform(testX)
    elif modelType=='rotatedFA':
        factorScores, fittedModel = efaRotatedTest( trainX, n_components=n_components, method=method )
        testfactorScores, trainfactorScores, testfactorScoresBartlett, trainfactorScoresBartlett = getProjections( testX, trainX, fittedModel.loadings_, fittedModel.get_uniquenesses() )
    else:
        raise Exception('Unknown model type')
    
    # Apply to holdout data

    if modelType=='rotatedFA':
        # Unrotated regular
        testfactorScores1 = calculateAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, modelType, n_components, n_preds)
        testfactorScores1['rotation'] = 'none'
        testfactorScores1['projection'] = 'sklearn'
        
        # Unrotated Bartlett
        testfactorScores2 = calculateAccuracy( trainfactorScoresBartlett, testfactorScoresBartlett, trainDF, testDF, modelType, n_components, n_preds)
        testfactorScores2['rotation'] = 'none'
        testfactorScores2['projection'] = 'bartlett'
        
        if n_components==1:
            testfactorScores3 = testfactorScores1.copy(deep=True)
            testfactorScores3['rotation'] = 'varimax'
            testfactorScores3['projection'] = 'sklearn'
            testfactorScores4 = testfactorScores2.copy(deep=True)
            testfactorScores4['rotation'] = 'varimax'
            testfactorScores4['projection'] = 'bartlett'
            testfactorScores5 = testfactorScores1.copy(deep=True)
            testfactorScores5['rotation'] = 'promax'
            testfactorScores5['projection'] = 'sklearn'
            testfactorScores6 = testfactorScores2.copy(deep=True)
            testfactorScores6['rotation'] = 'promax'
            testfactorScores6['projection'] = 'bartlett'
        else:
            # Varimax regular
            rotator = Rotator(method='oblimin')
            newLoadings = rotator.fit_transform( fittedModel.loadings_ )
            testfactorScores, trainfactorScores, testfactorScoresBartlett, trainfactorScoresBartlett = getProjections( testX, trainX, newLoadings, fittedModel.get_uniquenesses() )
            testfactorScores3 = calculateAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, modelType, n_components, n_preds)
            testfactorScores3['rotation'] = 'oblimin'
            testfactorScores3['projection'] = 'sklearn'
            
            # Varimax Bartlett
            testfactorScores4 = calculateAccuracy( trainfactorScoresBartlett, testfactorScoresBartlett, trainDF, testDF, modelType, n_components, n_preds)
            testfactorScores4['rotation'] = 'oblimin'
            testfactorScores4['projection'] = 'bartlett'
            
            # promax regular
            rotator = Rotator(method='promax')
            newLoadings = rotator.fit_transform( fittedModel.loadings_ )
            testfactorScores, trainfactorScores, testfactorScoresBartlett, trainfactorScoresBartlett = getProjections( testX, trainX, newLoadings, fittedModel.get_uniquenesses() )
            testfactorScores5 = calculateAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, modelType, n_components, n_preds)
            testfactorScores5['rotation'] = 'promax'
            testfactorScores5['projection'] = 'sklearn'
            
            # promax Bartlett
            testfactorScores6 = calculateAccuracy( trainfactorScoresBartlett, testfactorScoresBartlett, trainDF, testDF, modelType, n_components, n_preds)
            testfactorScores6['rotation'] = 'promax'
            testfactorScores6['projection'] = 'bartlett'
        
        # combine
        testfactorScores = pd.concat( [testfactorScores1, testfactorScores2, testfactorScores3, testfactorScores4, testfactorScores5, testfactorScores6] )
        testfactorScores.reset_index(inplace=True, drop=True)
    elif modelType=='PC':
        normalization = factorScores.std()
        testfactorScores = calculateAccuracy( factorScores, testfactorScores, trainDF, testDF, modelType, n_components, n_preds)
        factorScores2 = factorScores/normalization
        testfactorScores2 = testfactorScores[normalization.index.values]/normalization
        testfactorScores2 = calculateAccuracy( factorScores2, testfactorScores2.to_numpy(), trainDF, testDF, modelType, n_components, n_preds)

        testfactorScores['rotation'] = 'none'
        testfactorScores['projection'] = 'sklearn'
        
        testfactorScores2['rotation'] = 'none'
        testfactorScores2['projection'] = 'normalized'
        
        testfactorScores = pd.concat( [testfactorScores, testfactorScores2] )
        testfactorScores.reset_index(inplace=True, drop=True)
    else:
        testfactorScores = calculateAccuracy( factorScores, testfactorScores, trainDF, testDF, modelType, n_components, n_preds)
        testfactorScores['rotation'] = 'none'
        testfactorScores['projection'] = 'sklearn'
    return testfactorScores

#%% Evaluate candidates
testFactorScores = testModel( trainDF, testDF, xColsNoFollow, modelType='FA', n_components=22 )
testPCAScores = testModel( trainDF, testDF, xColsNoFollow, modelType='PC', n_components=22 )
testRotatedScores = testModel( trainDF, testDF, xColsNoFollow, modelType='rotatedFA', n_components=22 )

maxComponents = 40

def computeModelPerformance( efaResults, testFactorScores, componentIDx ):
        factorCutoff = 2*testFactorScores.loc[testFactorScores.drug1=='DMSO','distanceToTestMean'].mean()
        efaResults.loc[componentIDx, 'nComponents'] = componentIDx+1
        efaResults.loc[componentIDx, 'N'] = testFactorScores.shape[0]
        efaResults.loc[componentIDx, 'activeN'] = (testFactorScores.distanceToTestMean>factorCutoff).sum()
        efaResults.loc[componentIDx, 'activeBestCorrect'] = testFactorScores.loc[testFactorScores.distanceToTestMean>factorCutoff,'guess1Correct'].mean()
        efaResults.loc[componentIDx, 'activeTop5Correct'] = testFactorScores.loc[testFactorScores.distanceToTestMean>factorCutoff,'guessTop5Correct'].mean()
        efaResults.loc[componentIDx, 'activeMSE'] = (testFactorScores.loc[testFactorScores.distanceToTestMean>factorCutoff,'distanceToCorrectNormalized']**2).mean()
        efaResults.loc[componentIDx, 'BestCorrect'] = testFactorScores['guess1Correct'].mean()
        efaResults.loc[componentIDx, 'Top5Correct'] = testFactorScores['guessTop5Correct'].mean()
        efaResults.loc[componentIDx, 'MSE'] = (testFactorScores['distanceToCorrectNormalized']**2).mean()
        efaResults.loc[componentIDx, 'rotation'] = testFactorScores.rotation.mode()[0]
        efaResults.loc[componentIDx, 'projection'] = testFactorScores.projection.mode()[0]
        return efaResults

def assessCandidateModel( trainDF, testDF, xCols, maxComponents=20, modelType='EFA', method='minres', rotation=None ):
    columnNames = ['nComponents', 'activeN', 'activeBestCorrect','activeTop5Correct','activeMSE', 'N','BestCorrect','Top5Correct','MSE']
    efaResults = pd.DataFrame(np.zeros([maxComponents,9]), columns=columnNames)
    efaResults['model'] = modelType
    if modelType=='rotatedFA':
        efaResults['method'] = method
        efaResults1 = efaResults.copy(deep=True)
        efaResults2 = efaResults.copy(deep=True)
        efaResults3 = efaResults.copy(deep=True)
        efaResults4 = efaResults.copy(deep=True)
        efaResults5 = efaResults.copy(deep=True)
        efaResults6 = efaResults.copy(deep=True)
    elif modelType=='PC':
        efaResults['method'] = method
        efaResults1 = efaResults.copy(deep=True)
        efaResults2 = efaResults.copy(deep=True)
    else:
        efaResults['method'] = 'mle'
    for componentIDx in range(1,maxComponents):
        print('nComponents = ' + str(componentIDx+1))
        testFactorScores = testModel( trainDF, testDF, xCols, modelType=modelType, n_components=componentIDx+1, method=method )
        if modelType=='rotatedFA':
            efaResults1 = computeModelPerformance( efaResults1, testFactorScores.loc[(testFactorScores.rotation=='none') & (testFactorScores.projection=='sklearn')], componentIDx )
            efaResults2 = computeModelPerformance( efaResults2, testFactorScores.loc[(testFactorScores.rotation=='none') & (testFactorScores.projection=='bartlett')], componentIDx )
            efaResults3 = computeModelPerformance( efaResults3, testFactorScores.loc[(testFactorScores.rotation=='oblimin') & (testFactorScores.projection=='sklearn')], componentIDx )
            efaResults4 = computeModelPerformance( efaResults4, testFactorScores.loc[(testFactorScores.rotation=='oblimin') & (testFactorScores.projection=='bartlett')], componentIDx )
            efaResults5 = computeModelPerformance( efaResults5, testFactorScores.loc[(testFactorScores.rotation=='promax') & (testFactorScores.projection=='sklearn')], componentIDx )
            efaResults6 = computeModelPerformance( efaResults6, testFactorScores.loc[(testFactorScores.rotation=='promax') & (testFactorScores.projection=='bartlett')], componentIDx )
        elif modelType=='PC':
            efaResults1 = computeModelPerformance( efaResults1, testFactorScores.loc[(testFactorScores.rotation=='none') & (testFactorScores.projection=='sklearn')], componentIDx )
            efaResults2 = computeModelPerformance( efaResults2, testFactorScores.loc[(testFactorScores.rotation=='none') & (testFactorScores.projection=='normalized')], componentIDx )
        else:
            efaResults = computeModelPerformance( efaResults, testFactorScores, componentIDx )
    if modelType=='rotatedFA':
        efaResults = pd.concat( [efaResults1, efaResults2, efaResults3, efaResults4, efaResults5, efaResults6] )
        efaResults.reset_index(inplace=True, drop=True)
    elif modelType=='PC':
        efaResults = pd.concat( [efaResults1, efaResults2] )
        efaResults.reset_index(inplace=True, drop=True)
    return efaResults

print('PCA:')
pcaResults = assessCandidateModel( trainDF, testDF, xColsNoFollow, maxComponents=40, modelType='PC')
print('EFA:')
efaResults = assessCandidateModel( trainDF, testDF, xColsNoFollow, maxComponents=40, modelType='FA')
print('rotated:')
efaRotatedResults = assessCandidateModel( trainDF, testDF, xColsNoFollow, maxComponents=40, modelType='rotatedFA')

combinedResults = pd.concat( [efaResults, efaRotatedResults, pcaResults] )
plotData = combinedResults

sns.set(style="ticks", palette="husl")

sns.lineplot( x='nComponents', y='activeBestCorrect', hue='model', style = 'rotation', data=plotData.loc[plotData.projection=='sklearn']).set_title('Active Top 1 Accuracy (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeBestCorrect', hue='projection', style = 'rotation', data=plotData.loc[plotData.model=='rotatedFA']).set_title('Active Top 1 Accuracy (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeTop5Correct', hue='model', style = 'rotation', data=plotData.loc[plotData.projection=='sklearn']).set_title('Active Top 5 Accuracy (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeTop5Correct', hue='projection', style = 'rotation', data=plotData.loc[plotData.model=='rotatedFA']).set_title('Active Top 5 Accuracy (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='BestCorrect', hue='model', style = 'rotation', data=plotData.loc[plotData.projection=='sklearn']).set_title('Top 1 Accuracy (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='BestCorrect', hue='projection', style = 'rotation', data=plotData.loc[plotData.model=='rotatedFA']).set_title('Top 1 Accuracy (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='Top5Correct', hue='model', style = 'rotation', data=plotData.loc[plotData.projection=='sklearn']).set_title('Top 5 Accuracy (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='Top5Correct', hue='projection', style = 'rotation', data=plotData.loc[plotData.model=='rotatedFA']).set_title('Top 5 Accuracy (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeN', hue='model', style = 'rotation', data=plotData.loc[plotData.projection=='sklearn']).set_title('Active Compound Doses (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeN', hue='projection', style = 'rotation', data=plotData.loc[plotData.model=='rotatedFA']).set_title('Active Compound Doses (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeMSE', hue='model', style = 'rotation', data=plotData.loc[plotData.projection=='sklearn']).set_title('Active MSE (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeMSE', hue='projection', style = 'rotation', data=plotData.loc[plotData.model=='rotatedFA']).set_title('Active MSE (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='MSE', hue='model', style = 'rotation', data=plotData.loc[plotData.projection=='sklearn']).set_title('MSE (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='MSE', hue='projection', style = 'rotation', data=plotData.loc[plotData.model=='rotatedFA']).set_title('MSE (Even Plates)', fontsize=20)

sns.scatterplot(x='FA1', y='FA2', hue='drug1', data=testFactorScores )
sns.scatterplot(x='FA1', y='FA2', hue='drug1Concentration', data=testFactorScores.loc[testFactorScores.drug1=='Amitriptyline'] )

sns.lineplot( x='nComponents', y='activeTop5Correct', style = 'projection', data=plotData.loc[plotData.model=='PC']).set_title('Active Top 5 Accuracy (Even Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='MSE', style = 'projection', data=plotData.loc[plotData.model=='PC']).set_title('MSE (Even Plates)', fontsize=20)


#%% EFA exploration
efaModel = FactorAnalyzer(n_factors=22, method='minres', rotation=None, is_corr_matrix=False)
efaModel.fit(trainX)
testfactorScores, trainfactorScores, testfactorScoresBartlett, trainfactorScoresBartlett = getProjections( testX, trainX, efaModel.loadings_, efaModel.get_uniquenesses() )
factorScores = calculateAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, 'rotatedFA', 22, 5)

rotator = Rotator(method='varimax')
varimaxLoadings = rotator.fit_transform( efaModel.loadings_ )
testfactorScores, trainfactorScores, testfactorScoresBartlett, trainfactorScoresBartlett = getProjections( testX, trainX, varimaxLoadings, efaModel.get_uniquenesses() )
varimaxScores = calculateAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, 'rotatedFA', 22, 5)

rotator = Rotator(method='promax')
promaxLoadings = rotator.fit_transform( efaModel.loadings_ )
testfactorScores, trainfactorScores, testfactorScoresBartlett, trainfactorScoresBartlett = getProjections( testX, trainX, promaxLoadings, efaModel.get_uniquenesses() )
promaxScores = calculateAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, 'rotatedFA', 22, 5)

rotator = Rotator(method='oblimin')
obliminLoadings = rotator.fit_transform( efaModel.loadings_ )
testfactorScores, trainfactorScores, testfactorScoresBartlett, trainfactorScoresBartlett = getProjections( testX, trainX, obliminLoadings, efaModel.get_uniquenesses() )
obliminScores = calculateAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, 'rotatedFA', 22, 5)

corrModel = FactorAnalyzer(n_factors=22, method='minres', rotation=None, is_corr_matrix=True)
corrModel.fit(np.corrcoef(trainX.T))
testfactorScores, trainfactorScores, testfactorScoresBartlett, trainfactorScoresBartlett = getProjections( testX, trainX, corrModel.loadings_, corrModel.get_uniquenesses() )
factorScores = calculateAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, 'rotatedFA', 22, 5)

#%% Cross-validation

print('PCA:')
pcaResults2 = assessCandidateModel( testDF, trainDF, xColsNoFollow, maxComponents=40, modelType='PC')
print('EFA:')
efaResults2 = assessCandidateModel( testDF, trainDF, xColsNoFollow, maxComponents=40, modelType='FA')
print('rotated:')
efaRotatedResults2 = assessCandidateModel( testDF, trainDF, xColsNoFollow, maxComponents=40, modelType='rotatedFA')

combinedResults2 = pd.concat( [efaResults2, efaRotatedResults2, pcaResults2] )
plotData2 = combinedResults2

sns.set(style="ticks", palette="husl")
sns.lineplot( x='nComponents', y='activeBestCorrect', hue='model', style = 'rotation', data=plotData2.loc[plotData2.projection=='sklearn']).set_title('Active Top 1 Accuracy (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeBestCorrect', hue='projection', style = 'rotation', data=plotData2.loc[plotData2.model=='rotatedFA']).set_title('Active Top 1 Accuracy (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeTop5Correct', hue='model', style = 'rotation', data=plotData2.loc[plotData2.projection=='sklearn']).set_title('Active Top 5 Accuracy (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeTop5Correct', hue='projection', style = 'rotation', data=plotData2.loc[plotData2.model=='rotatedFA']).set_title('Active Top 5 Accuracy (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='BestCorrect', hue='model', style = 'rotation', data=plotData2.loc[plotData2.projection=='sklearn']).set_title('Top 1 Accuracy (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='BestCorrect', hue='projection', style = 'rotation', data=plotData2.loc[plotData2.model=='rotatedFA']).set_title('Top 1 Accuracy (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='Top5Correct', hue='model', style = 'rotation', data=plotData2.loc[plotData2.projection=='sklearn']).set_title('Top 5 Accuracy (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='Top5Correct', hue='projection', style = 'rotation', data=plotData2.loc[plotData2.model=='rotatedFA']).set_title('Top 5 Accuracy (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeN', hue='model', style = 'rotation', data=plotData2.loc[plotData2.projection=='sklearn']).set_title('Active Compound Doses (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeN', hue='projection', style = 'rotation', data=plotData2.loc[plotData2.model=='rotatedFA']).set_title('Active Compound Doses (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeMSE', hue='model', style = 'rotation', data=plotData2.loc[plotData2.projection=='sklearn']).set_title('Active MSE (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='activeMSE', hue='projection', style = 'rotation', data=plotData2.loc[plotData2.model=='rotatedFA']).set_title('Active MSE (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='MSE', hue='model', style = 'rotation', data=plotData2.loc[plotData2.projection=='sklearn']).set_title('MSE (Odd Plates)', fontsize=20)

sns.lineplot( x='nComponents', y='MSE', hue='projection', style = 'rotation', data=plotData2.loc[plotData2.model=='rotatedFA']).set_title('MSE (Odd Plates)', fontsize=20)


#%% Extra figs

testfactorScores = testModel( trainDF, testDF, xColsNoFollow, modelType='rotatedFA', n_components=10, n_preds=5, method='minres' )

# Examine Factor Loadings
efaRotatedFactorScores = testfactorScores.loc[(testfactorScores.projection=='sklearn')&(testfactorScores.rotation=='none')]
sns.set(style="ticks", palette="husl")
sns.scatterplot(x='rotatedFA1', y='rotatedFA2', hue='drug1Concentration', data=efaRotatedFactorScores.loc[efaRotatedFactorScores.drug1=='Amitriptyline'] ).set_title('Amitriptyline', fontsize=20)
sns.scatterplot(x='rotatedFA1', y='rotatedFA2', hue='drug1Concentration', data=efaRotatedFactorScores.loc[efaRotatedFactorScores.drug1=='Vixotrigine'] ).set_title('Vixotrigine', fontsize=20)
sns.scatterplot(x='rotatedFA1', y='rotatedFA2', hue='drug1Concentration', data=efaRotatedFactorScores.loc[efaRotatedFactorScores.drug1=='NS 19504'] ).set_title('NS 19504', fontsize=20)
sns.scatterplot(x='rotatedFA1', y='rotatedFA2', hue='drug1Concentration', data=efaRotatedFactorScores.loc[efaRotatedFactorScores.drug1=='FPL 64176'] ).set_title('FPL 64176', fontsize=20)
sns.scatterplot(x='rotatedFA1', y='rotatedFA2', hue='drug1Concentration', data=efaRotatedFactorScores.loc[efaRotatedFactorScores.drug1=='Isradipine'] ).set_title('Isradipine', fontsize=20)
sns.scatterplot(x='rotatedFA1', y='rotatedFA2', hue='drug1Concentration', data=efaRotatedFactorScores.loc[efaRotatedFactorScores.drug1=='(S)(-)-Bay K8644'] ).set_title('(S)(-)-Bay K8644', fontsize=20)
sns.scatterplot(x='rotatedFA1', y='rotatedFA2', hue='drug1Concentration', data=efaRotatedFactorScores.loc[efaRotatedFactorScores.drug1=='ML252'] ).set_title('ML252', fontsize=20)
sns.scatterplot(x='rotatedFA1', y='rotatedFA2', hue='drug1Concentration', data=efaRotatedFactorScores.loc[efaRotatedFactorScores.drug1=='OD1'] ).set_title('OD1', fontsize=20)
sns.scatterplot(x='rotatedFA1', y='rotatedFA2', hue='drug1Concentration', data=efaRotatedFactorScores.loc[efaRotatedFactorScores.drug1=='Slotoxin'] ).set_title('Slotoxin', fontsize=20)

# EFA heatmap
efaRotatedFactorScores, efaRotatedModel = efaRotatedTest( trainX, n_components=10, method='minres', rotation='oblimin' )
fittedComponents = pd.DataFrame(efaRotatedModel.loadings_)
fittedComponents.index = xColsNoFollow

cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.clustermap(fittedComponents, cbar_pos=None, cmap=cmap, col_cluster=False, figsize=(11,11), center=0, vmin=-1, vmax=1)

# PCA heatmap
pcaFactorScores, pcaModel = pcaBaseline( trainX, n_components=10 )
fittedComponents = pd.DataFrame(pcaModel.components_.T * np.sqrt(pcaModel.explained_variance_))
fittedComponents.index = xColsNoFollow

cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.clustermap(fittedComponents, cbar_pos=None, cmap=cmap, col_cluster=False, figsize=(11,11), center=0, vmin=-1, vmax=1)


# science meeting figs
combinedResults2 = pd.read_csv('holdoutOddPlates.csv')
plotData2 = combinedResults2.loc[combinedResults2.model!='FA']
dataToOmit=(plotData2.model=='rotatedFA')&(plotData2.projection=='sklearn')
plotData2 = plotData2.loc[~dataToOmit]
plotData2 = plotData2.loc[plotData2.projection!='normalized']

sns.set_palette("muted")
sns.set(style="ticks", font_scale=1.2)
linePlot = sns.lineplot( x='nComponents', y='activeBestCorrect', hue='model', style = 'rotation', data=plotData2)
linePlot.set(ylim=(0, 1))
linePlot.set_title('Active Top 1 Accuracy', fontsize=20)
linePlot.legend(loc='lower right')
linePlot.figure.savefig("top1Accuracy.png", dpi=800)

linePlot = sns.lineplot( x='nComponents', y='activeTop5Correct', hue='model', style = 'rotation', data=plotData2)
linePlot.set(ylim=(0, 1))
linePlot.set_title('Active Top 5 Accuracy', fontsize=20)
linePlot.legend(loc='lower right')
linePlot.figure.savefig("top5Accuracy.png", dpi=800)
