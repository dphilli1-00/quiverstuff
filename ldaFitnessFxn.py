''' ldaFitnessFxn.py

'''
import pdb
from sklearn import discriminant_analysis
from sklearn.preprocessing import StandardScaler
import numpy as np
import pandas as pd
import warnings
# from sklearn.exceptions import UserWarning
# DataConversionWarning produced during imputation, nothing to worry about
# warnings.filterwarnings(action='ignore', category=UserWarning)
# import matplotlib.pyplot as plt


def ldaFitnessFxn(state, **kwargs):
    # print('asdf')
    # pdb.set_trace()
    if np.sum(state) < 1:
        fitness = -1*np.inf
        return fitness
    wft = kwargs['kwargs'][0]  # well feature table
    featureList = kwargs['kwargs'][1]  # list of dataframe features
    ''' Partitioning data
    Two ideas for this - can be random selection of plates or a fixed set of in- and
    out-of-sample plates for the whole run.
    '''
    plateList = pd.unique(wft['PlateId'])
    randomPlateList = np.random.permutation(plateList)
    trainPlates = randomPlateList[0:6]
    testPlates = randomPlateList[6:12]

    ''' Preprocessing '''
    trainTable = wft[wft['PlateId'].isin(trainPlates)]
    testTable = wft[wft['PlateId'].isin(testPlates)]
    stateFeatures = [feature for (feature, state_i) in zip(featureList, state) if state_i > 0]
    trainMatrix = trainTable[stateFeatures].values
    trainY = trainTable['GenoCoarse']
    testMatrix = testTable[stateFeatures].values
    testY = testTable['GenoCoarse']
    scaler = StandardScaler()
    stdTrainMatrix = scaler.fit_transform(trainMatrix)
    stdTestMatrix = scaler.transform(testMatrix)
    # pdb.set_trace()

    ''' Run LDA '''
    lda = discriminant_analysis.LinearDiscriminantAnalysis(solver='svd')
    lda.fit(stdTrainMatrix, trainY)
    testProjection = lda.transform(stdTestMatrix)
    fitness = compute_ssmd(testProjection, testY)
    print(fitness)
    fitness -= 0.5*np.sum(state)
    # pdb.set_trace()
    return fitness


def compute_ssmd(data, grouping):
    # print('asdf')
    groupOne = grouping.values == 'KO'
    groupTwo = np.logical_not(groupOne)
    # pdb.set_trace()
    muOne = np.nanmean(data[groupOne])
    muTwo = np.nanmean(data[groupTwo])
    varOne = np.var(data[groupOne])
    varTwo = np.var(data[groupTwo])
    ssmd = np.abs((muOne - muTwo) / np.sqrt(varOne + varTwo))
    # pdb.set_trace()
    return ssmd
