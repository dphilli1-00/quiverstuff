# -*- coding: utf-8 -*-
# DataSet and DataLoader classes for Pytorch, for common models using common data sets.

import pandas as pd
import numpy as np
import torch

def coerceToTensor( dataObject ):
    '''Helper function to check data type and coerce to a tensor, returning the names of the rows and columns.
    Returns data, xIndices, colNames'''
    if isinstance(dataObject, pd.DataFrame) or isinstance(dataObject, pd.Series):
        return torch.tensor(dataObject.values.astype(np.float32)), np.array(dataObject.index, dtype='int64'), dataObject.columns.values.tolist()
    elif isinstance(dataObject, np.ndarray):
        return torch.tensor(dataObject.astype(np.float32)), np.array(range(0,dataObject.shape[0]), dtype='int64'), ['feature_'+str(colNum) for colNum in range(1,dataObject.shape[1]+1)]
    elif isinstance (dataObject, torch.Tensor):
        return dataObject, np.array(range(0,dataObject.shape[0]), dtype='int64'), ['feature_'+str(colNum) for colNum in range(1,dataObject.shape[1]+1)]

class DataSet_AE(torch.utils.data.Dataset):
    '''A data set for a tabular autoencoder. Requires a numeric training set for initialization.
    Data can be a pandas table (of only the data columns), a numpy array, or a pytorch tensor.
    Labels can be passed to better support plotting functions, where the autoencoder is meant to 
    represent objects of different classes in the reduced dimensionality space.
    A list of column names will be automatically constructed from the data if the input is a pandas
    data table. If you are passing a numpy array, you can manually pass an xCols to use instead.
    '''
    def __init__(self, trainX, trainLabels=None, xCols=None):
        '''Initialize the data set for use with autoencoders. 
        
        A pandas data frame is recommended for trainX, since it allows the class to remember
        column names for the "toPandas" method. Otherwise, the "toPandas" reconstruction will
        use general feature names like "feature_1" etc unless an xCols is also passed.
        
        Args:
            trainX : The input data. Can be a pd.DataFrame, an np.ndarray, or a torch.Tensor.
                Must have samples down rows (axis 0) and features across columns (axis 1).
            trainLabels: sample identifiers down rows. Can either be a list or None (the default).
            xCols: feature identifiers across columns. Can either be a list or None (the default).'''
        self.trainX, self.rowIndices, self.xCols = coerceToTensor( trainX )
        self.trainLabels = trainLabels
        if trainLabels is not None:
            assert trainLabels.shape[0] == self.trainX.shape[0], 'Number of training data rows must match number of training label rows.'
        if xCols is not None:
            self.xCols = xCols
    
    def __len__(self):
        'Total number of samples'
        return len(self.trainX)
    
    def __getitem__(self, index):
        'Generates one sample of data'
        # Select sample
        sample = self.trainX[index]
        return (sample, sample)

    def toPandas(self):
        'Reconstruct a pandas data frame from the saved data.'
        return pd.DataFrame(self.trainX.numpy(), index=self.rowIndices, columns=self.xCols)
  
class DataSet_Tabular(torch.utils.data.Dataset):
    '''A data set for a tabular regression model. Requires numeric training predictor (trainX) and outcome (trainY) 
    sets for initialization. Can handle single-output, multi-output, and tabular predictions from tabular inputs.
    Data can be a pandas table (of only the data columns), a numpy array, or a pytorch tensor.
    A list of column names will be automatically constructed from the data if the input is a pandas
    data table. If you are passing a numpy array, you can manually pass an xCols to use instead.
    '''
    def __init__(self, trainX, trainY, xCols=None, yCols=None):
        '''Initialize the data set for use with tabular prediction models. 
        
        A pandas data frame is recommended for trainX, since it allows the class to remember
        column names for the "toPandas" method. Otherwise, the "toPandas" reconstruction will
        use general feature names like "feature_1" etc unless an xCols is also passed.
        
        Args:
            trainX : The input data. Can be a pd.DataFrame, an np.ndarray, or a torch.Tensor.
                Must have samples down rows (axis 0) and features across columns (axis 1).
            trainLabels: sample identifiers down rows. Can either be a list or None (the default).
            xCols: feature identifiers across columns. Can either be a list or None (the default).'''
        self.trainX, self.rowIndicesX, self.xCols = coerceToTensor( trainX )
        self.trainY, self.rowIndicesY, self.yCols = coerceToTensor( trainY )
        assert self.trainX.shape[0] == self.trainY.shape[0], 'Number of rows in trainX and trainY must match.'
        if xCols is not None:
            self.xCols = xCols
        if yCols is not None:
            self.yCols = yCols
    
    def __len__(self):
        'Total number of samples'
        return len(self.trainX)
    
    def __getitem__(self, index):
        'Generates one sample of data'
        return (self.trainX[index], self.trainY[index])

    def toPandasX(self):
        'Reconstruct a pandas data frame from the saved X data.'
        return pd.DataFrame(self.trainX.numpy(), index=self.rowIndicesX, columns=self.xCols)
    
    def toPandasY(self):
        'Reconstruct a pandas data frame from the saved Y data.'
        return pd.DataFrame(self.trainY.numpy(), index=self.rowIndicesY, columns=self.yCols)
