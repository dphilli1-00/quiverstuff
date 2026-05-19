# -*- coding: utf-8 -*-

from qstate_ml import nn
import os
import pandas as pd
import numpy as np
import torch
import warnings

#%% Make Test Class
class SyntheticData():
    def __init__(self):
        self.dataMatrix = np.array(range(1,36)).reshape([7,5])
        self.dataMatrix2 = np.array(range(36,71)).reshape([7,5])
        self.rowIndices = np.array(range(0, self.dataMatrix.shape[0]))
        self.rowIndices_reverse = np.flip(self.rowIndices)
        self.colNames = ['synthetic_'+str(colNum) for colNum in range(1,self.dataMatrix.shape[1]+1)]
        self.colNames2 = ['synthetic2_'+str(colNum) for colNum in range(1,self.dataMatrix2.shape[1]+1)]

#%% Run AE tests  
def test_ae_methods():
    data = SyntheticData()
    dataSet = nn.DataSets.DataSet_AE( data.dataMatrix )
    dataSet.trainX
    dataSet.xCols
    dataSet.rowIndices
    dataSet.toPandas()
    dataSet[0]
    dataSet.__len__()
    
def test_ae_data():
    data = SyntheticData()
    dataSet = nn.DataSets.DataSet_AE( data.dataMatrix )
    assert isinstance( dataSet[0][0], torch.Tensor ), 'Numpy array should be converted to tensor for training, but this was not successful'
    assert ( dataSet.trainX.numpy() == data.dataMatrix ).all(), 'Numpy array not converted correctly in the autoencoder DataSet class.'
    dataSet = nn.DataSets.DataSet_AE( pd.DataFrame(data.dataMatrix) )
    assert isinstance( dataSet[0][0], torch.Tensor ), 'Pandas data frame should be converted to tensor for training, but this was not successful'
    assert ( dataSet.trainX.numpy() == data.dataMatrix ).all(), 'Pandas Data Table not converted correctly in the autoencoder DataSet class.'
    dataSet = nn.DataSets.DataSet_AE( torch.tensor(data.dataMatrix) )
    assert isinstance( dataSet[0][0], torch.Tensor ), 'Input tensor should be retained for training, but maintaining the data type was not successful'
    assert ( dataSet.trainX.numpy() == data.dataMatrix ).all(), 'Torch tensor not converted correctly in the autoencoder DataSet class.'
    
def test_ae_colNames():
    data = SyntheticData()
    dataSet = nn.DataSets.DataSet_AE( data.dataMatrix, xCols = data.colNames )
    assert dataSet.xCols == data.colNames, 'xCols not conveyed correctly in the autoencoder DataSet class.'
    dataSet = nn.DataSets.DataSet_AE( data.dataMatrix )
    assert len(dataSet.xCols) == data.dataMatrix.shape[1], 'xCols default for numpy is the wrong length in the autoencoder DataSet class.'
    dataSet = nn.DataSets.DataSet_AE( pd.DataFrame(data.dataMatrix, columns=data.colNames ) )
    assert dataSet.xCols == data.colNames, 'Pandas xCols not retrieved correctly in the autoencoder DataSet class.'
    dataSet = nn.DataSets.DataSet_AE( pd.DataFrame(data.dataMatrix, columns=data.colNames2 ) )
    assert dataSet.xCols == data.colNames2, 'Pandas xCols not retrieved correctly in the autoencoder DataSet class.'
    dataSet = nn.DataSets.DataSet_AE( torch.tensor(data.dataMatrix) )
    assert len(dataSet.xCols) == data.dataMatrix.shape[1], 'xCols default for torch tensors is the wrong length in the autoencoder DataSet class.'
    
def test_ae_rowNames():
    data = SyntheticData()
    dataSet = nn.DataSets.DataSet_AE( data.dataMatrix )
    assert (dataSet.rowIndices == data.rowIndices).all(), 'Default rowIndices for numpy array not constructed correctly in the autoencoder DataSet class.'
    dataSet = nn.DataSets.DataSet_AE( pd.DataFrame(data.dataMatrix) )
    assert (dataSet.rowIndices == data.rowIndices).all(), 'Default rowIndices for pandas data frame not constructed correctly in the autoencoder DataSet class.'
    dataSet = nn.DataSets.DataSet_AE( torch.tensor(data.dataMatrix) )
    assert (dataSet.rowIndices == data.rowIndices).all(), 'Default rowIndices for torch tensor not constructed correctly in the autoencoder DataSet class.'
    dataSet = nn.DataSets.DataSet_AE( pd.DataFrame(data.dataMatrix, index=data.rowIndices ) )
    assert (dataSet.rowIndices == data.rowIndices).all(), 'rowIndices for pandas data frame not retrieved correctly in the autoencoder DataSet class.'
    dataSet = nn.DataSets.DataSet_AE( pd.DataFrame(data.dataMatrix, index=data.rowIndices_reverse ) )
    assert (dataSet.rowIndices == data.rowIndices_reverse).all(), 'rowIndices for pandas data frame not retrieved correctly in the autoencoder DataSet class.'

def test_ae_pandas():
    data = SyntheticData()
    testFrame = pd.DataFrame( data.dataMatrix, columns=data.colNames, index=data.rowIndices ) 
    dataSet = nn.DataSets.DataSet_AE( testFrame )
    assert (dataSet.toPandas() == testFrame).all().all(), 'Pandas table not reconstructing correctly from autoencoder DataSet class.'
    testFrame = pd.DataFrame( data.dataMatrix2, columns=data.colNames2, index=data.rowIndices_reverse ) 
    dataSet = nn.DataSets.DataSet_AE( testFrame )
    assert (dataSet.toPandas() == testFrame).all().all(), 'Pandas table not reconstructing correctly from autoencoder DataSet class.'

def test_ae_getItem():
    data = SyntheticData()
    dataSet = nn.DataSets.DataSet_AE( data.dataMatrix )
    targetTensor = torch.tensor( data.dataMatrix[0] )
    assert (dataSet.__getitem__(0)[0] == (targetTensor, targetTensor)[0]).all(), 'getitem method not returning expected value in autoencoder DataSet class.'
    targetTensor = torch.tensor( data.dataMatrix[[3,4]] )
    assert (dataSet[[3,4]][0] == (targetTensor, targetTensor)[0]).all(), 'getitem method not returning expected value for the minibatch case in autoencoder DataSet class.'
    
#%% Run tabular tests  
def test_tab_methods():
    data = SyntheticData()
    dataSet = nn.DataSets.DataSet_Tabular(data.dataMatrix, data.dataMatrix2)
    dataSet.trainX
    dataSet.trainY
    dataSet.xCols
    dataSet.yCols
    dataSet.rowIndicesX
    dataSet.rowIndicesY
    dataSet.toPandasX()
    dataSet.toPandasY()
    dataSet.__getitem__(0)
    dataSet.__len__()
    
def test_tab_data():
    data = SyntheticData()
    dataSet = nn.DataSets.DataSet_Tabular(data.dataMatrix, data.dataMatrix2)
    assert isinstance( dataSet[0][0], torch.Tensor ), 'Numpy array should be converted to tensor for training, but this was not successful'
    assert isinstance( dataSet[0][1], torch.Tensor ), 'Numpy array should be converted to tensor for training, but this was not successful'
    assert ( dataSet.trainX.numpy() == data.dataMatrix ).all(), 'Numpy array not converted correctly to input tensor in the tabular DataSet class.'
    assert ( dataSet.trainY.numpy() == data.dataMatrix2 ).all(), 'Numpy array not converted correctly to output tensor in the tabular DataSet class.'
    assert len( dataSet.trainX ) == len( dataSet.trainY ), 'Input and output do not match lengths in the tabular DataSet class.'
    dataSet = nn.DataSets.DataSet_Tabular( pd.DataFrame( data.dataMatrix ), pd.DataFrame( data.dataMatrix2 ) )
    assert isinstance( dataSet[0][0], torch.Tensor ), 'Pandas should be converted to tensor for training, but this was not successful'
    assert isinstance( dataSet[0][1], torch.Tensor ), 'Pandas should be converted to tensor for training, but this was not successful'
    assert ( dataSet.trainX.numpy() == data.dataMatrix ).all(), 'Pandas Data Table not converted correctly to input tensor in the tabular DataSet class.'
    assert ( dataSet.trainY.numpy() == data.dataMatrix2 ).all(), 'Pandas Data Table not converted correctly to output tensor in the tabular DataSet class.'
    dataSet = nn.DataSets.DataSet_Tabular( torch.tensor( data.dataMatrix ), torch.tensor( data.dataMatrix2 ) )
    assert isinstance( dataSet[0][0], torch.Tensor ), 'Input tensor should be retained for training, but maintaining the data type was not successful'
    assert isinstance( dataSet[0][1], torch.Tensor ), 'Input tensor should be retained for training, but maintaining the data type was not successful'
    assert ( dataSet.trainX.numpy() == data.dataMatrix ).all(), 'Torch tensor not converted correctly to input tensor in the tabular DataSet class.'
    assert ( dataSet.trainY.numpy() == data.dataMatrix2 ).all(), 'Torch tensor not converted correctly to output tensor in the tabular DataSet class.'
    
def test_tab_colNames():
    data = SyntheticData()
    dataSet = nn.DataSets.DataSet_Tabular(data.dataMatrix, data.dataMatrix2, xCols = data.colNames)
    assert dataSet.xCols == data.colNames, 'xCols not conveyed correctly in the tabular DataSet class.'
    dataSet = nn.DataSets.DataSet_Tabular(data.dataMatrix, data.dataMatrix2 )
    assert len(dataSet.xCols) == data.dataMatrix.shape[1], 'xCols default for numpy is the wrong length in the tabular DataSet class.'
    dataSet = nn.DataSets.DataSet_Tabular( pd.DataFrame( data.dataMatrix, columns=data.colNames ), pd.DataFrame( data.dataMatrix2, columns=data.colNames2 ) )
    assert dataSet.xCols == data.colNames, 'Pandas xCols not retrieved correctly for the input data in the tabular DataSet class.'
    assert dataSet.yCols == data.colNames2, 'Pandas xCols not retrieved correctly for the output data in the tabular DataSet class.'
    dataSet = nn.DataSets.DataSet_Tabular( torch.tensor( data.dataMatrix ), torch.tensor( data.dataMatrix2 ) )
    assert len(dataSet.xCols) == data.dataMatrix.shape[1], 'xCols default for torch input tensors is the wrong length in the tabular DataSet class.'
    assert len(dataSet.yCols) == data.dataMatrix2.shape[1], 'yCols default for torch output tensors is the wrong length in the tabular DataSet class.'
    
def test_tab_rowNames():
    data = SyntheticData()
    dataSet = nn.DataSets.DataSet_Tabular(data.dataMatrix, data.dataMatrix2)
    assert (dataSet.rowIndicesX == data.rowIndices).all(), 'Default rowIndices for numpy array not constructed correctly for input tensor in the tabular DataSet class.'
    assert (dataSet.rowIndicesY == data.rowIndices).all(), 'Default rowIndices for numpy array not constructed correctly for output tensor in the tabular DataSet class.'
    dataSet = nn.DataSets.DataSet_Tabular( pd.DataFrame( data.dataMatrix ), pd.DataFrame( data.dataMatrix2 ) )
    assert (dataSet.rowIndicesX == data.rowIndices).all(), 'Default rowIndices for pandas data frame not constructed correctly for input tensor in the tabular DataSet class.'
    assert (dataSet.rowIndicesY == data.rowIndices).all(), 'Default rowIndices for pandas data frame not constructed correctly for output tensor in the tabular DataSet class.'
    dataSet = nn.DataSets.DataSet_Tabular( torch.tensor( data.dataMatrix ), torch.tensor( data.dataMatrix2 ) )
    assert (dataSet.rowIndicesX == data.rowIndices).all(), 'Default rowIndices for torch tensor not constructed correctly for input tensor in the tabular DataSet class.'
    assert (dataSet.rowIndicesY == data.rowIndices).all(), 'Default rowIndices for torch tensor not constructed correctly for output tensor in the tabular DataSet class.'
    dataSet = nn.DataSets.DataSet_Tabular( pd.DataFrame( data.dataMatrix, index=data.rowIndices ), pd.DataFrame( data.dataMatrix2, index=data.rowIndices_reverse ) )
    assert (dataSet.rowIndicesX == data.rowIndices).all(), 'rowIndices for pandas data frame not constructed correctly for input tensor in the tabular DataSet class.'
    assert (dataSet.rowIndicesY == data.rowIndices_reverse).all(), 'rowIndices for pandas data frame not constructed correctly for output tensor in the tabular DataSet class.'
    
def test_tab_pandas():
    data = SyntheticData()
    xFrame =  pd.DataFrame( data.dataMatrix, index=data.rowIndices, columns=data.colNames )
    yFrame =  pd.DataFrame( data.dataMatrix, index=data.rowIndices_reverse, columns=data.colNames2 )
    dataSet = nn.DataSets.DataSet_Tabular(xFrame, yFrame)
    assert (dataSet.toPandasX() == xFrame).all().all(), 'Pandas input table not reconstructing correctly from tabular DataSet class.'
    assert (dataSet.toPandasY() == yFrame).all().all(), 'Pandas output table not reconstructing correctly from tabular DataSet class.'
    
def test_tab_getItem():
    data = SyntheticData()
    dataSet = nn.DataSets.DataSet_Tabular(data.dataMatrix, data.dataMatrix2)
    targetTensorX = torch.tensor( data.dataMatrix[0] )
    targetTensorY = torch.tensor( data.dataMatrix2[0] )
    assert (torch.stack(dataSet[0]) == torch.stack( (targetTensorX, targetTensorY) )).all(), 'getitem method not returning expected value in tabular DataSet class.'
    targetTensorX = torch.tensor( data.dataMatrix[[3,4]])
    targetTensorY = torch.tensor( data.dataMatrix2[[3,4]] )
    assert (torch.stack(dataSet[[3,4]]) == torch.stack( (targetTensorX, targetTensorY) )).all(), 'getitem method not returning expected  for the minibatch case in tabular DataSet class.'
    
    
    
    