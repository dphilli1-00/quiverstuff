# -*- coding: utf-8 -*-
"""
Created on Tue May 26 11:24:08 2020

@author: Nate
"""

import os
os.chdir("E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev")
from DFP_devReference import prepareData, pcaBaseline, efaRotatedTest, getProjections, plotClustermap, plotAccuracy
os.chdir('C:/Users/Nate/Documents/MATLAB/Analysis/Python Functions/AdvAnalytics_pypack')
import qstate_ml as qs
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn import metrics, preprocessing

#%% Settings

# Data settings
badDrugNames = ['Tetracaine', 'Ethanol', '3-APPA']
sourcesCutoff = 15

# Torch training
n_epochs = 100
batch_size_train = 64
batch_size_test = 100000
learning_rate = 0.01
momentum = 0.5
random_seed = 501

#%% Data in
# Load
os.chdir("E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev")
zipFileName = "E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev/Data/combinedPilotData.zip"
featureTable = qs.ReadTableFromZip( zipFileName )
featureTable = qs.clean_sft( featureTable )

augTableName = "E:/Nate's Folder/Nate's Stuff/Data Science/drugFingperinting/PilotDev/Data/DFP001_AugTable.zip"
augTable = qs.ReadTableFromZip( augTableName )
augTable = qs.clean_sft( augTable )

drugTable = pd.read_csv('drugInfo.csv')

featureTable['drug1_lower'] = featureTable['drug1'].str.lower()
drugTable['drug1_lower'] = drugTable['drug1'].str.lower()
drugTable.drop('drug1', axis=1, inplace=True)

userData = featureTable.attrs['UserData']
featureTable = pd.merge(featureTable, drugTable, on='drug1_lower' )
featureTable.attrs['UserData'] = userData

augTable['drug1_lower'] = augTable['drug1'].str.lower()
userData = augTable.attrs['UserData']
augTable = pd.merge(augTable, drugTable, on='drug1_lower' )
augTable.attrs['UserData'] = userData

# Remove toxic drugs
featureTable = featureTable.loc[~featureTable.drug1.isin(badDrugNames),]
featureTable.loc[featureTable.doseSequence=='noDose','doseSequence'] = 0
featureTable.doseSequence = featureTable.doseSequence.astype(int)

augTable = augTable.loc[~augTable.drug1.isin(badDrugNames),]
augTable.loc[augTable.doseSequence=='noDose','doseSequence'] = 0
augTable.doseSequence = augTable.doseSequence.astype(int)

# Mark the low-n wells HERE
featureTable = featureTable.loc[featureTable.cellsPerGroup > sourcesCutoff, :]
augTable = augTable.loc[augTable.cellsPerGroup > sourcesCutoff, :]

# Partitian
trainPlateIds = ['p1', 'p3', 'p5', 'p7', 'p9', 'p11', 'p13', 'p15', 'p17']
# trainDF = featureTable.loc[featureTable.PlateId.isin(trainPlateIds),]
trainDF = augTable.loc[augTable.PlateId.isin(trainPlateIds),]
testDF = featureTable.loc[~featureTable.PlateId.isin(trainPlateIds),]

# Identify xcols
xCols = featureTable.attrs['UserData']['dependentFeatures']
xCols = np.array(xCols)[(featureTable[xCols].var() > 10e-10).values].tolist()

# Fix for using the augmented training data
xCols = [x for x in xCols if x in augTable.columns]

for colName in xCols:
    if (trainDF[xCols].corrwith(trainDF[colName], axis = 0) > 0.99999).sum() > 1:
        xCols.remove(colName)

xColsNoFollow = [x for x in xCols if '_Follow' not in x]

trainX, trainY, testX, testY = prepareData( trainDF, testDF, xColsNoFollow )

# Set up Torch
use_cuda = torch.cuda.is_available()
device = torch.device('cuda' if use_cuda else 'cpu')
torch.manual_seed(random_seed)
if use_cuda:
  torch.cuda.manual_seed(random_seed)

#%% Define autencoder

# Data Loader
trainSet = TensorDataset(torch.from_numpy(trainX).type(torch.FloatTensor))
testSet = TensorDataset(torch.from_numpy(testX).type(torch.FloatTensor))

trainTensor = DataLoader(trainSet, batch_size=batch_size_train, shuffle=True, 
           collate_fn=None, drop_last=True, pin_memory=True, timeout=0)
trainTensorStatic = DataLoader(trainSet, batch_size=batch_size_test, shuffle=False, 
           collate_fn=None, pin_memory=True, timeout=0)
testTensor = DataLoader(testSet, batch_size=batch_size_test, shuffle=False, 
           collate_fn=None, pin_memory=True, timeout=0)


# Autoencoder
class AutoEncoderPCA(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder_hidden_layer = nn.Linear(
            in_features=kwargs["input_shape"], out_features=10
        )
        self.decoder_hidden_layer = nn.Linear(
            in_features=10, out_features=kwargs["input_shape"]
        )

    def forward(self, features):
        reducedVector = self.encoder_hidden_layer(features)
        reconstructed = self.decoder_hidden_layer(reducedVector)
        return reconstructed
    
    def encode(self, features):
        reducedVector = self.encoder_hidden_layer(features)
        return reducedVector

# Define training
aeModel = AutoEncoderPCA(input_shape=trainX.shape[1])
aeModel.to('cuda')
loss_func = nn.MSELoss()
optimizer = torch.optim.SGD(aeModel.parameters(), lr=learning_rate, momentum=momentum)

# Define testing
def aeTest():
    test_losses = []
    aeModel.eval()
    with torch.no_grad():
        allBatchTestLoss = []
        for batchIdx, data in enumerate(testTensor):
            data = data[0].to(device=device, non_blocking=True)
            output = aeModel(data)
            test_loss = F.mse_loss(output, data).item()
            allBatchTestLoss.append(test_loss)
            test_losses.append(test_loss)
            print('Test set: Avg. loss: {:.4f}'.format(
              test_loss))
    return test_losses

# Train
epochLosses = []
test_losses = []
for epoch in range(n_epochs):
    
    batchLosses = []
    for batch_idx, data in enumerate(trainTensor):
        data = data[0].to(device=device, non_blocking=True)
        optimizer.zero_grad()
        pred = aeModel(data)
        loss = loss_func(pred, data)
        batchLosses.append(loss.cpu().data.item())
        
        # Backpropagation
        loss.backward()
        optimizer.step()
    epochLosses.append(np.mean(batchLosses))
    test_losses.append( aeTest()[0] )

#%% Test projections
for batchIdx, data in enumerate(trainTensorStatic):
    data = data[0].to(device=device, non_blocking=True)
    trainfactorScores = np.mat( aeModel.encode(data).cpu().detach() )
for batchIdx, data in enumerate(testTensor):
    data = data[0].to(device=device, non_blocking=True)
    testfactorScores = np.mat( aeModel.encode(data).cpu().detach() )

plotAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, xColsNoFollow, 
                 accuracyColumn='drug1', referenceModel='PCA', activeFilter=True, activeMultiplier=1.5 )
plotAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, xColsNoFollow, 
                 accuracyColumn='target', referenceModel='EFA', activeFilter=True, activeMultiplier=2 )

#%% Nonlinear deep autoencoder
# Autoencoder
class AutoEncoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder_input_layer = nn.Linear(
            in_features=kwargs["input_shape"], out_features=40
        )
        self.encoder_hidden_layer1 = nn.Linear(
            in_features=40, out_features=30
        )        
        self.encoder_hidden_layer2 = nn.Linear(
            in_features=30, out_features=20
        )
        self.encoder_code_layer = nn.Linear(
            in_features=20, out_features=2
        )
        
        self.decoder_code_layer = nn.Linear(
            in_features=2, out_features=20
        )
        self.decoder_hidden_layer1 = nn.Linear(
            in_features=20, out_features=30
        )
        self.decoder_hidden_layer2 = nn.Linear(
            in_features=30, out_features=40
        )
        self.decoder_output_layer = nn.Linear(
            in_features=40, out_features=kwargs["input_shape"]
        )
        
        # Initializations
        torch.nn.init.xavier_uniform_(self.encoder_input_layer.weight)
        torch.nn.init.xavier_uniform_(self.encoder_hidden_layer1.weight)
        torch.nn.init.xavier_uniform_(self.encoder_hidden_layer2.weight)
        torch.nn.init.xavier_uniform_(self.encoder_code_layer.weight)
        torch.nn.init.xavier_uniform_(self.decoder_code_layer.weight)
        torch.nn.init.xavier_uniform_(self.decoder_hidden_layer1.weight)
        torch.nn.init.xavier_uniform_(self.decoder_hidden_layer2.weight)
        torch.nn.init.xavier_uniform_(self.decoder_output_layer.weight)

    def forward(self, features):
        # Encoding
        x = self.encoder_input_layer(features)
        x = torch.tanh( self.encoder_hidden_layer1(x) )
        x = self.encoder_hidden_layer2(x)
        reducedVector = self.encoder_code_layer(x)
        
        # Decoding
        x = self.decoder_code_layer(reducedVector)
        x = torch.selu( self.decoder_hidden_layer1(x) )
        x = self.decoder_hidden_layer2(x)
        reconstructed = self.decoder_output_layer(x)
        return reconstructed
    
    def encode(self, features):
        x = self.encoder_input_layer(features)
        x = torch.tanh( self.encoder_hidden_layer1(x) )
        x = self.encoder_hidden_layer2(x)
        reducedVector = self.encoder_code_layer(x)
        return reducedVector

aeModel = AutoEncoder(input_shape=trainX.shape[1])
aeModel.to('cuda')
loss_func = nn.MSELoss()
#optimizer = torch.optim.SGD(aeModel.parameters(), lr=learning_rate, momentum=momentum)
optimizer = torch.optim.Adam(aeModel.parameters(), lr=learning_rate)

# Train
epochLosses = []
test_losses = []
sparseLoss = False
for epoch in range(n_epochs):
    
    batchLosses = []
    for batch_idx, data in enumerate(trainTensor):
        data = data[0].to(device=device, non_blocking=True)
        optimizer.zero_grad()
        pred = aeModel(data)
        loss = loss_func(pred, data)
        if sparseLoss:
            l1_norm = torch.norm(aeModel.encoder_code_layer.weight, p=1)*0.001
            loss += l1_norm
        batchLosses.append(loss.cpu().data.item())
        
        # Backpropagation
        loss.backward()
        optimizer.step()
    epochLosses.append(np.mean(batchLosses))
    test_losses.append( aeTest()[0] )

for batchIdx, data in enumerate(trainTensorStatic):
    data = data[0].to(device=device, non_blocking=True)
    trainfactorScores = np.mat( aeModel.encode(data).cpu().detach() )
for batchIdx, data in enumerate(testTensor):
    data = data[0].to(device=device, non_blocking=True)
    testfactorScores = np.mat( aeModel.encode(data).cpu().detach() )
    
plotAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, xColsNoFollow, 
                 accuracyColumn='drug1', referenceModel='PCA', activeFilter=True, activeMultiplier=2 )
plotAccuracy( trainfactorScores, testfactorScores, trainDF, testDF, xColsNoFollow, 
                 accuracyColumn='target', referenceModel='EFA', activeFilter=True, activeMultiplier=2 )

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


#%% ON A 2D autoencoder

# Plot training data
model_results = trainfactorScores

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

# Plot test against training
train_results = pd.DataFrame(trainfactorScores, columns=['lle-2d-one', 'lle-2d-two'])
train_results['target'] = trainDF.target.values
train_results['dataUse'] = 'training'
train_results['mechanism'] = trainDF.mechanism.values
test_results = pd.DataFrame(testfactorScores, columns=['lle-2d-one', 'lle-2d-two'])
test_results['target'] = testDF.target.values
test_results['dataUse'] = 'holdout'
test_results['mechanism'] = testDF.mechanism.values

overall_results = pd.concat( [train_results, test_results] )
overall_results = overall_results.loc[~overall_results.target.isin( ['None'] ) ]
targetColorMap = dict(zip(overall_results.target.unique(), sns.color_palette("dark", len(overall_results.target.unique()))))

sns.scatterplot(
    x="lle-2d-one", y="lle-2d-two",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=overall_results.loc[overall_results.dataUse.isin( ['training'] ) ],
    legend=False,
    alpha=0.1
)
sns.scatterplot(
    x="lle-2d-one", y="lle-2d-two",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=overall_results.loc[overall_results.dataUse.isin( ['holdout'] ) ],
    legend='full',
    alpha=0.9
)



# vs. PCA space
pcaTrainResults, _ = pcaBaseline( trainX, n_components=2 )
pcaTrainResults['target'] = trainDF.target.values
pcaTrainResults['dose'] = trainDF.doseSequence.values
pcaTrainResults['mechanism'] = trainDF.mechanism.values
targetColorMap = dict(zip(pcaTrainResults.target.unique(), sns.color_palette("dark", len(pcaTrainResults.target.unique()))))

scatterPlot = sns.scatterplot(
    x="PC1", y="PC2",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=pcaTrainResults.loc[pcaTrainResults.dose.isin( ['0', '1', '2', '3'] ) ],
    legend=False,
    alpha=0.1
)
sns.scatterplot(
    x="PC1", y="PC2",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=pcaTrainResults.loc[pcaTrainResults.dose.isin( ['4', '5', '6', '7'] ) ],
    legend=False,
    alpha=0.4
)
sns.scatterplot(
    x="PC1", y="PC2",
    hue='target',
    style='mechanism',
    palette=targetColorMap,
    data=pcaTrainResults.loc[pcaTrainResults.dose.isin( ['8','9','10'] ) ],
    legend='full',
    alpha=0.8
)
scatterPlot.axes.set_xlim(left=-40, right=40)
scatterPlot.axes.set_ylim(bottom=-40, top=40)
scatterPlot.legend(loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.25))
scatterPlot.set_title('Autoencoder test data projected over training: epoch ' + str(self.current_epoch))
mp.pyplot.show()