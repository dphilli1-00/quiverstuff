# -*- coding: utf-8 -*-
# This script is intended to offer an easy way to obtain fingerprints from a dataset.
# At present, the experiment needs to have been collected using the Fenrir protocol,
# and a Well Feature Table needs to have been constructed using MakeComprehensiveSft
# and saved using WriteTableToZip (to maintain needed metadata). This script 
# will then calculate fingerprints on that data set for every non-rejected
# row and save a results file. After running this script, if you want to continue
# working with the data, the results table is called "newEmb", and the new
# columns can be specified by name with the "drugDims" list.
#
# Though the DFP data products where initially created using the old "power order"
# epoch orders (see SD-4447), this script will modify the loaded (in-memory) data
# to reflect the new stimulus order standard. This affects both the newData and
# the DFP models.
#
# For advanced users, an example plotting function can be found at bottom.
#
# The user running this script must have current drug fingerprinting code modules
# available at their MATLAB/Analysis/Python Functions/AdvAnalytics_pypack folder
# (e.g. by having checked out a branch with the most recent code). Additionally,
# the user must have the most recent qs_mlenv python environment.
#
# Missing values will be filled with the global control means from the reference library
# data set. Rows with insufficient data will be dropped.

#%% USER VARIABLES
# Set values for your data set here

## Location of the zip table you'd like to project into fingerprint space
newData = 'T:/Users/nate.delaneybusch/Projects/Drug Fingerprinting/DFP-031/wellTable.zip'

## Save location
resultsFolder = 'T:/Users/nate.delaneybusch/Projects/Drug Fingerprinting/template'
resultsFilename = 'fingerprints.csv'

## Align plates to the global mean usign the on-plate controls? If True,
## the reference library will load the plate-level corrections for each
## feature from when the reference library was initially used to fit
## the autoencoder (these are derived from mixed-model estimates). This 
## approximately aligns the predicted centrality of the negative controls
## from all plates (in the reference library, this included the lowest dose,
## which was almost always inert and was on the opposite side of the plate,
## making it a convenient additional set of data for alignment). Then, the
## new data set loaded by the user will align all its plates to the global
## mean of the reference library. In effect, this ensures that the desired 
## control condition will end up in the center of the drug space. If you
## are not sure your control condition will be similar to the 11a WT cells
## used for the drug fingerprinting screen, you might consider leaving plate
## alignment off for the first run, so you can see how different your controls
## are. Typically though, you will want to align the appropriate control
## to the center of the drug space (e.g. to compare a phenotype to possible
## therapeautic candidates, you will want to align the disease line's controls 
## to the center of the drug space).
alignPlates = True
controlColumn = 'screeningWellContents'
negativeControlLabels = ['negative']

# Append embeddings to dataset? If True, the ae dimensions will be appended to the
# new dataset. If False, only the metadata columns of the new data set will be 
# extracted using the "independentFeatures" list saved in the table metadata,
# and the ae dimensions will be placed alongside them alone.
appendToDataset = True


# -----------------------------------------------------------------------------
# YOU SHOULD NOT NEED TO MODIFY ANYTHING BELOW THIS LINE

#%% Imports
import os
if os.name=='posix':
    os.chdir('/mnt/volatiledata/DFP')
elif os.name=='nt':
    os.chdir( os.path.join(os.path.expanduser("~"), 'Documents', 'MATLAB', 'Analysis', 'Python Functions', 'AdvAnalytics_pypack') )
import qstate_ml as qs
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import math

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device, '\n')

#%% Static Variables
if os.name=='posix':
    internalDrive = '/mnt/internal data'
    productionDrive = '/mnt/production data'
elif os.name=='nt':
    internalDrive = 'T:\\'
    productionDrive = 'S:\\'

modeldir = os.path.join(internalDrive, 'Users', 'nate.delaneybusch', 'Projects', 'Drug Fingerprinting', 'FullScreen', 'aeProd', 'DFP-024', 'noDMSO')
modelCheckpoint = os.path.join( 'checkpoints', 'aug3level_61.pth')
referenceDataFolder = os.path.join( productionDrive, 'DFP', 'DFP_SFTs' )
drugInfoFile = os.path.join( internalDrive, 'Users', 'nate.delaneybusch', 'Projects', 'Drug Fingerprinting', 'FullScreen', 'drugInfo_cleaned_02072022_NDB.xlsx' )

#%% Folder prep
if not os.path.exists(resultsFolder):
    os.mkdir(resultsFolder)

#%% Load data
# Load reference library
sft = qs.Dfp.loadTableFromParts(referenceDataFolder, 
                                filePattern = 'fullScreenAllWells', 
                                fileType='.zip')

# Add compound info.
drugInfo = pd.read_excel( drugInfoFile, na_values='N/A', engine='openpyxl')
QSIDs = drugInfo.QSID.str.split('-', 2, expand=True)
drugInfo['drug1'] = QSIDs[0] + ':' + QSIDs[1].astype(int).astype(str)
[drug for drug in sft.drug1.unique() if drug not in drugInfo.drug1.unique()]
sft.loc[sft.drug1=='QS0207107:5', 'drug1'] = 'QS0207107:7'
sft.loc[sft.drug1=='QS0141647:2', 'drug1'] = 'QS0141647:3'
sft = sft.merge(drugInfo, how='left', on='drug1')

# Load plate corrections
correctionTable = pd.read_pickle( os.path.join( modeldir, 'correctionTable.pkl') )

# Load transformer
zTransformer = qs.SftTransformer()
zTransformer.load( os.path.join(modeldir, 'zTransformer.pkl') )

# Fix epoch orders
zTransformer.xcols_ = qs.fixEpochOrder(zTransformer.xcols_, needsFixingOverride = True, protocol='Fenrir' )
zTransformer.centrality_ = zTransformer.centrality_.rename( dict( zip( 
    zTransformer.centrality_.index.values.tolist(), 
    qs.fixEpochOrder(zTransformer.centrality_.index.values.tolist(), needsFixingOverride = True, protocol='Fenrir' ) ) 
    ))
zTransformer.scale_ = zTransformer.scale_.rename( dict( zip( 
    zTransformer.scale_.index.values.tolist(), 
    qs.fixEpochOrder(zTransformer.scale_.index.values.tolist(), needsFixingOverride = True, protocol='Fenrir' ) ) 
    ))
qs.fixEpochOrder(sft)
qs.fixEpochOrder(correctionTable, needsFixingOverride = True, protocol='Fenrir' )

xCols = zTransformer.xcols_

# Load model
model = qs.nn.Models.AE3Level(layerSizes=[len(xCols),50,25,8])
model.load_state_dict(torch.load( os.path.join(modeldir, modelCheckpoint), map_location=torch.device(device) ))
model.eval()

# Load new data
newTable = qs.ReadTableFromZip(newData)
qs.fixEpochOrder(newTable)

# Fix weird metadata issue.
if 'clone' in newTable.columns and 'Clone' in newTable.columns:
    newTable.loc[newTable.clone.isna(), 'clone'] = newTable.loc[newTable.clone.isna(), 'Clone']

#%% Prepare Data
    
# Clean new data
qs.clean_sft( newTable )
qs.Dfp.addRelativeToControlValues(newTable, 
                                  controlCol = controlColumn, 
                                  controlLabels = negativeControlLabels)
qs.Dfp.markBadRows(newTable, xCols)
newTable = newTable.loc[newTable.badRow==0]
newTable.reset_index(inplace=True, drop=True)
qs.updateUserDataFields(newTable)

# Plate subtraction - reference. This uses the already-fit corrections used
# during the initial fitting of the autoencoder, which were saved to disk
# as the "correctionTable". The application of this correction takes advantage
# of table operations by named indices, where the reference library is temporarily
# reindexed by plate identifiers so the plates in the correction table can be
# subtracted from it for each column.
sft['originalIndex'] = sft.index.values
sft.set_index(['plate_unique','originalIndex'], inplace=True, drop=False)
sft.sort_index(axis=0, level='originalIndex', inplace=True)
sft[xCols] = (sft[xCols] - correctionTable[xCols]).sort_index(axis=0, level='originalIndex')
sft.reset_index(drop=True, inplace=True)
sft.drop('originalIndex', axis=1, inplace=True)

# The initial plate corrections performed best when the lowest dose was
# included in the lmer estimate. We reflect that choice here when computing
# the global mean.
sft['plateCorrectionWells'] = sft['screeningWellContents']
sft.loc[sft.compoundDose==1, 'plateCorrectionWells'] = 'negative'
globalMeans = sft.loc[sft.screeningWellContents=='negative'][xCols].mean()
    
if alignPlates: 
    # Meanwhile, the new table is aligned using the specified negative controls.
    # We don't know whether there are sufficient groups and data to support lmer
    # based correction, so we simply use the mean with no shrinkage, so that it
    # supports the widest possible range of caess in the same awy. The global
    # mean of the reference set is added back in, so the reference set and new
    # data are centered to the same location on the measurement scales.
    newTable, newCorrectionTable = qs.subtractPlateControls(newTable, xCols, 
                                                    wellTypeColumn=controlColumn,
                                                    negativeControlLabels = negativeControlLabels,
                                                    addMeanOfPlates = False,
                                                    plateEstimator='mean', 
                                                    returnCorrectionTable = True)
    newTable[xCols] = newTable[xCols]+globalMeans

# Drop bad rows
sft = sft.loc[sft.badRow==0]
sft.reset_index(inplace=True, drop=True)

#%% Normalization

# Fill means with the global means from the reference library.
sft[xCols] = sft[xCols].fillna(globalMeans)
newTable[xCols] = newTable[xCols].fillna(globalMeans)

# Rescaling raw data to z scores.
referenceX, referencY = qs.sft_to_xy(sft, xCols, 'drug1', median_impute=True, standardizeX=False)
referenceX = zTransformer.transform( referenceX )
newX = zTransformer.transform(newTable[xCols])

#%% Projection

drugDims = ['ae_1', 'ae_2', 'ae_3', 'ae_4', 'ae_5', 'ae_6', 'ae_7', 'ae_8']

# Encode the reference library and new data into fingerprint embeddings.
refEmb = np.mat( model.encode(torch.tensor(referenceX.to_numpy()).float()).detach() )
newEmb = np.mat( model.encode(torch.tensor(newX.to_numpy()).float()).detach() )

# Merge into the requested form.
refEmb = pd.DataFrame(refEmb, columns=drugDims, index=referenceX.index) 
refEmb = pd.concat([sft, refEmb], axis=1)
newEmb = pd.DataFrame(newEmb, columns=drugDims, index=newX.index) 
if appendToDataset:
    newEmb = pd.concat([newTable, newEmb], axis=1)
else:
    newEmb = pd.concat([newTable[newTable.attrs['UserData']['independentFeatures']], newEmb], axis=1)

# Rescale the embeddings to have unit variance in the control wells of the reference
# library in all directions. This ensures that "activity" is detectable equally
# well in all directions, putting phenotyping on a more fair basis.
encodeTransformer = qs.SftTransformer()
encodeTransformer.fit( refEmb.loc[refEmb.screeningWellContents=='negative'], drugDims ) 
refEmb[drugDims] = encodeTransformer.transform( refEmb[drugDims] )
newEmb[drugDims] = encodeTransformer.transform( newEmb[drugDims] )

# Munging the plateIDs of the reference library to label pairs of replicate plates.
# this is useful for visualization purposes, as it can allow the user to average together
# equivalent numbers of wells in the reference set and new data in many cases.
refEmb['plateStampNum'] = refEmb.PlateId.str.extract('(?<=[p])([0-9]*)').astype(float) / 2
refEmb['plateStampNum'] = refEmb['plateStampNum'].apply(math.ceil)

# Saving
if os.path.splitext( resultsFilename )[1] == '.zip':
    qs.WriteTableToZip( newEmb, os.path.join( resultsFolder, resultsFilename ) )
elif os.path.splitext( resultsFilename )[1] == '.csv':
    newEmb.to_csv( os.path.join( resultsFolder, resultsFilename ) )



#%% Visualization function example
# Find aggregates
refAvg = refEmb.groupby(['CellId', 'plateStampNum', 'screeningWellContents', 'plateDrugRow', 'drugTarget', 'drugDirection', 'drugTargetClass', 'drugClass', 'drug1', 'drugName', 'drugMechanismOfAction', 'doseParsed', 'doseUnitsParsed', 'compoundDose'], as_index=False)[drugDims].mean()
newAvg = newEmb.groupby(['CellId', 'screeningWellContents', 'drug1', 'drug1Concentration', 'doseParsed', 'compoundDose'], as_index=False)[drugDims].mean()

newAvg.sort_values(by=['screeningWellContents', 'drug1', 'doseParsed'], inplace=True)

import matplotlib
    
def plotDoseResponse(df, drug):
    fig, axs = plt.subplots(2, 2, figsize=[11,8], dpi=300)
    aeDims = [['ae_1','ae_2'],['ae_3','ae_4'],['ae_5','ae_6'],['ae_7','ae_8']]
    dimNames = [['dimension 1','dimension 2'],['dimension 3','dimension 4'],['dimension 5','dimension 6'],['dimension 7','dimension 8']]
    
    # Color maps
    uniqueDoses = df['compoundDose'].unique()
    min_val, max_val = 0,0.6
    n = len(uniqueDoses)
    orig_cmap = plt.cm.Greens_r
    colors = orig_cmap(np.linspace(min_val, max_val, n))
    cmap = dict( zip( uniqueDoses, colors ) )
    ctrlColorMap = {'DMSO' : 'blue'}
    drugColorMap = {drug : 'green'}
    
    # Loop over axes
    for axIdx, ax in enumerate(axs.flat):
        if axIdx == 3:
            legend='brief'
        else:
            legend = None
        scatterPlot = sns.scatterplot(
            x=aeDims[axIdx][0], y=aeDims[axIdx][1],
            hue='drugName', 
            palette=ctrlColorMap,
            legend=None,
            data=refAvg.loc[(refAvg.screeningWellContents.isin(['negative']))&(refAvg.drugName.isin(['DMSO']))],
            alpha=0.08,
            ax=ax
        )
        scatterPlot = sns.scatterplot(
            x=aeDims[axIdx][0], y=aeDims[axIdx][1],
            hue='drug1', 
            palette=ctrlColorMap,
            legend=None,
            data=df.loc[(df.screeningWellContents.isin(['negative']))&(df.drug1.isin(['DMSO']))],
            alpha=0.2,
            ax=ax
        )
        sns.lineplot(
            x=aeDims[axIdx][0], y=aeDims[axIdx][1],
            hue='drug1', estimator=None, 
            legend=False,
            palette = drugColorMap, 
            data=df.loc[(df.screeningWellContents.isin(['experimental']))&(df.drug1.isin([drug]))],
            alpha=0.8,
            sort=False,
            ax=ax
        )
        sns.scatterplot(
            x=aeDims[axIdx][0], y=aeDims[axIdx][1],
            hue='compoundDose', 
            legend=legend,
            palette=cmap,
            data=df.loc[(df.screeningWellContents.isin(['experimental']))&(df.drug1.isin([drug]))],
            alpha=0.8,
            ax=ax
        )
        scatterPlot.axes.set_xlim(left=-10, right=10)
        scatterPlot.axes.set_ylim(bottom=-10, top=10)
        ax.axes.xaxis.set_visible(True)
        ax.axes.yaxis.set_visible(True)
        ax.set_xlabel(dimNames[axIdx][0])
        ax.set_ylabel(dimNames[axIdx][1])
    
    # Title and legend
    fig.suptitle('Compound Fingerprint' + ': '+drug)
    handles, labels = scatterPlot.get_legend_handles_labels()
    newLabels = df.loc[(df.screeningWellContents.isin(['experimental']))&(df.drug1.isin([drug]))].drug1Concentration
    fig.legend(handles, newLabels, loc='lower center', ncol=4, bbox_to_anchor = (0.5,-0.05), borderaxespad=1., 
        bbox_transform = plt.gcf().transFigure, title="Drug Dose")
    scatterPlot.get_legend().remove()
    plt.show()
    return fig
