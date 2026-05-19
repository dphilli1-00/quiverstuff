# -*- coding: utf-8 -*-
# 
# Fastai callbacks.
# All callbacks inherit from the fastai Callback class.
# They should be passed to the cbs argument of a fastai learner during fitting.

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from fastai.callback.all import *

class AccumulateEmbeddings(Callback):
    '''Save the embeddings during the training run. It will use the last data 
    loader found in the loaders.
    
    This inherits the "Callback" base class from fastai, and is intended to be
    passed to the "cbs" argument of a fastai learner during training. It expects
    a model with an "encode" method, like an autoencoder. It initializes the 
    file with the embedding prior to any training, then updates after the 
    requested epochs.
    
    Args:
        epochsPerSave (int): How often to write to file (e.g. every 5 epochs)
        dataFile (str): full file path and extension.
        overwrite (bool): overwrite existing files (true), or append to them (false)
    '''
    def __init__(self, 
                 epochsPerSave:int = 1, 
                 dataFile:str = 'trainingRun.csv',
                 overwrite:bool=True):
        super().__init__()
        self.epochsPerSave = epochsPerSave
        self.dataFile = dataFile
        self.overwrite = overwrite
    
    def __getEmbeddings__(self):
        "Get the embeddings along with the epoch and indices."
        encodings = self.model.encode( self.dls[-1].one_batch()[0] )
        encodings = encodings.detach().cpu().numpy()
        indices = self.dls[-1].dataset.rowIndices
        epoch = np.ones_like(np.mat(indices).T)*self.epoch
        return np.concatenate((epoch, np.mat(indices).T, np.mat(encodings)), axis=1)

    def before_fit(self, **kwargs):
        "Initialize the csv."
        if not self.overwrite:
            if not os.path.isfile:
                np.savetxt(self.dataFile, self.__getEmbeddings__(), delimiter=',')
        else: 
            np.savetxt(self.dataFile, self.__getEmbeddings__(), delimiter=',')

    def after_epoch(self, **kwargs):
        "Save the epoch on requested increments."
        if self.epoch % self.epochsPerSave == 0:
            with open(self.dataFile, 'a') as record_append:
                np.savetxt(record_append, self.__getEmbeddings__(), delimiter=',')
				
class PlotEmbeddings(Callback):
    '''Plot the embeddings during the training run. It will use the last data 
    loader found in the loaders.
    
    This inherits the "Callback" base class from fastai, and is intended to be
    passed to the "cbs" argument of a fastai learner during training. It expects
    a model with an "encode" method, like an autoencoder. It initializes the 
    file with the embedding prior to any training, then updates after the 
    requested epochs. See __plotEmbed__ for more information about plot behavior.
    
    plottingProperties passes kwargs to __plotEmbed__. Unrecognized kwargs will
    cause an error. savingProperties passes kwargs to plt.savefig from matplotlib.
    See here for options: https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html
    
    Args:
        epochsPerFig (int): How often to write to file (e.g. every 5 epochs)
        figName (str): full file path with extension. Only used if saving.
        saveFigures (bool): save to disk?
        plottingProperties (dict): options that can be passed to __plotEmbed__
        savingProperties (dict): options that can be passed to plt.savefig
        
    Example:
        PlotEmbeddings( figName = 'mnt/internal data/screen/figures/AE3level.png', 
                        plottingProperties = {'xlim' : [-40,40], 
                                              'ylim' : [-40, 40],
                                              'highlightCTRL' : 'Top'},
                        savingProperties = {'dpi' : 600})
    '''
    def __init__(self, 
                 epochsPerFig:int = 1, 
                 figName:str = 'trainingRunEmbedding', 
                 saveFigures:bool = True,  
                 autoTitle = True, 
                 plottingProperties:dict = {},
                 savingProperties:dict = {}):
        super().__init__()
        self.epochsPerFig = epochsPerFig
        self.figName = figName
        self.saveFigures = saveFigures
        self.autoTitle = autoTitle
        self.plottingProperties = plottingProperties
        self.savingProperties = savingProperties
    
    def __getEmbeddings__(self):
        "Get the embeddings along with the epoch and indices."
        encodings = self.model.encode( self.dls[-1].trainX.cuda() )
        encodings = encodings.detach().cpu().numpy()
        indices = self.dls[-1].dataset.rowIndices
        return np.concatenate((np.mat(indices).T, np.mat(encodings)), axis=1)
    
    def __plotEmbed__(self, df, 
                   showLegend:bool = False,
                   xlim = None, ylim = None, 
                   highlightCTRL:str = 'Bottom',
                   ctrlGroups = ['DMSO'], 
                   title=None,
                   hideTicks:bool=False,
                   targetColorMap=None):
        '''Plot the embeddings.
        
        This will show the figures in the figures panel as they are produced. 
        By default, groups will be mapped onto colors via the passed colorMap or
        by alphabetic order. However, the control group is always blue. The
        controls can either be assigned to the top or bottom layer of points 
        using the highlightCTRL toggle. By default, each plot will have its own
        range along the x and y axes, but the axes can be unified using the xlim
        and ylim arguments. Regardless of choice here, the tick marks and labels
        can be hidden using hideTicks.
        
        The figure will try to fit the embedding dimensions into the fewest number
        of plot rows it can when constructing the panel, with the restriction 
        that no row can have more than three axes. The panel also allows a max
        of 3 rows, for a total of 9 axes in the panel. Given the number of rows
        required, it will try to maximally use the available space (e.g. given
        4 axes, it will plot a 2x2 panel). 
        
        Args:
            df : a pandas data frame of the embeddings. Latent dimensions must
                start with "dimension" and there must be a "plotGroups" column.
            showLegend (bool): show the legend along the bottom of the figure?
            xlim (list): x axis limits, e.g. [-2, 10]
            ylim (list): y axis limits, e.g. [-2, 10]
            highlightCTRL (str): 'Top' or 'Bottom' layer.
            ctrlGroups (list): labels in the plotGroups column asigned to controls.
            title : a custom title.
            hideTicks (bool): remove the ticks and tick labels?
            targetColorMap : a matplotlib colormap.
            
            '''
        
        color = 'plotGroups' #hardcoded for now (set by makeFigure)
        
        # Calculate plot size
        dataList = df.columns[df.columns.str.startswith("dimension")].tolist()
        numFigs = np.min([ 9, math.ceil((len(dataList))/2)] ) #max 9 figs
        if numFigs <= 3:
            plotRows = 1
        elif 3 < numFigs <= 6:
            plotRows = 2
        elif 6 < numFigs <= 9:
            plotRows = 3
        plotCols = math.ceil(numFigs / plotRows)
        
        # Make plot
        fig, axs = plt.subplots(plotRows, plotCols, figsize=[11,8], dpi=300)
        markerMap = ['o', 'X', 'P', 'D', 's', 'v', '^', '*', 'h', '8']
        legend=False
        for axIdx, ax in enumerate(axs.flat):
            if showLegend and (axIdx == numFigs-1):
                legend='brief'
            if highlightCTRL=='Bottom':
                scatterPlot = sns.scatterplot(
                    x=dataList[2*axIdx], y=dataList[2*axIdx+1],
                    markers='o',
                    color='blue',
                    legend=False,
                    data=df.loc[df.plotGroups.isin(ctrlGroups)],
                    alpha=0.4,
                    ax=ax
                )
                sns.scatterplot(
                    x=dataList[2*axIdx], y=dataList[2*axIdx+1],
                    hue=color, 
                    palette=targetColorMap,
                    legend=legend,
                    data=df.loc[~df.plotGroups.isin(ctrlGroups)],
                    alpha=0.6,
                    markers=markerMap,
                    ax=ax
                )
            elif highlightCTRL=='Top':
                sns.scatterplot(
                    x=dataList[2*axIdx], y=dataList[2*axIdx+1],
                    hue=color, 
                    palette=targetColorMap,
                    legend=legend,
                    data=df.loc[~df.plotGroups.isin(ctrlGroups)],
                    alpha=0.6,
                    markers=markerMap,
                    ax=ax
                )
                scatterPlot = sns.scatterplot(
                    x=dataList[2*axIdx], y=dataList[2*axIdx+1],
                    markers='o',
                    color='blue',
                    legend=False,
                    data=df.loc[df.plotGroups.isin(ctrlGroups)],
                    alpha=0.8,
                    ax=ax
                )
            if xlim:
                scatterPlot.axes.set_xlim(left=xlim[0], right=xlim[1])
            if ylim:
                scatterPlot.axes.set_ylim(bottom=ylim[0], top=ylim[1])
            ax.axes.xaxis.set_visible(True)
            ax.axes.yaxis.set_visible(True)
            if hideTicks:
                ax.axes.xaxis.set_ticks([])
                ax.axes.yaxis.set_ticks([])
            #ax.label_outer()
        
        if title:
            fig.suptitle(title)
        if showLegend:
            handles, labels = scatterPlot.get_legend_handles_labels()
            fig.legend(handles, labels, loc='lower center', ncol=4, bbox_to_anchor = (0,0,1,1),
                bbox_transform = plt.gcf().transFigure)
            scatterPlot.get_legend().remove()
        plt.show()
        return fig
    
    def makeFigure(self, 
                   firstPic = False, 
                   **kwargs):
        "Get the embeddings and make the panel figure, then save."
        embeddings = self.__getEmbeddings__()
        labels = self.dls[-1].dataset.trainLabels
        labels.name = 'plotGroups'
        df = pd.DataFrame( embeddings[:,1:], 
                          index=np.asarray(embeddings[:,0]).flatten().astype(int), 
                          columns = ['dimension_'+str(dim) for dim in range(1,embeddings.shape[1])])
        df = pd.concat([df, labels], axis=1)
        
        # plot figure
        plottingProperties = {**self.plottingProperties, **kwargs}
        fig = self.__plotEmbed__(df, **plottingProperties)
        if self.saveFigures:
            pathAndExtension = list( os.path.splitext(self.figName) )
            if pathAndExtension[1]=='':
                pathAndExtension[1]='.png'
            if firstPic:
                fName = pathAndExtension[0] + '_init' + pathAndExtension[1]
            else:
                fName = pathAndExtension[0] +'_' + str(self.epoch) + pathAndExtension[1]
            fig.savefig(fName, **self.savingProperties)

    def before_fit(self, **kwargs):
        "Initial picture prior to any learning."
        if self.autoTitle:
            title = 'AutoEncoder Training: epoch ' + str(self.epoch)
            self.makeFigure(firstPic=True, title=title)
        else:
            self.makeFigure(firstPic=True)

    def after_epoch(self, **kwargs):
        "Save the pictures on requested increments."
        if self.epoch % self.epochsPerFig == 0:
            if self.autoTitle:
                title = 'AutoEncoder Training: epoch ' + str(self.epoch)
                self.makeFigure(title=title)
            else:
                self.makeFigure()