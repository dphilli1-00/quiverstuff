# -*- coding: utf-8 -*-
# Detect data subsets with particular properties.

import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KernelDensity
from sklearn.model_selection import GridSearchCV
from sklearn.mixture import GaussianMixture

def detectActiveCompounds( sft, xCols, 
                          controlCol:str = 'screeningWellContents', 
                          controlLabels:list = ['negative'], 
                          inertProbabilityCutoff:float = 0.05, 
                          correctForDimensionality:bool=True, 
                          method:str = 'mvnorm', # 'mvnorm', 'kde', 'union'
                          rescale:bool = False,
                          normToMaxControlProb:bool = True, 
                          plotActivity:bool=True ):
    '''Takes a data table and controls information and adds estimated probability of
    activity (i.e. probability of being outside the control cloud) to the table, in
    place.
    
    This fits a reference cluster to the controls (with a gridCV bandwidth) 
    and applies a probability estimate to all data in the data frame. It is not recommended
    to perform this procedure in high dimensional or highly correlated spaces (and 
    it will refuse to perform the procedure for dimensions higher than 18). The 
    cutoff column compares the inert probability to the requested probability cutoff,
    with an optional bonferonni adjustment. The dimensions must be on comparable
    scales, and the "rescale" option buts all dimensions on an equal basis.
    
    The 'mvnorm' method fits a multivariable gaussian to the control data for a 
    parametric estimate of the cloud of inertness. The 'kde' method uses kernel
    density estimation over the control points for a nonparametric estimate. The
    kde is likely to be preferable only in low dimensionality or when the number
    of data points is very large.
	
	Args:
		sft (data frame): the data to operate on.
		xCols (list): the list of features to use for activity detection.
		controlCol (str): the column containing control identifiers.
		controlLabels (list): a list of strings stipulating the labels within 
			the controlCol that identify all control rows.
		inertProbabilityCutoff (float): the (uncorrected) probability of inertness 
			below which compounds are assumed to be active.
		correctForDimensionality (bool): a toggle for applying a Bonferronni correction
			to the inertProbabilityCutoff for the number of dimensions of the feature space.
		method (str): the algorithm used to calculate probability (either "mvnorm", "kde",
			or the "union" of both (where the max of the two inertness probabilities is 
			retained).
		rescale (bool): a toggle for rescaling all dimensions such that the mean of the 
			controls is 0 and the standard deviation of controls is 1.
		normToMaxControlProb (bool): a toggle for rescaling the probability distribution
			such that the distribution has a max at 1 rather than sums to 1.
		plotActivity (bool): a toggle for printing a plot of active vs inert data points.
		
	Example:
		qs.Dfp.detectActiveCompounds( results, drugDims, method='union', 
									  inertProbabilityCutoff=0.01, rescale = True )'''
    # input checks
    assert all([True for x in xCols if x in sft.columns]), 'some xCols not in data frame'
    assert controlCol in sft.columns, 'controlCol not in data frame'
    assert any([True for x in controlLabels if x in sft[controlCol].unique()]), 'no control data found with those labels'
    assert len(xCols) < 19, 'only dimensionalities up to 18 currently supported'
    if method not in ['mvnorm', 'kde', 'union']:
        raise ValueError('{} not an implemented method'.format(method))
    
    # extract data
    controlData = sft.loc[sft[controlCol].isin(controlLabels), xCols]
    allData = sft[xCols]
    controlMeans = controlData.mean()
    controlSD = controlData.std()
    bwmin, bwmax = controlSD.mean()/20,controlSD.mean()*2
    if rescale:
        controlData = (controlData - controlMeans) / controlSD
        allData = (allData - controlMeans) / controlSD
        bwmin, bwmax = 1/40, 2
    
    if method=='mvnorm' or method=='union':
        # fit a mv gaussian to the data (i.e. a mixture with 1 cluster)
        gm = GaussianMixture(n_components = 1, covariance_type = 'full', random_state=42 )
        gm.fit(controlData)
        sft['inertProbability'] = np.exp(gm.score_samples(allData))
        
    if method=='kde' or method=='union':
        # use grid search cross-validation to optimize the bandwidth
        params = {'bandwidth': np.linspace(bwmin, bwmax, 40)}
        grid = GridSearchCV(KernelDensity(kernel='gaussian'), params)
        grid.fit(controlData)
        print("best bandwidth: {0}".format(grid.best_estimator_.bandwidth))
        kde = grid.best_estimator_
        sft['inertProbability'] =  np.exp(kde.score_samples(allData))
    
    if method=='union':
        # Since we're using the same probability threshold for both, we can just
        # take the elementwise max of the probabilities.
        sft['inertProbability'] =  np.maximum( np.exp(gm.score_samples(allData)), np.exp(kde.score_samples(allData)) )

    if normToMaxControlProb:
        sft['inertProbability'] =  sft['inertProbability'] / sft.loc[sft[controlCol].isin(controlLabels), 'inertProbability'].max()

    sft['activeProbability'] =  1-sft['inertProbability']
    sft.loc[sft.activeProbability < 0, 'activeProbability'] = 0
    
    # Apply thresholds
    if correctForDimensionality:
        inertProbabilityCutoff = inertProbabilityCutoff/len(xCols)
    sft['activityDetected'] = 0
    sft.loc[sft.inertProbability < inertProbabilityCutoff, 'activityDetected'] = 1
    
    # Plotting
    if plotActivity:
        sft.sort_values('inertProbability', inplace=True)
        
        # Find plot dimensions
        xLength = len(xCols)
        if (xLength % 2) == 1:
            xCols.append( xCols[0] )
            xLength = xLength+1
        if xLength<=8:
            maxCols = 2
        else:
            maxCols = 3
        
        numRows = -(-xLength//(maxCols*2))
        numCols = -(-xLength//(numRows*2))
        
        # Plot figure
        fig, axs = plt.subplots(numRows, numCols, figsize=[11,8], dpi=600)
        for axIdx, ax in enumerate(axs.flat):
            ax.scatter(sft[xCols[(axIdx)*2]], sft[xCols[(axIdx)*2+1]], 
                    c = sft['activeProbability'], cmap="viridis")
        plt.show()
        sft.sort_index(inplace=True)
    
    return