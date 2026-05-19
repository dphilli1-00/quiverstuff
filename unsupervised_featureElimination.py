# -*- coding: utf-8 -*-
"""
Created on Tue Jun 18 12:39:40 2019

@author: Nathaniel.Delaney-Bu
"""
from __future__ import division as _division, print_function as _print_function

import pandas as pd
import numpy as np
import qstate_ml as qs
import random

def eliminateByCorrelation( sft, xcols, corrThreshold = 0.90, redundantFeatureCutoff = 2 ) :
    '''Given a feature table (or a path to one) and a starting set of column names, 
    this function iteratively calculates the correlation matrix and eliminates 
    features that are highly redundant. Redundant features are determined by counting
    the number of other features it is correlated with beyond some threshold 
    (the corrThreshold). If enough features are highly correlated with it (beyond
    the redundantFeatureCutoff) it is elected as an elimination candidate. After
    checking all features, those with the MOST other highly correlated features 
    are maintained as elimination candidates (e.g. a set of 10 features all highly
    correlated with one another). Finally, the feature with the highest average
    absolute correlation with the others is removed.'''
    # Parse SFT
    if isinstance(sft, pd.DataFrame): #Check if source feature table is already a pandas data frame loaded to memory.
        pass
    elif isinstance(sft, str): #If sft is a string specifying the location of a csv, load it and clean it.
        sft = qs.load_sft(sft)
        sft = qs.clean_sft(sft)
        
    # Parse xcols
    if isinstance(xcols, dict): #Allow functionality to pass a "startswith" or "endswith" dictionary instead of an explicit list of column names.
        df = sft.select_dtypes(include=['float64', 'int64', 'float32', 'int32']) #Don't accidentally try to pass non-numeric columns to the random forest model when not using explicit column specification.
        if 'startswith' in xcols.keys():
            xcols = [col for col in df if col.startswith(xcols['startswith'])]
        elif 'endswith' in xcols.keys():
            xcols = [col for col in df if col.endswith(xcols['endswith'])]
    
    # Parse thresholds
    if type(corrThreshold) != float: #Check for misspelled criterion.
        corrThreshold = float(corrThreshold)
    assert corrThreshold < 1 and corrThreshold > 0, 'corrThreshold must be between 0 and 1 (we use absolute values)'
    
    if type(redundantFeatureCutoff) != int: #Check for misspelled criterion.
        redundantFeatureCutoff = int(corrThreshold)
    assert redundantFeatureCutoff > 0 and corrThreshold < len(xcols), 'redundantFeatureCutoff must be between 1 and the number of features in your xcols'
		
	# Make copy of xcols to prevent mutable list from being changed in the global namespace
    localxCols = xcols[:]

    # Do loop
    continueEliminatingFeatures = True
    iterations = 0
    while continueEliminatingFeatures:
        correlationMatrix = sft[localxCols].corr()
        redundancyCount = correlationMatrix[correlationMatrix > corrThreshold].count()
        if max(redundancyCount) > redundantFeatureCutoff:
            highestRedundancyFeatures = redundancyCount == max(redundancyCount)
            meanCorrelations = correlationMatrix[highestRedundancyFeatures].abs().mean(axis=1)
            eliminationCandidates = meanCorrelations == max(meanCorrelations)
            eliminationNames = correlationMatrix[highestRedundancyFeatures][ eliminationCandidates ].index.tolist()
            featureToEliminate = random.choice(eliminationNames)
            localxCols.remove(featureToEliminate)
            iterations += 1
            if iterations % 50 == 0:
                print( 'Eliminated ' + str(iterations) + ' features. ' + str( len( localxCols ) ) + ' remaining to check.' )
        else:
            continueEliminatingFeatures = False
            print( 'All done. Eliminated ' + str(iterations) + ' features. ' + str( len( localxCols ) ) + ' returned.' )
    return localxCols
        
