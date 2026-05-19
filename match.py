# -*- coding: utf-8 -*-
# Data matching functions for the drug fingerprinting pipeline, mostly build around kNNs.

import pandas as pd 
import numpy as np
import qstate_ml as qs
from sklearn import neighbors
from sklearn.metrics import pairwise as pwdist
from sklearn.preprocessing import LabelEncoder

class kNN(neighbors.NearestNeighbors):
    ''' 
    Primary class for simple nearest-neighbor matching. Matches query points against
    individual points of the training set. Extends the sklearn kNN class to care
    about labels and to take pandas data frames (because it remembers the columns
    used for training). The recommended fit function for DFP pipelines is 
    fit_labeled. Additionally, a validatePredictions function is included for cases
    where the correct labels are known, which calculates several performance 
    metrics about the accuracy of predictions.
    
    Inherits several methods from sklearn's neighbors.NearestNeighbors:
    fit(X[, y])
    get_params([deep])
    kneighbors([X, n_neighbors, return_distance])
    kneighbors_graph([X, n_neighbors, mode])
    radius_neighbors([X, radius, …])
    radius_neighbors_graph([X, radius, mode, …])
    set_params(**params)
    '''
    def __init__(self, xCols=None, labelCols = None, 
                 n_neighbors=5, radius=1.0,
                 algorithm='brute', leaf_size=30, metric='minkowski',
                 p=2, metric_params=None, n_jobs=None):
        super().__init__(
              n_neighbors=n_neighbors,
              radius=radius,
              algorithm=algorithm,
              leaf_size=leaf_size, metric=metric, p=p,
              metric_params=metric_params, n_jobs=n_jobs)
        self.xCols = xCols
        self.labelCols = labelCols
        self.lenTraining = None
        
    def fit_labeled(self, df):
        '''Fit kNN model, save colnames and labels.'''
        assert self.xCols is not None, 'Must pass an xCols, a list of data columns.'
        assert self.labelCols is not None, 'Must pass a labelCols, a list of columns to return for matches.'
        
        df.reset_index(drop=True, inplace=True)
        self.labels = df[self.labelCols]
        self.lenTraining = df.shape[0]
        self.fit(df[self.xCols])
    
    def predict(self, df):
        '''Return the distance, index, and labels of the top match.'''
        assert self.xCols is not None, 'Must fit model before transforming.'
        testDistances, testIndices = self.kneighbors(df[self.xCols], 
                                                     n_neighbors = 1, 
                                                     return_distance = True)
        results = self.labels.loc[testIndices.ravel()]
        results['labelDistance'] = testDistances
        results['labelIndices'] = testIndices
        results.index = df.index
        return results
    
    def predictMany(self, df, nPredictions=5): 
        '''Return the distance, index, and labels of top n matches.'''
        assert self.xCols is not None, 'Must fit model before transforming.'
        testDistances, testIndices = self.kneighbors(df[self.xCols], 
                                                     n_neighbors = nPredictions, 
                                                     return_distance = True)
        results = pd.DataFrame(testDistances, columns=['labelDistance'+str(num) for num in range(1,nPredictions+1)])
        results = pd.concat([results, pd.DataFrame(testIndices, columns=['labelIndices'+str(num) for num in range(1,nPredictions+1)])], axis=1)
        for predIdx in range(1,nPredictions+1):
            predictions = self.labels.loc[testIndices[:,predIdx-1]] 
            predictions.columns = ['labelPred'+str(predIdx)+'_'+s for s in self.labelCols]
            predictions.reset_index(drop=True, inplace=True)
            results = pd.concat([results, predictions], axis=1)
        results.index = df.index
        return results
    
    def validatePredictions(self, testdf, scoreColumn="drugName"):
        '''Calculate performance metrics for a test data frame.'''
        assert scoreColumn in self.labelCols, "{} not found in labelCols, please try a different scoreColumn".format(scoreColumn)
        df = testdf[self.labelCols+self.xCols].copy(deep=True)
        df.reset_index(drop=True, inplace=True)
        testDistances, testIndices = self.kneighbors(df[self.xCols], 
                                                     n_neighbors = self.lenTraining, 
                                                     return_distance = True)
        trainLabels = self.labels[scoreColumn].unique()
        for rowIdx in range(0,df.shape[0]):
            correctLabel = df.loc[rowIdx,scoreColumn]
            if correctLabel in trainLabels:
                df.loc[rowIdx,'rankToCorrect'] = \
                    next(location for location, x in enumerate(testIndices[rowIdx,:]) if self.labels.loc[x,scoreColumn]==correctLabel)
                df.loc[rowIdx,'distanceToCorrect'] = testDistances[rowIdx, int(df.loc[rowIdx,'rankToCorrect'])]
            if df.loc[rowIdx, 'rankToCorrect'] < 5:
                df.loc[rowIdx, 'guessTop5Correct'] = True
            else:
                df.loc[rowIdx, 'guessTop5Correct'] = False
        df['guess1Correct'] = df['rankToCorrect'] == 0
        df['distanceToOrigin'] = (df[self.xCols]**2).sum(axis=1)**(1/2)
        df['distanceToTestMean'] = ((df[self.xCols]-df[self.xCols].mean())**2).sum(axis=1)**(1/2)
        df['distanceToCorrectNormalized'] = df['distanceToCorrect'] / df['distanceToTestMean'].mean()
        df.index = testdf.index
        return df
		
class AdaptiveNN:
    ''' 
    A nearest-neighbor class for fast weighted voting of labels. Intended for 
    cases where the training set has many examples of each class (such as when
    the training set is a bootstrap augmentation of the original data). Like the 
    simple kNN class, this includes methods for fit_labeled(), predict(), predictMany(),
    and validatePredictions(), which all behave in similar ways. Unlike the simple
    kNN class, this is not an extension of the base scikitlearn class, as the
    other methods in the base class would not be relevant. Additionally, we extend
    the pointwise neighborhood matching to series matching with the predictSeries()
    method, which accomodates several doses/examples of the same class to predict
    a single label for the whole series. 
    
    The primary voting algorithm is sensitive to both euclidian distance between
    neighbors (normalized proportional to the distance from center) and the cosine
    distance (e.g. so the activity vectors should point in similar directions in 
    the latent space). See the predictMany() method for additional detail.
    '''
    def __init__(self, xCols=None, labelCols = None,
                 primaryLabel = None):
        self.xCols = xCols
        self.labelCols = labelCols
        if not primaryLabel:
            self.primaryLabel = labelCols[0]
        else:
            self.primaryLabel = primaryLabel
        self.lenTraining = None
        self.controlLabels = None
        self.trainDF= None
    
    def fit_labeled(self, trainDF, controlCol = 'screeningWellContents'):
        '''Save training Data, colnames, and labels.'''
        assert self.xCols is not None, 'Must pass an xCols, a list of data columns.'
        assert self.labelCols is not None, 'Must pass a labelCols, a list of columns to return for matches.'
        
        trainDF.reset_index(drop=True, inplace=True)
        self.labels = trainDF[self.labelCols]
        self.lenTraining = trainDF.shape[0]
        self.controlLabels = trainDF[controlCol]
        
        # TODO: trim inert
        self.trainDF = trainDF[self.xCols]
        
    def predict(self, df, **kwargs):
        '''Return only the top prediction. Wrapper for predictMany.'''
        return self.predictMany(df, 
                                nPredictions=1,
                                **kwargs)
    
    def predictMany(self, df, 
                nPredictions=5, 
                minCosDistance = 0.1, 
                skipInert = True, 
                radius = 0.35, #in units of the ratio between distance from point and distance from center
                maxNeighbors = 100, 
                **kwargs):
        '''Return top n predictions, with probabilities. Requires that candidate 
        matches be within a minimum cosine distance and euc distance (where euc 
        distance to each candidate match is scaled by the activity, or distance 
        from center of the controls). These two criteria are then combined via 
        geometric mean after filtering down to the maximum allowable neighbors
        that meet the angle and proximity requirements. These distances are then
        translated to weights via a DualD distance conversion (Guo 2012). Finally,
        weights are rescaled to sum to 1, and matches are determined via weighted
        majority vote. The sum of weighted votes can be interpreted as a class 
        probability.
        
        By default, inert samples in the df are not evaluated for a match (though
        an inert candidate can be returned as a match), improving performance. 
        
        Samples in the df with no candidates that meet the angle and proximity 
        requirements are marked with a "no match" prediction.'''
        if skipInert:
            if 'activityDetected' not in df.columns:
                try:
                    qs.Dfp.detectActiveCompounds(df, self.xCols, **kwargs)
                except:
                    raise BaseException("Active compound annotations not detected, and detectActiveCompounds attempt fails. Please mark active compounds or set skipInert=False")
            samplesToMatch = df.activityDetected.values
        else:
            samplesToMatch = np.ones(df.shape[0])
        
        activeIndices = np.array( [i for i, value in enumerate(samplesToMatch) if value == 1] )
        distanceMatrix = pwdist.cosine_distances(df.loc[samplesToMatch==1, self.xCols], self.trainDF)
        assert distanceMatrix.shape[0]==activeIndices.shape[0], 'Activity indices do not match cosine distance matrix - please contact software team'
        
        distanceFromCenter = pwdist.euclidean_distances( [self._findControlCenter(self.trainDF, **kwargs)], self.trainDF ).flatten()
        
        # Prepare labels
        labeler = LabelEncoder()
        labelCodes = labeler.fit_transform(self.labels[self.primaryLabel])
        
        #Big Loop
        testPreds = np.empty((df.shape[0], nPredictions), dtype=object)
        testDistances = np.empty((df.shape[0], nPredictions))
        for sampleIdx in range(0,df.shape[0]):
            if samplesToMatch[sampleIdx]==0:
                testPreds[sampleIdx]='inert'
                testDistances[sampleIdx]=np.nan
                continue
            referenceCos = distanceMatrix[ np.where(activeIndices==sampleIdx) ].ravel()
            candidates = self.trainDF.loc[referenceCos<minCosDistance]
            if len(candidates) == 0:
                testPreds[sampleIdx]='no match'
                testDistances[sampleIdx]=np.nan
                continue
            eucDist = pwdist.euclidean_distances([df.iloc[sampleIdx][self.xCols]], candidates).ravel()
            distanceRatio = eucDist / distanceFromCenter[candidates.index.values].clip(max=distanceFromCenter[sampleIdx])**2
            distanceSortIndices = distanceRatio.argsort()
            
            indexResults = candidates.index[distanceSortIndices].values[0:maxNeighbors]
            distanceResults = distanceRatio[distanceSortIndices][0:maxNeighbors]
            indexResults = indexResults[distanceResults < radius]
            distanceResults = distanceResults[distanceResults < radius]
            cosDistResults = distanceMatrix[ np.where(activeIndices==sampleIdx), indexResults ].ravel()
            
            if len(distanceResults)==0:
                testPreds[sampleIdx]='no match'
                testDistances[sampleIdx]=np.nan
                continue
            
            # Exponential decay over weights
            # halflifeScaler = 1/7, #steepness of the exponential (smaller is steeper)
            # weightDecayConstant = 1 / ((np.sqrt( 0.03*0.01 ) * halflifeScaler) / np.log(2) ) # convert from halflife to decay constant
            # weights = np.e**(-weightDecayConstant*np.sqrt(distanceResults*cosDistResults))
            
            # DualD distance, as per Guo et al 2012, "A new distance-weighted k-nearest neighbor classifier"
            combDist = np.sqrt(distanceResults*cosDistResults)
            if len(combDist)==1:
                weights=np.array([1])
            else:
                weights = ( ( combDist.max() - combDist ) / ( combDist.max() - combDist.min() ) ) \
                    * ( ( combDist.max() + combDist.min() ) / ( combDist.max() + combDist ) )
                weights = (weights / weights.sum())
            labelProbs = np.bincount(labelCodes[indexResults], weights=weights, minlength=labeler.classes_.shape[0])
            labelSortIndices = (labelProbs*-1).argsort() #sort descending
            
            testPreds[sampleIdx] = labeler.classes_[labelSortIndices[0:nPredictions]]
            testDistances[sampleIdx] = labelProbs[labelSortIndices[0:nPredictions]]
            
        results = pd.DataFrame(testDistances, columns=['labelProb'+str(num) for num in range(1,nPredictions+1)])
        results = pd.concat([results, pd.DataFrame(testPreds, columns=['labelPred'+str(num) for num in range(1,nPredictions+1)])], axis=1)
        results.index = df.index
        return results
            
    def _findControlCenter(self, df, 
                           controlCol = 'screeningWellContents',
                           controlLabels = ['negative'], **kwargs):
        'Find control center, which should be the middle of the cloud of inertness.'
        return df.loc[self.controlLabels.isin(controlLabels), self.xCols].mean().values
    
    def validatePredictions(self, testdf, 
                            controlCol = 'screeningWellContents', 
                            **kwargs):
        '''Calculate performance metrics for a test data frame.'''
        if 'activityDetected' in testdf.columns:
            colsToKeep = self.labelCols+self.xCols+['activityDetected']
        else:
            colsToKeep = self.labelCols+self.xCols+[controlCol]
        df = testdf[colsToKeep]
        df.reset_index(drop=True, inplace=True)
        trainLabels = self.labels[self.primaryLabel].unique()
        results = self.predictMany(df, nPredictions=trainLabels.shape[0], **kwargs)
        guessCols = ['labelPred'+str(num) for num in range(1,trainLabels.shape[0]+1)]
        probCols = ['labelProb'+str(num) for num in range(1,trainLabels.shape[0]+1)]
        for rowIdx in range(0,df.shape[0]):
            correctLabel = df.loc[rowIdx,self.primaryLabel]
            if results.loc[rowIdx,guessCols[0]] in ['inert', 'no match']:
                df.loc[rowIdx,'rankToCorrect'] =np.nan
                df.loc[rowIdx,'probOfCorrect']=np.nan
            elif correctLabel in trainLabels:
                df.loc[rowIdx,'rankToCorrect'] = \
                    next(location for location, x in enumerate(results.loc[rowIdx,guessCols]) if x==correctLabel)
                df.loc[rowIdx,'probOfCorrect'] = results.loc[rowIdx,probCols[int(df.loc[rowIdx,'rankToCorrect'])]]
                
            if df.loc[rowIdx, 'rankToCorrect'] < 5:
                df.loc[rowIdx, 'guessTop5Correct'] = True
            else:
                df.loc[rowIdx, 'guessTop5Correct'] = False
        df['guess1Correct'] = df['rankToCorrect'] == 0
        df['distanceToOrigin'] = pwdist.euclidean_distances( [self._findControlCenter(self.trainDF, **kwargs)], df[self.xCols] ).flatten()
        df.index = testdf.index
        return df
    
    def predictSeries(self, df, 
                      groupCol='drug1', 
                      subdivideCols=None, #subdivide series (e.g. 'plateReplication')
                      nPredictions=5, 
                      labelsmoothingWeight=0.5, #amount of label smoothing relative to predicted probabilities
                      **kwargs
                      ):
        '''Combine pointwise predictions for a series by summing the Shannon 
        information, assigning a single prediction for the entire series.'''
        nCandidates = self.labels[self.primaryLabel].unique().shape[0]
        knnResults = self.predictMany(df, nPredictions=nCandidates, **kwargs)
        df['countCol'] = np.int8(1)
        if subdivideCols is not None:
            if type(subdivideCols)!=list:
                subdivideCols = [subdivideCols]
            groups = [groupCol] + subdivideCols
        else:
             groups = [groupCol]
        results = df.groupby(groups, as_index=False)['countCol'].sum()
        results['group'] = results[groups].agg('_'.join, axis=1)
        knnResults['group'] = pd.merge(df, results[groups+['group']], how='left', on=groups)['group']
        dfLabels = knnResults['group'].unique()
        knnGuessCols = ['labelPred'+str(num) for num in range(1,nCandidates+1)]
        knnProbCols = ['labelProb'+str(num) for num in range(1,nCandidates+1)]
        scoreCols = ['labelScore'+str(num) for num in range(1,nPredictions+1)]
        labelSmoothProb = labelsmoothingWeight / nCandidates
        
        results = pd.concat([results, pd.DataFrame('', results.index, knnGuessCols[0:nPredictions])], axis=1)
        results = pd.concat([results, pd.DataFrame(np.nan, results.index, scoreCols)], axis=1)
        # Loop over groups and subdivisions
        for label in dfLabels:
            probabilities = knnResults.loc[knnResults.group==label, knnProbCols]
            guesses = knnResults.loc[knnResults.group==label, knnGuessCols]
            if (guesses=='inert').all().all():
                results.loc[results.group==label, knnGuessCols[0:nPredictions]] = 'inert'
                results.loc[results.group==label, scoreCols] = np.nan
                continue
            elif (guesses.isin(['inert', 'no match'])).all().all():
                results.loc[results.group==label, knnGuessCols[0:nPredictions]] = 'no match'
                results.loc[results.group==label, scoreCols] = np.nan
                continue
            probabilities = probabilities + labelSmoothProb
            probabilities = probabilities.div(probabilities.sum(axis=1), axis=0)
            shannonInfo = -np.log(probabilities)
            
            candidateList = np.unique(guesses.values.flatten())
            candidateList = np.array([candidate for candidate in candidateList if candidate not in ['inert', 'no match']])
            candidateInformation = np.empty(len(candidateList))
            for candidateIdx, candidate in enumerate(candidateList):
                candidateInformation[candidateIdx] = shannonInfo.values[guesses==candidate].sum()
            candidateScore = ( ( candidateInformation.max() - candidateInformation ) / ( candidateInformation.max() - candidateInformation.min() ) ) \
                    * ( ( candidateInformation.max() + candidateInformation.min() ) / ( candidateInformation.max() + candidateInformation ) )
            candidateScore = candidateScore / candidateScore.sum()
            candidateSortIndices = (-candidateScore).argsort()
            
            # Save results
            results.loc[results.group==label, knnGuessCols[0:nPredictions]] = candidateList[candidateSortIndices[0:nPredictions]]
            results.loc[results.group==label, scoreCols] = candidateScore[candidateSortIndices[0:nPredictions]]
        return results
		
		

class kNearestSegments:
    ''' 
    A nearest-neighbor class for weighted voting of labels. Intended for 
    cases where the training set has many examples of each class (such as when
    the training set is a bootstrap augmentation of the original data). Like the 
    simple kNN class, this includes methods for fit_labeled(), predict(), predictMany(),
    and validatePredictions(), which all behave in similar ways. Unlike the simple
    kNN class, this is not an extension of the base scikitlearn class, as the
    other methods in the base class would not be relevant. Additionally, we extend
    the pointwise neighborhood matching to series matching with the predictSeries()
    method, which accomodates several doses/examples of the same class to predict
    a single label for the whole series. 
    
    Additionally, this algorithm takes a series indicator (such as dose) and 
    connects sequential members of a series into vectors, matching candidate
    points to the nearest point on each line segment. If many possible reference
    points could be the next member of a series, it will pick one at random. 
    Distance calculations to each query point are done using the closest points.
    Constructing series is done during fitting. The indices of each endpoint can
    be found in the seriesLabels attribute (seriesLabels.seriesIndex).
    
    The primary voting algorithm is sensitive to both euclidian distance between
    neighbors (normalized proportional to the distance from center) and the cosine
    distance (e.g. so the activity vectors should point in similar directions in 
    the latent space). See the predictMany() method for additional detail.
    '''
    def __init__(self, xCols=None, labelCols = None,
                 primaryLabel = None, seriesOrderCol = 'drug1Concentration'):
        self.xCols = xCols
        self.labelCols = labelCols
        if not primaryLabel:
            self.primaryLabel = labelCols[0]
        else:
            self.primaryLabel = primaryLabel
        self.seriesOrderCol = seriesOrderCol
        self.lenTraining = None
        self.controlLabels = None
        self.trainDF= None
    
    def fit_labeled(self, trainDF, controlCol = 'screeningWellContents'):
        '''Save training Data, colnames, and labels. Construct series graph by
        declaring the endpoint of each segment eminating from the given points.'''
        assert self.xCols is not None, 'Must pass an xCols, a list of data columns.'
        assert self.labelCols is not None, 'Must pass a labelCols, a list of columns to return for matches.'
        assert self.seriesOrderCol in trainDF.columns, 'seriesOrderCol must be a column in the trainDF.'
        
        trainDF.reset_index(drop=True, inplace=True)
        self.labels = trainDF[self.labelCols]
        self.lenTraining = trainDF.shape[0]
        self.controlLabels = trainDF[controlCol]
        self.seriesLabels = pd.DataFrame( trainDF[self.seriesOrderCol] )
        self.seriesLabels['seriesIndex'] = np.nan
        
        for rowIdx in range(0, self.lenTraining):
            # Find the labels that match the present row, and use the indices 
            # of those labels to extract the series information. Then, find the 
            # next highest step in the series.
            labelMatch = self.labels.loc[(
                self.labels[self.labelCols]==
                self.labels.iloc[rowIdx][self.labelCols]
                ).all(axis=1)]
            seriesMatch = self.seriesLabels.iloc[labelMatch.index][self.seriesOrderCol]
            seriesSteps = (seriesMatch[seriesMatch > seriesMatch[rowIdx] ] - seriesMatch[rowIdx])
            if seriesSteps.size==0:
                matchIdx = rowIdx
            else:
                minIdx = seriesSteps.idxmin()
                matchIdx = seriesSteps[seriesSteps==seriesSteps[minIdx]].sample(1).index[0]
            self.seriesLabels.loc[rowIdx, 'seriesIndex'] = matchIdx
        
        # TODO: trim inert
        self.trainDF = trainDF[self.xCols]
        
    def predict(self, df, **kwargs):
        '''Return only the top prediction. Wrapper for predictMany.'''
        return self.predictMany(df, 
                                nPredictions=1,
                                **kwargs)
    
    def predictMany(self, df, 
                nPredictions=5, 
                minCosDistance = 0.1, 
                skipInert = True, 
                radius = 0.35, #in units of the ratio between distance from point and distance from center
                maxNeighbors = 100, 
                **kwargs):
        '''Return top n predictions, with probabilities. Requires that candidate 
        matches be within a minimum cosine distance and euc distance (where euc 
        distance to each candidate match is scaled by the activity, or distance 
        from center of the controls). These two criteria are then combined via 
        geometric mean after filtering down to the maximum allowable neighbors
        that meet the angle and proximity requirements. These distances are then
        translated to weights via a DualD distance conversion (Guo 2012). Finally,
        weights are rescaled to sum to 1, and matches are determined via weighted
        majority vote. The sum of weighted votes can be interpreted as a class 
        probability.
        
        By default, inert samples in the df are not evaluated for a match (though
        an inert candidate can be returned as a match), improving performance. 
        
        Samples in the df with no candidates that meet the angle and proximity 
        requirements are marked with a "no match" prediction.'''
        if skipInert:
            if 'activityDetected' not in df.columns:
                try:
                    qs.Dfp.detectActiveCompounds(df, self.xCols, **kwargs)
                except:
                    raise BaseException("Active compound annotations not detected, and detectActiveCompounds attempt fails. Please mark active compounds or set skipInert=False")
            samplesToMatch = df.activityDetected.values
        else:
            samplesToMatch = np.ones(df.shape[0])
        
        activeIndices = np.array( [i for i, value in enumerate(samplesToMatch) if value == 1] )
        distanceMatrix = pwdist.cosine_distances(df.loc[samplesToMatch==1, self.xCols], self.trainDF)
        assert distanceMatrix.shape[0]==activeIndices.shape[0], 'Activity indices do not match cosine distance matrix - please contact software team'
        
        distanceFromCenter = pwdist.euclidean_distances( [self._findControlCenter(self.trainDF, **kwargs)], self.trainDF ).flatten()
        
        # Prepare labels
        labeler = LabelEncoder()
        labelCodes = labeler.fit_transform(self.labels[self.primaryLabel])
        
        #Big Loop
        testPreds = np.empty((df.shape[0], nPredictions), dtype=object)
        testDistances = np.empty((df.shape[0], nPredictions))
        for sampleIdx in range(0,df.shape[0]):
            if samplesToMatch[sampleIdx]==0:
                testPreds[sampleIdx]='inert'
                testDistances[sampleIdx]=np.nan
                continue
            referenceCos = distanceMatrix[ np.where(activeIndices==sampleIdx) ].ravel()
            candidateIdxs = self.trainDF.loc[referenceCos<minCosDistance].index
            extraStartpointIdxs = self.trainDF.loc[self.seriesLabels['seriesIndex'].isin(candidateIdxs)].index
            candidates = self.trainDF.loc[candidateIdxs.union(extraStartpointIdxs)]
            if len(candidates) == 0:
                testPreds[sampleIdx]='no match'
                testDistances[sampleIdx]=np.nan
                continue
            
            # distance calculation
            vectorDistanceValues = self.trainDF.loc[ self.seriesLabels.loc[candidates.index, 'seriesIndex'] ].values - candidates
            pointDistanceValues = df.iloc[sampleIdx][self.xCols] - candidates
            vectorDistanceNorms = np.linalg.norm(vectorDistanceValues, axis=1)
            vectorMappingValues= np.sum( (vectorDistanceValues / vectorDistanceNorms[:,None]) \
                                        *(pointDistanceValues / vectorDistanceNorms[:,None]), 
                                            axis=1 )
                # mapping values > 1 mean high dose is match
                # mapping values < 0 mean low dose is match
                # mapping values 0 < t < 1 mean a part of the segment is match
            vectorMappingValues = np.clip( vectorMappingValues, 0, 1)
            candidates = vectorDistanceValues*vectorMappingValues[:,None] + candidates
            
            eucDist = pwdist.euclidean_distances([df.iloc[sampleIdx][self.xCols]], candidates).ravel()
            distanceRatio = eucDist / distanceFromCenter[candidates.index.values].clip(max=distanceFromCenter[sampleIdx])**2
            distanceSortIndices = distanceRatio.argsort()
            
            indexResults = candidates.index[distanceSortIndices].values[0:maxNeighbors]
            distanceResults = distanceRatio[distanceSortIndices][0:maxNeighbors]
            indexResults = indexResults[distanceResults < radius]
            distanceResults = distanceResults[distanceResults < radius]
            cosDistResults = distanceMatrix[ np.where(activeIndices==sampleIdx), indexResults ].ravel()
            
            if len(distanceResults)==0:
                testPreds[sampleIdx]='no match'
                testDistances[sampleIdx]=np.nan
                continue
            
            # Exponential decay over weights
            # halflifeScaler = 1/7, #steepness of the exponential (smaller is steeper)
            # weightDecayConstant = 1 / ((np.sqrt( 0.03*0.01 ) * halflifeScaler) / np.log(2) ) # convert from halflife to decay constant
            # weights = np.e**(-weightDecayConstant*np.sqrt(distanceResults*cosDistResults))
            
            # DualD distance, as per Guo et al 2012, "A new distance-weighted k-nearest neighbor classifier"
            combDist = np.sqrt(distanceResults*cosDistResults)
            if len(combDist)==1:
                weights=np.array([1])
            else:
                weights = ( ( combDist.max() - combDist ) / ( combDist.max() - combDist.min() ) ) \
                    * ( ( combDist.max() + combDist.min() ) / ( combDist.max() + combDist ) )
                weights = (weights / weights.sum())
            labelProbs = np.bincount(labelCodes[indexResults], weights=weights, minlength=labeler.classes_.shape[0])
            labelSortIndices = (labelProbs*-1).argsort() #sort descending
            
            testPreds[sampleIdx] = labeler.classes_[labelSortIndices[0:nPredictions]]
            testDistances[sampleIdx] = labelProbs[labelSortIndices[0:nPredictions]]
            
        results = pd.DataFrame(testDistances, columns=['labelProb'+str(num) for num in range(1,nPredictions+1)])
        results = pd.concat([results, pd.DataFrame(testPreds, columns=['labelPred'+str(num) for num in range(1,nPredictions+1)])], axis=1)
        results.index = df.index
        return results
            
    def _findControlCenter(self, df, 
                           controlCol = 'screeningWellContents',
                           controlColLabels = ['negative'], **kwargs):
        'Find control center, which should be the middle of the cloud of inertness.'
        return df.loc[self.controlLabels.isin(controlColLabels), self.xCols].mean().values
    
    def validatePredictions(self, testdf, 
                            controlCol = 'screeningWellContents', 
                            **kwargs):
        '''Calculate performance metrics for a test data frame.'''
        if 'activityDetected' in testdf.columns:
            colsToKeep = self.labelCols+self.xCols+['activityDetected']
        else:
            colsToKeep = self.labelCols+self.xCols+[controlCol]
        df = testdf[colsToKeep]
        df.reset_index(drop=True, inplace=True)
        trainLabels = self.labels[self.primaryLabel].unique()
        results = self.predictMany(df, nPredictions=trainLabels.shape[0], **kwargs)
        guessCols = ['labelPred'+str(num) for num in range(1,trainLabels.shape[0]+1)]
        probCols = ['labelProb'+str(num) for num in range(1,trainLabels.shape[0]+1)]
        for rowIdx in range(0,df.shape[0]):
            correctLabel = df.loc[rowIdx,self.primaryLabel]
            if results.loc[rowIdx,guessCols[0]] in ['inert', 'no match']:
                df.loc[rowIdx,'rankToCorrect'] =np.nan
                df.loc[rowIdx,'probOfCorrect']=np.nan
            elif correctLabel in trainLabels:
                df.loc[rowIdx,'rankToCorrect'] = \
                    next(location for location, x in enumerate(results.loc[rowIdx,guessCols]) if x==correctLabel)
                df.loc[rowIdx,'probOfCorrect'] = results.loc[rowIdx,probCols[int(df.loc[rowIdx,'rankToCorrect'])]]
                
            if df.loc[rowIdx, 'rankToCorrect'] < 5:
                df.loc[rowIdx, 'guessTop5Correct'] = True
            else:
                df.loc[rowIdx, 'guessTop5Correct'] = False
        df['guess1Correct'] = df['rankToCorrect'] == 0
        df['distanceToOrigin'] = pwdist.euclidean_distances( [self._findControlCenter(self.trainDF, **kwargs)], df[self.xCols] ).flatten()
        df.index = testdf.index
        return df
    
    def predictSeries(self, df, 
                      groupCol='drug1', 
                      subdivideCols=None, #subdivide series (e.g. 'plateReplication')
                      nPredictions=5, 
                      labelsmoothingWeight=0.5, #amount of label smoothing relative to predicted probabilities
                      **kwargs
                      ):
        '''Combine pointwise predictions for a series by summing the Shannon 
        information, assigning a single prediction for the entire series.'''
        nCandidates = self.labels[self.primaryLabel].unique().shape[0]
        knnResults = self.predictMany(df, nPredictions=nCandidates, **kwargs)
        df['countCol'] = np.int8(1)
        if subdivideCols is not None:
            if type(subdivideCols)!=list:
                subdivideCols = [subdivideCols]
            groups = [groupCol] + subdivideCols
        else:
             groups = [groupCol]
        results = df.groupby(groups, as_index=False)['countCol'].sum()
        results['group'] = results[groups].agg('_'.join, axis=1)
        knnResults['group'] = pd.merge(df, results[groups+['group']], how='left', on=groups)['group']
        dfLabels = knnResults['group'].unique()
        knnGuessCols = ['labelPred'+str(num) for num in range(1,nCandidates+1)]
        knnProbCols = ['labelProb'+str(num) for num in range(1,nCandidates+1)]
        scoreCols = ['labelScore'+str(num) for num in range(1,nPredictions+1)]
        labelSmoothProb = labelsmoothingWeight / nCandidates
        
        results = pd.concat([results, pd.DataFrame('', results.index, knnGuessCols[0:nPredictions])], axis=1)
        results = pd.concat([results, pd.DataFrame(np.nan, results.index, scoreCols)], axis=1)
        # Loop over groups and subdivisions
        for label in dfLabels:
            probabilities = knnResults.loc[knnResults.group==label, knnProbCols]
            guesses = knnResults.loc[knnResults.group==label, knnGuessCols]
            if (guesses=='inert').all().all():
                results.loc[results.group==label, knnGuessCols[0:nPredictions]] = 'inert'
                results.loc[results.group==label, scoreCols] = np.nan
                continue
            elif (guesses.isin(['inert', 'no match'])).all().all():
                results.loc[results.group==label, knnGuessCols[0:nPredictions]] = 'no match'
                results.loc[results.group==label, scoreCols] = np.nan
                continue
            probabilities = probabilities + labelSmoothProb
            probabilities = probabilities.div(probabilities.sum(axis=1), axis=0)
            shannonInfo = -np.log(probabilities)
            
            candidateList = np.unique(guesses.values.flatten())
            candidateList = np.array([candidate for candidate in candidateList if candidate not in ['inert', 'no match']])
            candidateInformation = np.empty(len(candidateList))
            for candidateIdx, candidate in enumerate(candidateList):
                candidateInformation[candidateIdx] = shannonInfo.values[guesses==candidate].sum()
            candidateScore = ( ( candidateInformation.max() - candidateInformation ) / ( candidateInformation.max() - candidateInformation.min() ) ) \
                    * ( ( candidateInformation.max() + candidateInformation.min() ) / ( candidateInformation.max() + candidateInformation ) )
            candidateScore = candidateScore / candidateScore.sum()
            candidateSortIndices = (-candidateScore).argsort()
            
            # Save results
            results.loc[results.group==label, knnGuessCols[0:nPredictions]] = candidateList[candidateSortIndices[0:nPredictions]]
            results.loc[results.group==label, scoreCols] = candidateScore[candidateSortIndices[0:nPredictions]]
        return results