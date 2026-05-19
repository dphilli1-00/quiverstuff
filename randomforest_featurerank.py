from __future__ import division as _division, print_function as _print_function

import numpy as np
import pandas as pd
import qstate_ml as qs
import matplotlib.pyplot as plt
import warnings
import seaborn as sns
import shap
import copy

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

def rf_default_params(for_cv = False):
    '''Returns a dictionary of default parameters for use in random forest models.'''
    if for_cv==True:
        default_params = {'n_estimators' : [1000],
                'criterion' : ['gini'], 
                'min_samples_leaf' : [15], 
                'min_samples_split' : [2],
                 'max_features' : ["sqrt"],
                 'max_depth' : [None],
                 'class_weight' : ["balanced"],
                 'random_state' : [42]}
    else:
        default_params = {'n_estimators' : 1000,
                'criterion' : 'gini', 
                'min_samples_leaf' : 15, 
                'min_samples_split' : 2,
                 'max_features' : "sqrt",
                 'max_depth' : None,
                 'class_weight' : "balanced",
                 'oob_score' : True,
                 'random_state' : 42}
    return default_params

def rf_featrank(sft, xcols, labelcol, rf_params='Default', criterion = 'gini', plot=False, multithread_cores=1):
    '''Use a random forest classifier to rank the importance of given features. 
    Input SFT can be a pandas data frame or a csv/excel file location.
    Input xcols can be a list of strings of the desired columns, or a dict saying 
    what the features should 'startswith' or 'endswith', e.g. {'startswith' : 'SC_AllStim'} 
    in order to automatically select systematically named features of a particular type.'''
    if criterion not in ['gini', 'entropy', 'shap']: #Check for misspelled criterion.
        warnings.warn("Listed criterion not supported (must be 'gini', 'entropy', or 'shap'), defaulting to 'gini'.")
        criterion = 'gini'
    if isinstance(sft, pd.DataFrame): #Check if source feature table is already a pandas data frame loaded to memory.
        pass
    elif isinstance(sft, str): #If sft is a string specifying the location of a csv, load it and clean it.
        sft = qs.load_sft(sft)
        sft = qs.clean_sft(sft)
    if isinstance(xcols, dict): #Allow functionality to pass a "startswith" or "endswith" dictionary instead of an explicit list of column names.
        df = sft.select_dtypes(include=['float64', 'int64', 'float32', 'int32']) #Don't accidentally try to pass non-numeric columns to the random forest model when not using explicit column specification.
        if 'startswith' in xcols.keys():
            xcols = [col for col in df if col.startswith(xcols['startswith'])]
        elif 'endswith' in xcols.keys():
            xcols = [col for col in df if col.endswith(xcols['endswith'])]
    if rf_params=='Default': #If using default params, load the default param values.
        rf_params_local = qs.rf_default_params()
        rf_params_local['n_jobs'] = multithread_cores #populate n_jobs with multithread_cores argument.
        rf_params_local['criterion'] = criterion #populate criterion with criterion argument.
    elif isinstance(rf_params, dict): #If a dict of override parameters is passed, then make sure it is complete.
        rf_params_local = copy.deepcopy(rf_params) #checkpoint the dictionary, because it is mutable.
        if 'criterion' not in rf_params_local.keys(): #option to specify criterion either as function argument or as part of the parameter dict. Dict has precedence. 
            rf_params_local['criterion'] = criterion
        else:
            criterion = rf_params_local['criterion']
        if 'n_jobs' not in rf_params_local.keys():
            rf_params_local['n_jobs'] = multithread_cores
        rf_defaults = qs.rf_default_params()
        missing_keys = [(k, rf_defaults[k]) for k in rf_defaults if k not in rf_params_local] #Fill in any missing parameters from the default.
        rf_params_local.update(dict(missing_keys))
    if rf_params_local['criterion']=='shap':
        rf_params_local['criterion'] = 'gini' #shap values are calculated after fitting, not during fitting. Use a stand-in for now.
    #Random forest model fitting starts here:
    X, Y = qs.sft_to_xy(sft, xcols, labelcol, median_impute=True) #Turn sft into X matrix and Y array.
    clf = RandomForestClassifier(**rf_params_local) #perform the random forest model with the specified parameters. **rf_params_local unpacks the dictionary.
    clf.fit(X, Y) #fit the random forest model to the training data.
    if criterion=='shap':
        explainer = shap.TreeExplainer(clf)
        importancesMatrix = explainer.shap_values(X)
        importances = np.mean(importancesMatrix[0],0)
        std = np.std(importancesMatrix[0],0)
    else:
        importances = clf.feature_importances_ #extract the importances.
        std = np.std([tree.feature_importances_ for tree in clf.estimators_], #extract the standard deviation of importances over trees.
                     axis=0)
    rankings = pd.DataFrame({'Features' : xcols, 'Importance' : importances, 'SD_over_trees' : std})
    rankings.sort_values(by='Importance', ascending=False, inplace=True) #settle on a sorted data frame of importance rankings.
    if plot==True:
        # Plot the feature importances of the forest
        fig, ax = plt.subplots(figsize=(10,10))   
        sns.barplot(y="Features", x="Importance", data=rankings)
        plt.title("Feature importances")
        plt.show()
    return rankings


def rf_cv(sft, xcols, labelcol, rf_params, cross_val_folds=3, criterion = 'gini', multithread_cores=1):
    '''Use a cross-validated random forest classifier to rank the importance of given features. 
    Input SFT can be a pandas data frame or a csv/excel file location.
    Input xcols can be a list of strings of the desired columns, or a dict saying 
    what the features should 'startswith' or 'endswith', e.g. {'startswith' : 'SC_AllStim'} 
    in order to automatically select systematically named features of a particular type.
    Must also specify rf_params and cv #.'''
    if criterion not in ['gini', 'entropy']:
        warnings.warn("Listed criterion not supported (must be 'gini' or 'entropy'), defaulting to 'gini'.")
        criterion = 'gini'
    if isinstance(sft, pd.DataFrame):
        pass
    elif isinstance(sft, str):
        sft = qs.load_sft(sft)
        sft = qs.clean_sft(sft)
    if isinstance(xcols, dict):
        df = sft.select_dtypes(include=['float64', 'int64', 'float32', 'int32'])
        if 'startswith' in xcols.keys():
            xcols = [col for col in df if col.startswith(xcols['startswith'])]
        elif 'endswith' in xcols.keys():
            xcols = [col for col in df if col.endswith(xcols['endswith'])]
    if isinstance(rf_params, dict):
        if 'criterion' not in rf_params.keys():
            rf_params['criterion'] = [criterion]
        rf_defaults = qs.rf_default_params(for_cv = True)
        missing_keys = [(k, rf_defaults[k]) for k in rf_defaults if k not in rf_params]
        rf_params.update(dict(missing_keys))
    if sft[labelcol].unique().size==2:
        binarizethatshit = True
    else:
        binarizethatshit = False
    X, Y = qs.sft_to_xy(sft, xcols, labelcol, median_impute=True, binarizeY=binarizethatshit)
    if len(Y.shape)>1:
        Y = Y.ravel()
    clf = RandomForestClassifier()
    grid_clf = GridSearchCV(clf, rf_params, cv=cross_val_folds, n_jobs=multithread_cores, return_train_score=True)
    grid_clf.fit(X, Y)
    print(grid_clf.cv_results_ )
    return grid_clf.best_params_

    


