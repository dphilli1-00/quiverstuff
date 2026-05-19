# -*- coding: utf-8 -*-
"""
Created on Tue Feb 27 11:27:28 2018

@author: nbusch
"""
from __future__ import division as _division, print_function as _print_function

import pandas as pd
import numpy as np
import qstate_ml as qs
import matplotlib.pyplot as plt
import warnings
import seaborn as sns
import time



from sklearn.linear_model import LogisticRegression, LogisticRegressionCV, SGDClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelBinarizer
from celer import LassoCV

def lasso_featrank(sft, xcols, labelcol, celer_algorithm=False, C=1, plot=False, solver='saga'):
    '''Use a l1 regularized classifier to rank the importance of given features. 
    Input SFT can be a pandas data frame or a csv/excel file location.
    Input xcols can be a list of strings of the desired columns, or a dict saying 
    what the features should 'startswith' or 'endswith', e.g. {'startswith' : 'SC_AllStim'} 
    in order to automatically select systematically named features of a particular type.
    Hyperparameter to set is C (1 / strength of regularization).
    Set plot=True to show a barplot of the importance rankings.
    Remember that the coefficients are interpreted marginal to all else in the model.'''
    if type(C) != float: #Check for misspelled criterion.
        C = float(C)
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
    X, Y = qs.sft_to_xy(sft, xcols, labelcol, median_impute=True, standardizeX=True)
    if len(Y.unique()) != 2:
        return "ERROR: lasso feature ranking currently only supports two-label data sets"
    if type(Y) != np.ndarray:
        binarizer = LabelBinarizer()
        Y = binarizer.fit_transform(Y)
        if len(Y.shape)==2:
            Y = Y.ravel()
    if celer_algorithm==True:
        print('Fitting Lasso using Celer algorithm w/ cross-validation...')
        clf = LassoCV( cv=min(10, len(sft)/2) )
        clf.fit(X, Y)
        rankings =pd.DataFrame(zip(xcols, clf.coef_), columns=['Features', 'Coefs'])
    else:
        print('Fitting Lasso using sklearn algorithm...')
        clf = LogisticRegression(penalty='l1', C=C, class_weight='balanced', max_iter=400, solver=solver)
        clf.fit(X, Y)
        rankings =pd.DataFrame(zip(xcols, clf.coef_[0]), columns=['Features', 'Coefs'])
    rankings['Importance'] = np.abs(rankings.Coefs)
    rankings.sort_values(by='Importance', ascending=False, inplace=True)
    if plot==True:
        # Plot the feature importances of the forest
        fig, ax = plt.subplots(figsize=(10,10))   
        sns.barplot(y="Features", x="Importance", data=rankings)
        plt.title("Feature importances")
        plt.show()
    return rankings

def lasso_adaptive_cv(sft, xcols, labelcol, cross_val_folds=3, optimization_metric = 'roc_auc', output='rankings', plot=False, multithread_cores=1, solver='saga'):
    '''Hones in on a value for C in iterative steps of orders of magnitude. Starts
    with 10e-5 to 10e5, then does increments an order of magnitude closer on either
    side of the returned C, then does one final round an order of magnitude closer
    than that. At the end, it actually does the lasso_featrank and returns that.'''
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
    X, Y = qs.sft_to_xy(sft, xcols, labelcol, median_impute=True, standardizeX=True)
    if len(Y.unique()) != 2:
        return "ERROR: lasso feature ranking currently only supports two-label data sets"
    if type(Y) != np.ndarray:
        binarizer = LabelBinarizer()
        Y = binarizer.fit_transform(Y)
        if len(Y.shape)==2:
            Y = Y.ravel()
    # First pass
    print("First pass:")
    orders = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
    C1 = [10**x for x in orders]
    print(C1)
    clf = LogisticRegressionCV(penalty='l1', Cs=C1, n_jobs=multithread_cores, cv=cross_val_folds, class_weight='balanced', max_iter=200, solver=solver, scoring = optimization_metric, random_state=42)
    clf.fit(X, Y)
    best_C1 = clf.C_[0]
    # Second pass
    print("Second pass:")
    orders = [-40, -30, -20, -10, 0, 1, 2, 3, 4]
    C2 = [best_C1-best_C1*0.1*x for x in orders]
    print(C2)
    clf = LogisticRegressionCV(penalty='l1', Cs=C2, n_jobs=multithread_cores, cv=cross_val_folds, class_weight='balanced', max_iter=200, solver=solver, scoring = optimization_metric, random_state=42)
    clf.fit(X, Y)
    best_C2 = clf.C_[0]
    # Third pass
    print("Third pass:")
    C3 = [best_C2-best_C2*0.01*x for x in orders]
    print(C3)
    clf = LogisticRegressionCV(penalty='l1', Cs=C3, n_jobs=multithread_cores, cv=cross_val_folds, class_weight='balanced', max_iter=200, solver=solver, scoring = optimization_metric, random_state=42)
    clf.fit(X, Y)
    best_C3 = clf.C_[0]
    # Fourth pass
    print("Fourth pass:")
    C4 = [best_C3-best_C3*0.001*x for x in orders]
    print(C4)
    clf = LogisticRegressionCV(penalty='l1', Cs=C4, n_jobs=multithread_cores, cv=cross_val_folds, class_weight='balanced', max_iter=200, solver=solver, scoring = optimization_metric, random_state=42)
    clf.fit(X, Y)
    best_C4 = clf.C_[0]
    # Return
    if output=='rankings':
        print("Optimal value of C:")
        print(best_C4)
        return qs.lasso_featrank(sft, xcols, labelcol, C=best_C4, plot=plot, solver=solver)
    elif output=='params':
        return best_C4
    elif output=='both':
        return qs.lasso_featrank(sft, xcols, labelcol, C=best_C4, plot=plot, solver=solver), best_C4

def enet_featrank(sft, xcols, labelcol, alpha=0.01, l1_ratio=0.5, plot=False, multithread_cores=1):
    '''Use an elastic net classifier to rank the importance of given features. 
    Where the lasso allows unbalanced classes but doesn't handle colinearity well,
    the elastic net was designed to functional well even when feature correlations 
    are high, though it typically does not push as many features to zero. 
    Input SFT can be a pandas data frame or a csv/excel file location.
    Input xcols can be a list of strings of the desired columns, or a dict saying 
    what the features should 'startswith' or 'endswith', e.g. {'startswith' : 'SC_AllStim'} 
    in order to automatically select systematically named features of a particular type.
    Hyperparameters to set are alpha (strength of regularization) and l1_ration (the
    proportion of emphasis placed on l1 regularization vs l2 regularization).
    Set plot=True to show a barplot of the importance rankings.
    Remember that the coefficients are interpreted marginal to all else in the model.'''
    if type(alpha) != float: #Check for misspelled criterion.
        alpha = float(alpha)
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
    X, Y = qs.sft_to_xy(sft, xcols, labelcol, median_impute=True, standardizeX=True)
    if len(Y.unique()) != 2:
        return "ERROR: elastic net feature ranking currently only supports two-label data sets"
    if type(Y) != np.ndarray:
        binarizer = LabelBinarizer()
        Y = binarizer.fit_transform(Y)
        if len(Y.shape)==2:
            Y = Y.ravel()
    clf = SGDClassifier(loss='log_loss', penalty='elasticnet', alpha=alpha, l1_ratio=l1_ratio, n_jobs=multithread_cores, class_weight='balanced', max_iter=2000)
    clf.fit(X, Y)
    rankings =pd.DataFrame(zip(xcols, clf.coef_.ravel()), columns=['Features', 'Coefs'])
    rankings['Importance'] = np.abs(rankings.Coefs)
    rankings.sort_values(by='Importance', ascending=False, inplace=True)
    if plot==True:
        # Plot the feature importances of the elastic net
        fig, ax = plt.subplots(figsize=(10,10))   
        sns.barplot(y="Features", x="Importance", data=rankings)
        plt.title("Feature importances")
        plt.show()
    return rankings

def enet_cv(sft, xcols, labelcol, cross_val_folds=3, optimization_metric = 'roc_auc', output='rankings', plot=False, multithread_cores=1):
    '''Sets alpha and l1_ratio from a very wide cross-validated search. Should
    almost always be your default over enet_featrank, though it takes a while. 
    l1_ratio values close to 1 are approximately a lasso model, values close to 
    0 are approximately ridge.'''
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
    X, Y = qs.sft_to_xy(sft, xcols, labelcol, median_impute=True, standardizeX=True)
    if len(Y.unique()) != 2:
        return "ERROR: elastic net feature ranking currently only supports two-label data sets"
    if type(Y) != np.ndarray:
        binarizer = LabelBinarizer()
        Y = binarizer.fit_transform(Y)
        if len(Y.shape)==2:
            Y = Y.ravel()
    l1_rs = [0.1, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.92, 0.94, 0.96, 0.98, 0.99]
    alphas = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
    parameters = {
    'alpha': alphas, 
    'l1_ratio' : l1_rs, 
    }
    cv = StratifiedKFold(n_splits=cross_val_folds, shuffle=True, random_state=42)
    grid_search = GridSearchCV(SGDClassifier(class_weight='balanced', loss='log_loss', penalty='elasticnet', max_iter=2000), parameters, scoring=optimization_metric, cv=cv, n_jobs=multithread_cores, return_train_score=False)
    start = time.time()
    grid_search.fit(X, Y)
    end = time.time()
    print('Time required to fit: ',str(end-start))
    best_params = grid_search.best_params_
    # Return
    if output=='rankings':
        print("Optimal value of alpha: "+str(best_params['alpha']))
        print("Optimal value of l1_ratio: "+str(best_params['l1_ratio']))
        return qs.enet_featrank(sft, xcols, labelcol, alpha=best_params['alpha'], l1_ratio=best_params['l1_ratio'], plot=plot, multithread_cores=multithread_cores)
    elif output=='params':
        return best_params
    elif output=='both':
        return qs.enet_featrank(sft, xcols, labelcol, alpha=best_params['alpha'], l1_ratio=best_params['l1_ratio'], plot=plot, multithread_cores=multithread_cores), best_params
    