# -*- coding: utf-8 -*-
"""
Demonstration of advanced analytics functionality
"""

# Import qstate package alongside other packages
import qstate_ml as qs

#%% get_sft module
# We have a number of modules for loading and cleaning source feature tables.
filename = "T:/Users/nate.delaneybusch/Projects/UCB_PowerSim/Jan_31_2018/8steps_labeled.csv"

## load_sft automatically imports the sft as a pandas data frame, and adds support
## for importing csv, xls, xlsx, and xlsm files without manual wrangling.
sft = qs.load_sft(filename)
type(sft) #sft is a pandas data frame

## clean_sft adds fields to uniquely name every plate, well, movie, and source,
## if possible, in a standardized machine-learning-friendly way.
sft = qs.clean_sft(sft)
sft[['plate_unique','well_unique', 'fov_unique', 'source_unique']].head() #new columns

# Additional cleaning:
sft = sft.loc[sft.cell_wt_ref==1,] #input sft is filtered to compare WT to KO using the "cell_wt_ref" column.
sft = sft.loc[sft.cell_line=='11a',] #input sft is filtered to only use 11a cells.
df = sft.select_dtypes(include=['float64', 'int64', 'float32', 'int32']) #restrict to numeric columns
xcols = [col for col in df if col.startswith('SC_AllStim')] #find the columns that start with "SC_AllStim"
print(xcols) #A list of features we want to use for machine learning

## sft_to_xy makes a set of predictor variables and an outcome variable for use with sklearn.
## This function is embedded within many of our custom ml algorithms so does not need
## to generally be run manually. It automatically removes rows with missing labels. 
X, Y = qs.sft_to_xy(sft, xcols, 'condition')
print(X.isna().sum()) #But note that many of the features have missing data. You'll want to handle these.

X, Y = qs.sft_to_xy(sft, xcols, 'condition', median_impute=True) #You can also just tell sft_to_xy to use median imputation.
print(X.isna().sum())

#%% Feature Ranking by Random Forests
# We have a random forest algorithm for feature ranking. You need to pass it an
# sft (either a pandas data frame or a filename it can load using load_sft), xcols
# and a labelcol. Criterion options are "gini", "entropy", or "shap". Use the multithread
# cores option to speed it up for free.
rankings = qs.rf_featrank(sft, xcols, 'condition', multithread_cores=6, plot=True) 
print(rankings) #Importance is in units of the criterion specified to fit the random forest. We want features with a high importance but a low sd.

## You can control the criterion by passing it as a variable. Turn plotting off with plot=False
rankings = qs.rf_featrank(sft, xcols, 'condition', multithread_cores=6, criterion = 'entropy', plot=False)
print(rankings)

rankings = qs.rf_featrank(sft, xcols, 'condition', multithread_cores=6, criterion = 'shap', plot=False)
print(rankings)

## You can also pass a dictionary saying what the features should "startswith" or 
## "endswith" in order to select particular features on the fly. Non-numeric features
## will be ignored in this auto-selection process.
rankings = qs.rf_featrank(sft, xcols={'startswith' : 'Ramp_AllStim'}, labelcol='condition', multithread_cores=6, plot=True)
print(rankings)

## You can also manually set the parameters used to fit the random forest by passing it a dictionary of values.
## See descriptions at http://scikit-learn.org/dev/modules/generated/sklearn.ensemble.RandomForestClassifier.html#sklearn.ensemble.RandomForestClassifier
## You can use this as a template
override_params = {'n_estimators' : 1000,
                'criterion' : 'gini', 
                'min_samples_leaf' : 5, #default 15
                 'max_features' : "log2", #default sqrt
                 'class_weight' : "balanced", 
                 'n_jobs' : 6, #default 1
                 'oob_score' : True,
                 'random_state' : 42}
xcols = [col for col in df if col.startswith('Ramp_AllStim')]
rankings = qs.rf_featrank(sft, xcols, 'condition', rf_params=override_params, plot=True) #Note that multithreading and gini are both specified in the override params rather than explicit variables. This is one option.

## You can also specify only the specific parameters you want to change from default,
## and/or opt to use the multithread_cores or criterion variables to set these 
## particular features. 
## This function call is equivilant to the one above:
override_params = {'min_samples_leaf' : 5, #default 15
                 'max_features' : "log2" #default sqrt
                 }

rankings = qs.rf_featrank(sft, xcols, 'condition', rf_params=override_params, multithread_cores=6, criterion = 'gini', plot=True) #Note that multithreading and gini are both specified in the explicit variables instead of the override params here. This is another option.

## We have a helper function for return a dictionary of default values for you to manipulate as desired:
override_params = qs.rf_default_params() #loads a dictionary of default params
override_params['min_samples_leaf'] = 5 #changes the number of samples required for a terminus leaf from 15 to 5

# We also have a function to cross-validate the possible parameters and return the best.
# Note that even the single set values need to be in parentheses.
# Anything not set here will remain at default.
override_params = {'n_estimators' : [1000],
                'min_samples_leaf' : [2, 10], #default 15
                 'max_features' : ["log2", "sqrt", 8], #default sqrt
                 }

best_params = qs.rf_cv(sft, xcols, 'condition', override_params, cross_val_folds=3, criterion = 'gini', multithread_cores=6)
rankings = qs.rf_featrank(sft, xcols, 'condition', rf_params=best_params, criterion = 'gini', multithread_cores=6, plot=True) #Pass the best parameters to the random forest feature selection.

# The cross-validation parameter dictionary requires that even solitary values
# be passed as a list (notice everything in override_params above is in brackets).
# You can get default values with a list by running:
override_params = qs.rf_default_params(for_cv=True) #Get override params
override_params['max_features']=[2,4,6,8,10,12,14] #Change the max_features default to a list of values to search
best_params = qs.rf_cv(sft, xcols, 'condition', override_params, cross_val_folds=3, criterion = 'gini', multithread_cores=6) #find best params

#%% Feature Ranking by Regularized Regression
# We also have penalized regression methods for feature ranking. The importance 
# values returned are the absolute values of the standardized beta coefficients 
# of the fitted model.

# Select columns that begin with "SC_AllStim" but do not end in "First" or "Follow"
xcols1 = [col for col in df if col.startswith('SC_AllStim')]
xcols2 = [col for col in df if col.endswith('_Follow')]
xcols3 = [col for col in df if col.endswith('_First')]

xcols = [x for x in xcols1 if x not in (xcols2+xcols3)]

# The lasso feature ranking algorithm is called just like the random forest, only
# there is just a single parameter to pass - C (the inverse strength of the regularization
# penalty). Under the hood, it's important to note that:
# A) features specified in xcols will be automatically z-transformed
# B) the labelcol ('condition') will be automatically binarized (i.e. turned into 1s and 0s).
# These transformations are local to the function namespace, and don't impact the
# sft you pass it.
# Finally, note that lasso does not support multithreading (though it is fast anyways).
# The us case for lasso is when you have dozens (not hundreds) of low-correlation
# featurse that you want to aggressively arbitrate between.
rankings = qs.lasso_featrank(sft, xcols, 'condition', C=0.1, plot=True)
print(rankings)

# There is an iterative cross-validation procedure to derive the optimal value of C.
# It begins looking across 11 orders of magnitude, then tunes the best of those
# to three additional significant digits. By default, it will print the final value
# of C and then return a results table fit by that value:
rankings = qs.lasso_adaptive_cv(sft, xcols, 'condition', plot=True, multithread_cores=6)
print(rankings)

# You can also ask it to return the optimal value of C instead:
best_C = qs.lasso_adaptive_cv(sft, xcols, 'condition', multithread_cores=6, output='params')
print(best_C)

# or both:
rankings, best_C = qs.lasso_adaptive_cv(sft, xcols, 'condition', plot=True, multithread_cores=6, output='both')
print(rankings)
print(best_C)

# By default, the cross-validation optimizes the area under the receiver operating 
# characteristics curve, balancing the true positive rate and false positive rate.
# You can change this optimization score to any Classification score on this page here:
# http://scikit-learn.org/stable/modules/model_evaluation.html#common-cases-predefined-values
# For example, you can instead optimize log-loss like this:
rankings = qs.lasso_adaptive_cv(sft, xcols, 'condition', optimization_metric='neg_log_loss', plot=True, multithread_cores=6)
print(rankings)

# The elastic net is useful in cases where A) multicolinearity is high, or B) you 
# have a large number of features. It's fast enough that the cross-validated 
# optimized version should almost always be your default.
xcols = [col for col in df if col.startswith('SC_AllStim')]
rankings = qs.enet_cv(sft, xcols, 'condition', cross_val_folds=6, plot=True, multithread_cores=6)
print(rankings)

# It can also, theoretically, handle a larger number of initial features.
xcols1 = [col for col in df if col.startswith('SC_')]
xcols4 = [col for col in df if col.startswith('SC_AllStim')]
xcols5 = [col for col in df if col.startswith('SC_Spontaneous')]
xcols6 = [col for col in df if col.startswith('SC_1')]
xcols = [x for x in xcols1 if x not in (xcols2+xcols3+xcols4+xcols5+xcols6)]
print(xcols)
rankings = qs.enet_cv(sft, xcols, 'condition', cross_val_folds=6, plot=True, multithread_cores=6)
print(rankings)

# If you want to push more features all the way to 0, use the elastic net with 
# the manual hyperparameters and select a value of alpha higher.
rankings1 = qs.enet_featrank(sft, xcols, 'condition', alpha=0.001, l1_ratio=0.2, plot=True)
rankings2 = qs.enet_featrank(sft, xcols, 'condition', alpha=0.01, l1_ratio=0.2, plot=True)
rankings3 = qs.enet_featrank(sft, xcols, 'condition', alpha=0.1, l1_ratio=0.2, plot=True)

#%% Feature Ranking Pipelines
# Here is one example of stringing together these techniques:
## Load and select data
filename = "T:/Users/nate.delaneybusch/Projects/UCB_PowerSim/Jan_31_2018/8steps_labeled.csv"
sft = qs.load_sft(filename)
sft = sft.loc[sft.cell_wt_ref==1,] #input sft is filtered to compare WT to KO using the "cell_wt_ref" column.
sft = sft.loc[sft.cell_line=='11a',] #input sft is filtered to only use 11a cells.
df = sft.select_dtypes(include=['float64', 'int64', 'float32', 'int32']) #restrict to numeric columns
xcols1 = [col for col in df if col.startswith('SC_')]
xcols2 = [col for col in df if col.endswith('_Follow')]
xcols3 = [col for col in df if col.endswith('_First')]
xcols4 = [col for col in df if col.startswith('SC_AllStim')]
xcols5 = [col for col in df if col.startswith('SC_Spontaneous')]
xcols6 = [col for col in df if col.startswith('SC_1')]
xcols = [x for x in xcols1 if x not in (xcols2+xcols3+xcols4+xcols5+xcols6)]
print(xcols) #A list of features we want to use for machine learning

## Run feature selection pipeline
rankings1 = qs.enet_featrank(sft, xcols, 'condition', alpha=0.002, l1_ratio=0.9, plot=True, multithread_cores=6) #initial selection via elastic net
override_params = qs.rf_default_params(for_cv=True) #Get override params for random forest
override_params['max_features']= range(3,int(len(rankings1[rankings1['Importance']>0])*(0.5)),3) #note: may not work correctly in python 3.6 given the changes to "range"
override_params['min_samples_leaf']=[2,8,15]
best_params = qs.rf_cv(sft, rankings1.Features.tolist(), 'condition', override_params, cross_val_folds=3, criterion = 'gini', multithread_cores=6) #find best params for random forest
rankings2 = qs.rf_featrank(sft, rankings1.Features.tolist(), 'condition', rf_params=best_params, criterion = 'gini', multithread_cores=6, plot=True) #Pass the best parameters to the random forest feature selection to rank remaining features.
rankings3 = qs.lasso_adaptive_cv(sft, rankings2.head(30).Features.tolist(), 'condition', plot=True, multithread_cores=6) #Aggressively prune the top 30 features from the random forest using cross-validated lasso.


