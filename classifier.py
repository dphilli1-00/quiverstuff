
# coding: utf-8

# In[1]:

# import packages, read data, prepare data for ML
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
import os
mingw_path = 'C:\\Program Files\\mingw-w64\\x86_64-8.1.0-posix-seh-rt_v6-rev0\\mingw64\\bin'
os.environ['PATH'] = mingw_path + ';' + os.environ['PATH']
import xgboost as xgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import ParameterGrid
from matplotlib import pylab as plt
import matplotlib
# import lime
# import lime.lime_tabular
import natsort
from collections import OrderedDict
import pickle
# get_ipython().magic(u'matplotlib inline')
# get_ipython().magic(u'matplotlib qt5')

np.random.seed(0)

# read data
df = pd.read_csv('UCB029_8step.csv')
print np.shape(df)
#print list(df.columns)

# use only plates 3 and 4 and exclude rows with genotype 'Control20b'
cond = ~(((df['PlateNumber'] == 3) | (df['PlateNumber'] == 4)) & (df['Genotype'] != 'Control20b'))
df.drop(df[cond].index, inplace=True)

# collect labels
Y = np.array([0 if 'KO' in label else 1 for label in np.array(df['Genotype'])])

unique_y, counts = np.unique(Y,return_counts=True)
print 'overall class balance:'
print '   ',np.sum(counts),'data points'
for i in range(len(unique_y)):
    print '   class ',unique_y[i],', ',100*counts[i]/np.sum(counts),'%'

# collect group labels
groups = np.array(df['WellNumber'])
# check group balance
unique_groups = np.unique(groups)
classes_groups = np.zeros(len(unique_groups))
for g in range(len(unique_groups)):
    classes_groups[g] = Y[groups == unique_groups[g]][0]
balance_0 = 1e0*np.sum(classes_groups == 0)/len(unique_groups)
balance_1 = 1e0*np.sum(classes_groups == 1)/len(unique_groups)

# drop not needed columns:
df.drop(['ExperimentID','SourceID','SourceNumber','RoundNumber','ImagingStart','WellNumber','Genotype',         'PlateNumber','PlateType','FOVNumber','fullProtocolName','CellType'],axis=1,inplace=True)
# collect features
X = np.array(df)

print np.shape(df)


# In[ ]:

# the ML pipeline

# number of simulations to run to estimate uncertainty
n_sim = 20
# number of groups to leave out (20% of all available groups)
p = len(np.unique(groups))/5

# stats to collect
holdout_scores = []
well_prob_0 = []
well_prob_1 = []
well_true = []
# collect the predicted and true Y values in each holdout set
Y_true = np.empty(0)
Y_pred = np.empty(0)
# collect the feature importances
f_imp_gain = np.empty([0,np.shape(X)[1]])
f_imp_cover = np.empty([0,np.shape(X)[1]])
f_imp_weight = np.empty([0,np.shape(X)[1]])

for sim in range(n_sim):
    
    #stratified well-level CV
    print sim
    # generate random holdout set
    gss = GroupShuffleSplit(n_splits=1, test_size=int(p*balance_0), random_state=np.random.randint(1e6))
    for other_index, holdout_index in gss.split(X[Y==0], Y[Y==0], groups=groups[Y==0]):        
        X_other_0, X_holdout_0 = X[Y==0][other_index], X[Y==0][holdout_index]
        Y_other_0, Y_holdout_0 = Y[Y==0][other_index], Y[Y==0][holdout_index]
        groups_other_0, groups_holdout_0 = groups[Y==0][other_index], groups[Y==0][holdout_index]
        
    gss = GroupShuffleSplit(n_splits=1, test_size=int(p*balance_1), random_state=np.random.randint(1e6))
    for other_index, holdout_index in gss.split(X[Y==1], Y[Y==1], groups=groups[Y==1]):        
        X_other_1, X_holdout_1 = X[Y==1][other_index], X[Y==1][holdout_index]
        Y_other_1, Y_holdout_1 = Y[Y==1][other_index], Y[Y==1][holdout_index]
        groups_other_1, groups_holdout_1 = groups[Y==1][other_index], groups[Y==1][holdout_index]

    X_holdout = np.append(X_holdout_0,X_holdout_1,axis=0)
    Y_holdout = np.append(Y_holdout_0,Y_holdout_1,axis=0)
    groups_holdout = np.append(groups_holdout_0,groups_holdout_1,axis=0)
    X_other = np.append(X_other_0,X_other_1,axis=0)
    Y_other = np.append(Y_other_0,Y_other_1,axis=0)
    groups_other = np.append(groups_other_0,groups_other_1,axis=0)
#     print np.shape(X_other),np.shape(X_holdout)
#     print np.shape(Y_other),np.shape(Y_holdout)
#     print np.unique(groups_other)
#     print np.unique(groups_holdout)
#     unique_groups = np.unique(groups_holdout)
#     print len(unique_groups)
#     for g in range(len(unique_groups)):
#         print Y[groups == unique_groups[g]][0]
    
    # generate random test set
    gss = GroupShuffleSplit(n_splits=1, test_size=int(p*balance_0), random_state=np.random.randint(1e6))
    for train_index, test_index in gss.split(X_other[Y_other == 0], Y_other[Y_other == 0], groups=groups_other[Y_other == 0]):        
        X_train_0, X_test_0 = X_other[Y_other == 0][train_index], X_other[Y_other == 0][test_index]
        Y_train_0, Y_test_0 = Y_other[Y_other == 0][train_index], Y_other[Y_other == 0][test_index]
        groups_train_0, groups_test_0 = groups_other[Y_other == 0][train_index], groups_other[Y_other == 0][test_index]
        
    gss = GroupShuffleSplit(n_splits=1, test_size=int(p*balance_1), random_state=np.random.randint(1e6))
    for train_index, test_index in gss.split(X_other[Y_other == 1], Y_other[Y_other == 1], groups=groups_other[Y_other == 1]):        
        X_train_1, X_test_1 = X_other[Y_other == 1][train_index], X_other[Y_other == 1][test_index]
        Y_train_1, Y_test_1 = Y_other[Y_other == 1][train_index], Y_other[Y_other == 1][test_index]
        groups_train_1, groups_test_1 = groups_other[Y_other == 1][train_index], groups_other[Y_other == 1][test_index]
        
    X_train = np.append(X_train_0,X_train_1,axis=0)
    Y_train = np.append(Y_train_0,Y_train_1,axis=0)
    groups_train = np.append(groups_train_0,groups_train_1,axis=0)
    X_test = np.append(X_test_0,X_test_1,axis=0)
    Y_test = np.append(Y_test_0,Y_test_1,axis=0)
    groups_test = np.append(groups_test_0,groups_test_1,axis=0)
#     print np.shape(X_train),np.shape(X_test)
#     print np.shape(Y_train),np.shape(Y_test)
#     print np.unique(groups_train)
#     print np.unique(groups_test)
#     unique_groups = np.unique(groups_test)
#     print len(unique_groups)
#     for g in range(len(unique_groups)):
#         print Y[groups == unique_groups[g]][0]
    
    # XGBoost parameters to explore
    param_grid = {"learning_rate": [1e0],
                  "objective":['binary:logistic'],
                  #"reg_alpha": [0.1,0.31622777,1.,3.16227766,10.],
                  "missing": [np.nan], 
                  "colsample_bytree": [0.9],
                  "subsample": [0.66],
                  #"reg_lambda": [0.1,0.31622777,1.,3.16227766,10.],
                  "n_estimators": [100,200,500,1000,2000]}

    XGB = xgb.XGBClassifier()
    
    # collect test scores for each param. combo
    scores = np.zeros(len(ParameterGrid(param_grid)))
    for i in range(len(ParameterGrid(param_grid))):
        g = ParameterGrid(param_grid)[i]
        XGB.set_params(**g)
        XGB.fit(X_train,Y_train)
        Y_p = XGB.predict(X_test)
        scores[i] = accuracy_score(Y_test,Y_p)

    # select best param. combo 
    best_params = np.array(ParameterGrid(param_grid))[scores == np.max(scores)]
    print len(best_params)
    print best_params[0]
    
    # predict the holdout set
    g = best_params[0] # multiple parameter combinations could give max(scores) so you could consider ensembling at this point
    XGB.set_params(**g)
    XGB.fit(X_train,Y_train)
    Y_p = XGB.predict(X_holdout)
    holdout_scores.append(accuracy_score(Y_holdout,Y_p))

    # collect the predicted and true Y values
    Y_pred = np.append(Y_pred,Y_p)
    Y_true = np.append(Y_true,Y_holdout)
    
    # collect the feature importances
    d_weight = XGB.booster().get_score(importance_type='weight')
    d_cover = XGB.booster().get_score(importance_type='cover')
    d_gain = XGB.booster().get_score(importance_type='gain')
    
    # sort keys and save feature importances
    keys = natsort.natsorted(d_weight.keys())    
    d_weight_sorted = OrderedDict((k, d_weight[k]) for k in keys)
    indcs = [int(s[1:]) for s in d_weight_sorted.keys()]
    f_imp = np.zeros(np.shape(X)[1])
    f_imp[indcs] = d_weight_sorted.values()
    f_imp_weight = np.append(f_imp_weight,f_imp[None,:],axis=0)
    
    keys = natsort.natsorted(d_cover.keys())    
    d_cover_sorted = OrderedDict((k, d_cover[k]) for k in keys)
    indcs = [int(s[1:]) for s in d_cover_sorted.keys()]
    f_imp = np.zeros(np.shape(X)[1])
    f_imp[indcs] = d_cover_sorted.values()
    f_imp_cover = np.append(f_imp_cover,f_imp[None,:],axis=0)
    
    keys = natsort.natsorted(d_gain.keys())    
    d_gain_sorted = OrderedDict((k, d_gain[k]) for k in keys)   
    indcs = [int(s[1:]) for s in d_gain_sorted.keys()]
    f_imp = np.zeros(np.shape(X)[1])
    f_imp[indcs] = d_gain_sorted.values()
    f_imp_gain = np.append(f_imp_gain,f_imp[None,:],axis=0)
    
#     print d_weight_sorted
#     print f_imp_weight
    
    print '      holdout score:', accuracy_score(Y_holdout,Y_p)
    print '      baseline:', 1e0*np.sum(Y_holdout==0)/len(Y_holdout)
    
    # calculate well probabilities using the average source probabilities
    unique_groups = np.unique(groups_holdout)
    Y_probs = XGB.predict_proba(X_holdout)
    
    prior_c0 = 1e0 - 1e0*np.sum(Y_train)/len(Y_train)
    prior_c1 = 1e0*np.sum(Y_train)/len(Y_train)
    print prior_c0, prior_c1
    for g in range(len(unique_groups)):
        mask = groups_holdout == unique_groups[g]
        prob_0 = np.mean(Y_probs[mask,0])
        prob_1 = np.mean(Y_probs[mask,1])
        well_true.append(Y_holdout[mask][0])
        well_prob_0.append(prob_0)
        well_prob_1.append(prob_1)

f_name = open('stats.dat','w')
pickle.dump([holdout_scores,well_prob_0,well_prob_1,well_true,Y_true,Y_pred,f_imp_gain,f_imp_cover,f_imp_weight],f_name)
f_name.close()


# In[ ]:

# z-factor (z prime)
# https://en.wikipedia.org/wiki/Z-factor

f = open('stats.dat','rb')
[holdout_scores,well_prob_0,well_prob_1,well_true,Y_true,Y_pred,f_imp_gain,f_imp_cover,f_imp_weight] = pickle.load(f)

well_true = np.array(well_true)
well_prob_0 = np.array(well_prob_0)
well_prob_1 = np.array(well_prob_1)



plt.scatter(well_true+np.random.normal(loc=0,scale=0.05,size=len(well_true)),well_prob_0,label='class KO prob.',s=20)
#plt.scatter(well_true+np.random.normal(loc=0,scale=0.05,size=len(well_true)),well_prob_1,label='class WT prob.',s=20)
plt.xticks([0,1],['KO','WT'])
plt.hlines(0.5,-0.5,1.5,linestyles='dotted')
plt.xlim([-0.5,1.5])
plt.ylim([0,1])
plt.xlabel('true classes')
plt.ylabel('predicted KO probabilites')
#plt.legend()
plt.tight_layout()
plt.show()

mean0 = np.mean(well_prob_0[well_true == 0])
std0 = np.std(well_prob_0[well_true == 0])
mean1 = np.mean(well_prob_0[well_true == 1])
std1 = np.std(well_prob_0[well_true == 1])

print 1e0-3e0*(std0+std1)/(np.abs(mean1-mean0))

mean0 = np.mean(well_prob_1[well_true == 0])
std0 = np.std(well_prob_1[well_true == 0])
mean1 = np.mean(well_prob_1[well_true == 1])
std1 = np.std(well_prob_1[well_true == 1])

print 1e0-3e0*(std0+std1)/(np.abs(mean1-mean0))



# In[ ]:

# plot figures

matplotlib.rcParams.update({'font.size': 13})

def plot_fimp(f_imp,f_imp_type):
    med_f_imp = np.median(f_imp,axis=0)
    err_n = med_f_imp - np.percentile(f_imp,16,axis=0)
    err_p = np.percentile(f_imp,84,axis=0) - med_f_imp
    f_names = np.array(df.columns)

    sorted_indcs = np.argsort(med_f_imp)[::-1]

    plt.figure(figsize=(4,4))
    plt.errorbar(np.arange(10), med_f_imp[sorted_indcs[:10]], yerr=[err_n[sorted_indcs[:10]],err_p[sorted_indcs[:10]]], fmt='o')
    plt.xticks(range(10),f_names[sorted_indcs[:10]], rotation='vertical')
    plt.ylabel(f_imp_type)
    #plt.tight_layout()
    plt.show()

    return

def plot_f_dist(f,labels):
    f_name = f.name
    
    mask = pd.notnull(f)
    
    plt.hist(f[(labels==0)&mask],bins=100,color='b',alpha=0.5,label='KO',normed=True)#,range=(np.percentile(f,2),np.percentile(f,98)))
    plt.hist(f[(labels==1)&mask],bins=100,color='r',alpha=0.5,label='WT',normed=True)#,range=(np.percentile(f,2),np.percentile(f,98)))
    plt.xlabel(f_name)
    plt.ylabel('prob. density')
    plt.legend()
    plt.tight_layout()
    plt.show()

    return

def plot_f_scatter(f1,f2,labels):
    f_name1 = f1.name
    f_name2 = f2.name
    
    mask = pd.notnull(f1) & pd.notnull(f2)
    
    plt.scatter(f1[labels==0&mask],f2[labels==0&mask],s=10,label='KO')
    plt.scatter(f1[labels==1&mask],f2[labels==1&mask],s=10,label='WT')
    plt.legend()
    plt.xlabel(f_name1)
    plt.ylabel(f_name2)
    plt.tight_layout()
    plt.show()
    
    xmin = f1.min()
    xmax = f1.max()
    ymin = f2.min()
    ymax = f2.max()

    plt.figure(figsize=(10,4))
    plt.subplot(1, 2, 1)
    plt.hist2d(f1[(labels==0)&mask],f2[(labels==0)&mask],30,normed=True,range=np.array([(xmin, xmax), (ymin, ymax)]))
    plt.xlabel(f_name1)
    plt.ylabel(f_name2)
    plt.title('KO')
    plt.colorbar()
    plt.subplot(1, 2, 2)
    plt.hist2d(f1[(labels==1)&mask],f2[(labels==1)&mask],30,normed=True,range=np.array([(xmin, xmax), (ymin, ymax)]))
    plt.xlabel(f_name1)
    plt.ylabel(f_name2)
    plt.title('WT')
    plt.colorbar(label='prob. density')
    plt.tight_layout()
    plt.show()
    
    return

# feature importances
plot_fimp(f_imp_weight,'weight')
plot_fimp(f_imp_gain,'cover')
plot_fimp(f_imp_cover,'gain')

# top 2 weight features
plot_f_dist(df['snowiness'],Y)
plot_f_dist(df.loc[df['dF_over_F'] <= 1,'dF_over_F'],Y[df['dF_over_F'] <= 1])
plot_f_scatter(df.loc[df['dF_over_F'] <= 1,'snowiness'],df.loc[df['dF_over_F'] <= 1,'dF_over_F'],Y[df['dF_over_F'] <= 1])

# top 2 cover features
plot_f_dist(df['Ramp_1_minDeriv'],Y)
plot_f_dist(df['SC_AllStim_minDeriv_Follow'],Y)
plot_f_scatter(df['Ramp_1_minDeriv'],df['SC_AllStim_minDeriv_Follow'],Y)

#top 2 gain features
plot_f_dist(df['Ramp_1_minDeriv'],Y)
plot_f_dist(df['SC_AllStim_minDeriv'],Y)
plot_f_scatter(df['Ramp_1_minDeriv'],df['SC_AllStim_minDeriv'],Y)


# other notable features
plot_f_scatter(df['somaCenterX'],df['somaCenterY'],Y)
plot_f_dist(df['somaCenterX'],Y)
plot_f_dist(df['somaCenterY'],Y)


# In[ ]:



