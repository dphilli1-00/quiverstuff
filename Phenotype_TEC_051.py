''' Phenotype_TEC_051.py
Rough outline:
- Load Aggregated Data
- Load feature list
- Initialize optimization problem
- run optimization algorithm
    - Monitor?
- Validate output

TODO: Write fitness function
        - Should take bit string of features as argument, I think?
        - reference custom fitness function types for `mlrose`
        - fitness value should be out-of-sample SSMD, maximize
            - Do I want the partitioning to be fixed or random?
            - Random gets me more validity, but the search function might just get stuck
'''
import mlrose
import numpy as np
import pandas as pd
import ldaFitnessFxn
import pdb
import csv
import sys
import os


sys.path.append(os.getcwd())

# Import dataframe
dataFile = ('C:\\Users\\steve.ryan\\Box\\steve.ryan\\02 TECPR2\\2019-03 - Phenotyping\\'
            'TEC-051\\tecReducedWFT.csv')
wft = pd.read_csv(filepath_or_buffer=dataFile)

# Input list of intereting features for optimization function
filePath = ('C:\\Users\\steve.ryan\\Box\\steve.ryan\\02 TECPR2\\2019-03 - Phenotyping\\'
            'TEC-051\\wellFeaturesAfterRFFGF.csv')

with open(filePath, 'r') as f:
    reader = csv.reader(f)
    nestedList = list(reader)
del nestedList[0]  # First element is a column header, 'Var1'
featureList = [feat for sub in nestedList for feat in sub]

# Define custom fitness function in mlrose class
fitness = mlrose.CustomFitness(ldaFitnessFxn.ldaFitnessFxn,
                               problem_type='discrete',
                               kwargs=(wft, featureList))

optProblem = mlrose.DiscreteOpt(length=len(featureList), fitness_fn=fitness,
                                maximize=True, max_val=2)
initArray = np.zeros(138)
initArray[25] = 1
initArray[7] = 1
initArray[33] = 1
initArray[134] = 1
initArray[117] = 1
initArray[113] = 1
initArray[95] = 1
best_state, best_fitness, fitness_curve = mlrose.random_hill_climb(
                        problem=optProblem, restarts=100, curve=True)
# best_state, best_fitness, fitness_curve = mlrose.mimic(optProblem)
best_state_features = [feature for (feature, state_i) in zip(featureList, best_state) if state_i > 0]

pdb.set_trace()
'''
(Pdb) best_state
array([0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1,
       0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0,
       0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0,
       0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
       0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0,
       0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0,
       0, 0, 1, 0, 0, 0])
(Pdb) sum( best_state )
54
(Pdb) best_fitness
2.6930048739938215
(Pdb) featureList[best_state>0]
*** TypeError: only integer scalar arrays can be converted to a scalar index
(Pdb) best_state_features =
[feature for (feature, state_i) in zip(featureList, best_state) if state_i > 0]
(Pdb) len(best_state_features)
54
(Pdb) best_state_features
['Ramp_1_ahp_First', 'Ramp_1_firstSpikeRate', 'Ramp_1_firstSpikeStimulusPower',
'Ramp_1_lastSpikeStimulusPower', 'Ramp_1_maxDeriv', 'Ramp_1_maxSpikeRate',
'Ramp_1_maxSpikeRateStimulusPower', 'Ramp_1_maxSpikeRateTime', 'Ramp_1_minDeriv_First',
'Ramp_1_postMaxConcavity', 'Ramp_1_preMaxConcavity', 'Ramp_1_width', 'Ramp_2_ahp_First',
'Ramp_2_lastSpikeRate', 'Ramp_2_maxDeriv', 'Ramp_2_maxSpikeRate', 'Ramp_2_minDeriv',
'Ramp_2_postMaxConcavity', 'SC_1_realIsi', 'SC_1_height_First', 'SC_1_preMaxConcavity',
'SC_1_riseTime', 'SC_1_width', 'SC_2_ahp', 'SC_2_propSingleSpiker', 'SC_2_realIsi',
'SC_2_frequency_propZero', 'SC_2_frequency', 'SC_2_lastSpikeTime', 'SC_2_maxDeriv',
'SC_2_numSpikes_propZero', 'SC_2_numSpikes', 'SC_2_postMaxConcavity', 'SC_2_riseTime',
'SC_3_realIsi', 'SC_3_frequency', 'SC_3_postMaxConcavity', 'SC_4_realIsi',
'SC_4_firstInstantaneousFrequency', 'SC_4_frequency_propZero', 'SC_4_height_First',
'SC_4_minDeriv', 'SC_4_numSpikes_propZero', 'SC_4_numSpikes', 'SC_4_riseTime',
'SC_4_spikeFreqAdapt', 'SC_5_ahpTime', 'SC_5_propSingleSpiker', 'SC_5_height',
'SC_5_spikeFreqAdapt', 'SC_6_propSingleSpiker', 'SC_6_frequency', 'SC_6_height',
'SC_6_numSpikes']


(Pdb) best_fitness
-18.289095501573897
(Pdb) best_state
array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0,
       0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0,
       0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
       0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1,
       0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
       0, 0, 1, 0, 0, 0])

['Ramp_1_lastSpikeRate',
'Ramp_1_maxSpikeRateStimulusPower',
'SC_2_ahp',
'SC_2_ahpTime',
'SC_2_lastSpikeTime',
'SC_3_postMaxConcavity',
'SC_4_lastSpikeTime',
'SC_4_minDeriv',
'SC_4_numSpikes',
'SC_5_ahpTime',
'SC_6_ahpTime',
'SC_6_riseTime_First']

['Ramp_1_preMaxConcavity',
'Ramp_1_riseTime',
'Ramp_2_ahp_First',
'SC_2_ahp',
'SC_2_width',
'SC_3_firstSpikeTime',
'SC_3_riseTime',
'SC_4_frequency',
'SC_4_spikeFreqAdapt',
'SC_5_firstSpikeTime',
'SC_5_maxDeriv',
'SC_5_postMaxConcavity',
'SC_5_width',
'SC_6_ahpTime', '
SC_6_propSingleSpiker',
'SC_6_realIsi',
'SC_6_numSpikes_propZero', 'SC_6_preMaxConcavity_First']
'''
