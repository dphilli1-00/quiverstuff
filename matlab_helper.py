# -*- coding: utf-8 -*-
"""
Created on Tue Feb 27

@author: nbusch
"""
from __future__ import division as _division, print_function as _print_function

import pandas as pd 
import numpy as np 


def pandas_to_matlab(df, return_class='list'):
    '''Utility functions for returning python pandas classes to something Matlab can read.'''
    if return_class=='list':
        return df.values.tolist()
    elif return_class=='values':
        return df.values
    elif return_class == 'dict':
        return df.to_dict('list')
    elif return_class == 'blocks':
        return df.as_blocks()
    elif return_class == 'csv':
        return df.to_csv(index=False)
    elif return_class=='matrix':
        return df.as_matrix()
    else:
        return
    
def pandas_to_csv(df, filename, na_rep='NA'):
    return df.to_csv(filename, index=False, na_rep=na_rep)

def pandas_filter_isequal(df, single_column, single_value):
    return df[df[single_column]==single_value]

def pandas_filter_isnotqeual(df, single_column, single_value):
    return df[df[single_column]!=single_value]

def pandas_filter_isin(df, single_column, value_list):
    if type(value_list) != list:
        return "Error: values to match must be a python list."
    else:
        return df[df[single_column].isin(value_list)]
    
def pandas_select_cols(df, column_list):
    return df[column_list]

def pandas_select_startswith(df, start_string):
    column_list = [col for col in df if col.startswith(start_string)]
    return df[column_list]

def pandas_select_endswith(df, end_string):
    column_list = [col for col in df if col.endswith(end_string)]
    return df[column_list]

def pandas_compute_label(df, sourceCol, sourceList, labelCol, labelList):
    if type(sourceList) == np.ndarray:
        sourceList = sourceList.tolist()
    if type(labelList) == np.ndarray:
        labelList = labelList.tolist()
    if type(sourceList)==list and type(labelList)==list:
        df[labelCol] = np.nan
        for idx, group in enumerate(sourceList):
            print(str(group)+' -> '+str(labelList[idx]))
            df.loc[df[sourceCol]==group,labelCol] = labelList[idx]
    else:
        print('ERROR: sourceList and labelList must be lists.')
    return df
        
        
        
        
        
        