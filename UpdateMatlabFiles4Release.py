import os
from os import path
import pandas as pd
import sys

"""
Note - Simplest path to run this:
- Open an Anaconda command Prompt (NOT Powershell)
- type 'activate base'
- navigate to the folder containing this
- type 'python UpdateMatlabFiles4Release.py' to switch to master
- type 'python UpdateMatlabFiles4Release.py inverse' to switch to releaseTest
"""


def verify(root, data, inverse=False):
    src_col, des_col = 'oldFilename', 'newFilename'
    if inverse:
        src_col, des_col = des_col, src_col
    
    for idx in data.index:
        row = data.loc[idx]
        src = os.path.join(root, row['path'], row[src_col])
        if not os.path.isfile(src):
            return False    
    return True


def rename_files(root, data, inverse=False):
    src_col, des_col = 'oldFilename', 'newFilename'
    if inverse:
        src_col, des_col = des_col, src_col
    
    for idx in data.index:
        row = data.loc[idx]
        src = os.path.join(root, row['path'], row[src_col])
        des = os.path.join(root, row['path'], row[des_col])
        os.rename(src, des)
    return


def update_files(root, data, inverse=False):
    src_col, des_col = 'oldText', 'newText'
    if inverse:
        src_col, des_col = des_col, src_col
    
    for idx in data.index:
        row = data.loc[idx]
        filepath = os.path.join(root, row['path'])
        with open(filepath, 'r') as fd:
            lines = fd.read()
        if row[src_col] in lines:
            lines = lines.replace(row[src_col], row[des_col])
        else:
            print('Warning: no changes in file', row['path'])
        with open(filepath, 'w') as fd:
            fd.write(lines)
    return


def update_all(root, filedata, textdata, inverse=False):
    '''
    Change filenames and file contents based on the specification.
        Parameters:
            root (str): matlab root path
            filedata (dataframe): list of filenames to change
            textdata (dataframe): list of file contents to change
            inverse (bool): False (default) - for the synch from releaseTest to master; True - for the opposite direction 
        Returns:
            None
    '''

    if verify(root, filedata, inverse):
        if not inverse:
            rename_files(root, filedata, inverse)
        update_files(root, textdata, inverse)
        if inverse:
            rename_files(root, filedata, inverse)
    else:
        print('Double check inverse option - files do not exist')
    return


if __name__ == '__main__':
    textdata = pd.read_excel('ListOfChanges.xls', 'FileContentChanges')
    filedata = pd.read_excel('ListOfChanges.xls', 'FileNameChanges')
    matlab_root = '../../'

    argv = sys.argv
    if len(argv) == 1:
        update_all(matlab_root, filedata, textdata, inverse=False)
    elif len(argv) == 2 and argv[1] == 'inverse':
        update_all(matlab_root, filedata, textdata, inverse=True)
    else:
        print('Incorrect - expect python UpdateMatlabFiles4Release.py [inverse]')
