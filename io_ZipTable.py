# -*- coding: utf-8 -*-
"""
A module of functions for saving or loading q-state zipped feature tables.

This module is designed to work on the lightenv when imported directly from this
file. Here is an example (SUBSTITUTE THE FULL PATH):
    
from importlib.machinery import SourceFileLoader
ioZip = SourceFileLoader("ioZip","~/MATLAB/Analysis/Python Functions/AdvAnalytics_pypack/qstate_ml/misc/io_ZipTable.py").load_module()
df = ioZip.ReadTableFromZip('myWft.zip')
"""
# Imports
import os
import pandas as pd 
import json
from zipfile import ZipFile, ZIP_DEFLATED

# QSAAP dependencies
try:
    # Prefer the canonical qstate_ml
    from qstate_ml import load_sft
except ImportError:
    # If not available, use this function for the data loading.
    def load_sft(filename, sheet_num=0):
        '''Loads the csv located at 'filename'.'''
        sft = pd.read_csv(filename, header=0, low_memory=False)
        return sft

def LoadStructFromJson( jsonToRead ):
    '''Reads a json into a (nested) dict. jsonToRead can be either a filename 
    or a json string.'''
    if os.path.isfile( jsonToRead ):
        with open( jsonToRead ) as f:
            parsedDict = json.load(f)
    elif type(jsonToRead)==str:
        parsedDict = json.loads(jsonToRead)
    return parsedDict

def SaveStructAsJson( structToParse, filePath='' ):
    '''Writes a (nested) dict to json file. If filePath is empty, will return 
    a json string as a variable. If filePath is a string, it will be treated as
    a save location.'''
    if not filePath:
        jsonString = json.dumps(structToParse)
        return jsonString
    else:
        with open(filePath, 'w') as outfile:
            json.dump(structToParse, outfile)
        return 

def ReadTableFromZip( zipFileName, 
                     tableFilename='featureTable.csv', 
                     metadataFilename='metadata.json', 
                     overwriteExistingFiles = False, 
                     deleteUnzippedFiles = True):
    '''This function loads a pandas table out of a zip file created by
	WriteTableToZip (either the matlab or python version).

	It will create a temporary folder where it will unzip the files in
	order to load the components. This folder and it's contents will be
	deleted after a successful load, though both options can be toggled
	using "overwriteExistingFiles" or "deleteUnzippedFiles"
	'''
    
    # Check inputs
    ## Check types
    assert isinstance(zipFileName, (str, os.PathLike)), "zipFileName must be string, passed type %r" % type(zipFileName)
    assert isinstance(tableFilename, (str, os.PathLike)), "tableFilename must be string, passed type %r" % type(tableFilename)
    assert isinstance(metadataFilename, (str, os.PathLike)), "metadataFilename must be string, passed type %r" % type(metadataFilename)
    assert type(overwriteExistingFiles) is bool, "overwriteExistingFiles must be string, passed type %r" % type(overwriteExistingFiles)
    assert type(deleteUnzippedFiles) is bool, "deleteUnzippedFiles must be string, passed type %r" % type(deleteUnzippedFiles)
    
    ## Check zip location
    assert os.path.isfile( zipFileName ), "Zip file not found at this location: %s" % zipFileName
    zipFileName = os.path.normpath( zipFileName ) #put into standard format
    assert os.path.isfile( zipFileName ), "Standardization of path failed: %s" % zipFileName

    ## Check extension
    zipFileNameNoExtension, fileExtensionZip = os.path.splitext(zipFileName)
    assert fileExtensionZip == '.zip', 'ReadTableFromZip only supports Zip files' 
    
    ## Check parentDir
    parentDir, fileNameZip = os.path.split(zipFileNameNoExtension)
    assert os.path.isdir( parentDir ), 'Failed to find parent directory: %s' % parentDir 

    ## Check for potential overwrites during unpacking
    uniqueFolderName = fileNameZip
    if not overwriteExistingFiles:
        existingFolders = next(os.walk(parentDir))[1]
        folderNameAffix = 1
        while True:
            if uniqueFolderName in existingFolders:
                uniqueFolderName = fileNameZip+'_'+str(folderNameAffix)
                folderNameAffix += 1
            else:
                break
            if folderNameAffix > 100: #something has gone wrong
                raise Exception( 'Too many attempts made to find a unique folder. Stopped at %s' % uniqueFolderName )
    uniqueFolderPath = os.path.join( parentDir, uniqueFolderName )

    # Unzip
    with ZipFile(zipFileName, 'r') as zipObj:
        filesInZip = zipObj.namelist()
        assert tableFilename in filesInZip, 'tableFilename "%s" not found in zip' % tableFilename 
        assert metadataFilename in filesInZip, 'metadataFilename "%s" not found in zip' % metadataFilename 
        zipObj.extract(tableFilename, uniqueFolderPath)
        zipObj.extract(metadataFilename, uniqueFolderPath)
        
    # Load Files
    ## Load Table
    unzippedTablePath = os.path.join( uniqueFolderPath, tableFilename ) 
    featureTable = load_sft( unzippedTablePath )
    
    ## Load metadata
    unzippedMetaPath = os.path.join( uniqueFolderPath, metadataFilename ) 
    UserData = LoadStructFromJson( unzippedMetaPath )
  
    ## Combine
    featureTable.attrs['UserData'] = UserData #Only works with pandas >1.0, and may change
    
    # Delete temporary folder. Safer to delete individual files first.
    if deleteUnzippedFiles:
        os.remove( unzippedTablePath )
        os.remove( unzippedMetaPath )
        os.rmdir( uniqueFolderPath ) #only deletes an empty folder.

    return featureTable

def WriteTableToZip( featureTable, zipFileName, 
                     tableFilename='featureTable.csv', 
                     metadataFilename='metadata.json', 
                     overwriteExistingFiles = False):
    '''This function takes a table and saves a zip that contains:
	A) The feature table (default as csv)
	B) a JSON containing the table.attrs['UserData']

	This is primarily useful as a way to pass tables to into different
	languages.

	The whole path must be provided to the zipFileName. The files are first 
	temporarily created in the parent directory, then packed into a zip,
	then deleted.

	By default, overwrites are protected against by checking the contents
	of the target folder and making the temp folder name unique.
	You can turn this behavior off via "overwriteExistingFiles"
	(useful if you need to re-run the save).
  
  WriteTableToZip( featureTable, zipFileName, 
                     tableFilename='featureTable.csv', 
                     metadataFilename='metadata.json', 
                     overwriteExistingFiles = False)
	'''
  
    # Check inputs
    ## Check types
    assert isinstance(featureTable, pd.DataFrame), "featureTable must be a pandas dataframe, passed type %r" % type(featureTable)
    assert isinstance(zipFileName, (str, os.PathLike)), "zipFileName must be string, passed type %r" % type(zipFileName)
    assert isinstance(tableFilename, (str, os.PathLike)), "tableFilename must be string, passed type %r" % type(tableFilename)
    assert isinstance(metadataFilename, (str, os.PathLike)), "metadataFilename must be string, passed type %r" % type(metadataFilename)
    assert type(overwriteExistingFiles) is bool, "overwriteExistingFiles must be string, passed type %r" % type(overwriteExistingFiles)
    
    if 'UserData' in featureTable.attrs.keys():
        UserData = featureTable.attrs['UserData']
    else:
        UserData = dict()
    
    ## Normalize path
    zipFileName = os.path.normpath( zipFileName ) #put into standard format
    
    ## Check extension of zip
    zipFileNameNoExtension, fileExtensionZip = os.path.splitext(zipFileName)
    assert fileExtensionZip == '.zip', 'ReadTableFromZip only supports Zip files' 
    
    ## Check parentDir
    parentDir, fileNameZip = os.path.split(zipFileNameNoExtension)
    if not parentDir:
        raise Exception( 'Please provide the whole filepath as part of the zipFileName' )
    assert os.path.isdir( parentDir ), 'Failed to find parent directory: %s' % parentDir 
    
    ## Check extensions of other inputs
    fileNameTable, fileExtensionTable = os.path.splitext(tableFilename)
    fileNameJson, fileExtensionJson = os.path.splitext(metadataFilename)
    
    if not fileExtensionTable:
        fileExtensionTable = '.csv'
    else:
        assert fileExtensionTable == '.csv', "Table must be saved as a csv file, but extension %r passed instead" % fileExtensionTable
    
    if not fileExtensionJson:
        fileExtensionJson = '.json'
    else:
        assert fileExtensionJson == '.json', "Table must be saved as a csv file, but extension %r passed instead" % fileExtensionTable
    
    ## Check directory for existing folders
    uniqueFolderName = fileNameZip
    if os.path.isdir( parentDir ):
      if not overwriteExistingFiles:
        existingFolders = next(os.walk(parentDir))[1]
        folderNameAffix = 1
        while True:
            if uniqueFolderName in existingFolders:
                uniqueFolderName = fileNameZip+'_'+str(folderNameAffix)
                folderNameAffix += 1
            else:
                break
            if folderNameAffix > 100: #something has gone wrong
                raise Exception( 'Too many attempts made to find a unique folder. Stopped at %s' % uniqueFolderName )
    else:
      os.mkdir( parentDir )

    uniqueFolderPath = os.path.join( parentDir, uniqueFolderName )
    
    # Save Files
    if not os.path.isdir( uniqueFolderPath ):
        os.mkdir( uniqueFolderPath )
    
    ## Save Table
    fullTablePath = os.path.join( uniqueFolderPath, fileNameTable+fileExtensionTable )
    featureTable.to_csv( fullTablePath, index = False )
    
    ## Save Metadata
    fullJsonPath = os.path.join( uniqueFolderPath, fileNameJson+fileExtensionJson )
    SaveStructAsJson( UserData, fullJsonPath )
    
    # Zip
    fileList = os.listdir(uniqueFolderPath)
    assert fileNameTable+fileExtensionTable in fileList, 'featureTable failed to save'
    assert fileNameJson+fileExtensionJson in fileList, 'metadata.json failed to save'
    with ZipFile(zipFileName, 'w', ZIP_DEFLATED) as zipObj:
        zipObj.write( fullTablePath, arcname=fileNameTable+fileExtensionTable  )
        zipObj.write( fullJsonPath, arcname=fileNameJson+fileExtensionJson  )
        
    # Delete temporary files. Safer to delete individual files first.
    os.remove( fullTablePath )
    os.remove( fullJsonPath )
    os.rmdir( uniqueFolderPath ) #only deletes an empty folder.
    
    return