# -*- coding: utf-8 -*-
"""
A function for fixing tabular data sets affected by the epoch order bug. It is 
intended to be free-standing, so while it is part of the QSAAP library, it does
not import any other QSAAP dependencies and is runnable using only the lightenv.
example: 
    from importlib.machinery import SourceFileLoader
    fixOrder = SourceFileLoader("fixOrder","~/MATLAB/Analysis/Python Functions/AdvAnalytics_pypack/qstate_ml/misc/fixEpochOrder.py").load_module()
    fixOrder.fixEpochOrder( itemToFix )

It can also be run from the command line. When running from command line, the first
argument is the file to fix, the second argument is the destination to save a fixed
file, and subsequent arguments are passed as --kwarg=value (e.g. --protocol=fenrir).
example: python fixEpochOrder.py dataToFix.zip fixedData.zip --preserveOrder=True
"""

import itertools
import json
import pathlib
import re
import sys
import warnings

import numpy as np
import pandas as pd

# This is the canonical location of the Analysis repository, which contains our database interface module
qsmysql_path = pathlib.Path.home() / 'Documents' / 'MATLAB' / 'Analysis' / 'Python Functions' / 'databases' / 'qsmysql.py'
databaseAvailable = False
if qsmysql_path.exists() and qsmysql_path.is_file():
    from importlib.machinery import SourceFileLoader
    qsmysql = SourceFileLoader('qsmysql', str(qsmysql_path)).load_module()
    databaseAvailable = True


def fixEpochOrder(itemToFix, 
                  affectedExperimentOverride:bool = False, 
                  needsFixingOverride:bool = False,
                  protocol = None,
                  preserveOrder:bool = False
                  ):
    '''
    Given a data frame or a list of column names, return a corrected object.
    
    This function fixes data affected by the epoch order bug, where previous versions of our
    analysis pipeline sorted step epochs by stimulus power and comb epochs by 
    stimulus frequency. Given a data frame, this will ensure that the resulting
    object is in stimulus order. Only some protocols are affected (ones where 
    the steps are not in increasing order of stimulus power, or ones where the 
    combs are not in order of slow to fast). It is highly recommended that data 
    is left in its original (non-fixed) state, and subsequent python analysis 
    scripts run this fix on affected data during runtime. Alternatively, one can
    save a copy of the data with a name indicating that the epoch orders have
    been fixed (e.g. "_fixedEpochOrders"). Data sets created after the rollout
    of the database-side fix in FEBRUARY 2022 will not be affected. Both source
    feature tables and aggregated tables are supported, though we recommend that
    valuable metadata columns (e.g. ImagingStart, ExperimentID, stimulusPower)
    be maintained through the aggregation step (as with AggregateSources).
    
    See SD-4447 for more info.
    
    We cannot gaurantee an accurate fix on datasets that combine data from several
    different blue stimulus protocols. In such data sets, column names are not
    interpretable in the same way for all data rows. It is strongly recommended 
    that such data sets be broken into their constituent protocols, fixed separately,
    then re-concatenated.
    
    In order to try to operate on inputs safely, this function will enact several
    stages of decision-making:
        1) Infer the protocol. It will attempt to find the protocol in a "fullProtocolName"
        column or in the table metadata. Then, it will try to look up that information
        in a table of common protocols at Q-State. If a protocol is not recognized,
        you may need to manually declare the protocol using the protocol argument.
        2) Determine whether the experiment was initially affected. Only certain
        protocols in dates prior to the database-side fix are affected. It will
        check for an ImagingStart field in the table, determine whether the protocol
        is one recognized as potentially affected, and/or query the database for
        ground-truth information about affected experiments (if ExperimentID is
        available). If it is unable to make a concrete determination on its own,
        you may need to manually declare whether the experiment was affected using
        the affectedExperimentOverride=True flag.
        3) Determine whether the data set is currently inccorect. This tries to 
        protect against cases where the data set of an affected experiment has
        already been fixed. It will check the metadata for a flag set by this function
        whenever it fixes a data frame (though this is only preserved using the 
        ZipTable format), and/or compares the expected values of stimulusPower,
        or combFrequency. If it is unable to make a concrete 
        determination on its own, you may need to manually declare whether the 
        data set is currently incorrect using the needsFixingOverride=True flag.
        4) Identify incorrect values. This uses a lookup table to see what columns
        might need to change names. A recognized protocol is required. 
        5) Execute the fix and return the fixed object. 
        6) Verify that the fixed object looks right. NATE TODO.

    Args: 
        itemToFix : list or pandas data frame.
            If a data frame is passed, affected column titles will be replaced with
            fixed column names, and a data frame is returned. If a list of column titles
            is passed along with a protocol and a needsFixingOverride=True flag, 
            items of the list will be replaced with corrected versions. Data frames are 
            safer to correct, and more likely to resolve a choice without manual 
            direction. Loading a data file using ReadTableFromZip is recommended to 
            preserve metadata.
        affectedExperimentOverride : bool, optional
            Manually assert whether or not the experiment was originally affected
            by the epoch order bug. Affected experiments used protocols with steps
            not in order of increasing stimulus power or with combs not in order
            of increasing frequency, collected before the database-side fix was 
            rolled out. The default is False.
        needsFixingOverride : bool, optional
            Manually assert whether or not the itemToFix is currently incorrect.
            If stimulusPower etc fields are not available, you may be able to see
            out-of-order patterns in OptoViz, or may know from the file creation
            history whether the data set needs fixing. This field is required
            when fixing lists. The default is False.
        protocol : None or string, optional
            The name of the protocol used to collect the experimental data. Not
            case sensitive. Some shorthand names ("fenrir", "pain") are supported.
            This field is required when fixing lists. The default is None.
        preserveOrder : bool, optional.
            Try to put corrected columns back into their original intended location.
            For example, if "SC_4_frequency" was mislabeled "SC_8_frequency", the
            fixer function will rename "SC_8..." to "SC_4...". Then, if preserveOrder
            is true, the now-correct "SC_4_frequency" column will be moved back to
            where the old (incorrect) "SC_4_frequency" used to be. This is similar 
            to moving the data into the columns with the correct names (so that
            the column order is preserved as the table is fixed), but it works 
            on partially-complete data sets (e.g. with missing columns). Not
            compatible with list objects to fix (must be data table).
            The default is False.

    Returns:
        A fixed object.
    
    Example:
        df = fixEpochOrder( df ) #fix a data table
        xCols = fixEpochOrer( df, needsFixingOverride = True, protocol='Fenrir' ) #fix a list
    '''
    
    #%% Constants
    dateOfFixRollout = '2022/4/9'

    #%% Input checks
        
    ## Check whether itemToFix is list or data table
    if isinstance( itemToFix, pd.DataFrame ):
        itemIsDataFrame = True
    elif isinstance( itemToFix, list ):
        itemIsDataFrame = False
        itemToFix = np.array(itemToFix)
    else:
        raise TypeError("itemToFix must be a list of variable names or a pandas data frame.")
    
    # Rule out conflicting instructions.
    if preserveOrder and (itemIsDataFrame==False):
        raise TypeError("Order cannot be preserved for lists (else you'd just get the original list back). Set order=False to submit a list, or submit a data frame instead.")

    ## If table, check whether metdata available
    if itemIsDataFrame:
        if 'UserData' in itemToFix.attrs:
            metadataAvailable = True
        else:
            metadataAvailable = False
    else:
        metadataAvailable = False
    
    ## If metadata available, check existing fix in metadata (if table)
    if metadataAvailable:
        if 'epochOrderFixed' in itemToFix.attrs['UserData'].keys():
            if itemToFix.attrs['UserData']['epochOrderFixed'] == True:
                print('Table has already been fixed (as per metadata flag).')
                return itemToFix
    
    ## If table, check whether ExperimentId is available
    if itemIsDataFrame:
        expIdsAvailable = False
        if 'ExperimentID' in itemToFix.columns:
            if pd.api.types.is_numeric_dtype(itemToFix.ExperimentID):
                # data is probably not aggregated above the experimentID level
                experimentIDs = itemToFix.ExperimentID.unique()
                expIdsAvailable = True
            elif pd.api.types.is_string_dtype(itemToFix.ExperimentID):
                # data is probably a json string because it is aggregated.
                try:
                    # parse the json string in each row, separate the members of 
                    # each json array, convert them to numeric type, flatten the
                    # list across all rows, then take the unique values from that
                    # list.
                    experimentIDs = pd.unique( [int(element) for list_ in itemToFix.ExperimentID.apply(lambda x: json.loads(x)[0]) for element in list_] )
                    expIdsAvailable = True
                except:
                    warnings.warn('Warning: ExperimentID is a column of strings but does not appear to be json-parseable.')
                    expIdsAvailable = False
    
    ## If table, check whether protocol is accessible. If so, initialize a 
    ## protocolLookupTable with that protocol, and save the canonical name in 
    ## "identifiedProtocol" variable.
    # breakpoint()
    identifiedProtocol = None
    protocolNeeded = True
    if protocol is not None:
        # User passsed a protocol
        protocolLookupTable = ProtocolLookupTable()
        protocolLookupTable.applyProtocol(protocol)
        identifiedProtocol = protocolLookupTable.protocol
        protocolNeeded = False
        
    elif itemIsDataFrame:
        protocolIdx = 0
        while protocolNeeded:
            protocolLookupTable = ProtocolLookupTable()
                    
            if protocolIdx==0:
                # Check whether available in the table
                protocolIdx += 1
                if 'fullProtocolName' in itemToFix.columns:
                    # take the most common protocol name in the column.
                    protocolLookupTable.applyProtocol( itemToFix.fullProtocolName.mode().values[0] )
                    if protocolLookupTable.protocolRecognized():
                        identifiedProtocol = protocolLookupTable.protocol
                        protocolNeeded = False
                    else:
                        warnings.warn( "Warning: protocol '{protocol}' found in fullProtocolName column, but not recognized by our lookup table.".format( \
                            protocol=itemToFix.fullProtocolName.mode().values[0] ) )
                
            elif protocolIdx==1:
                # check table metadata
                protocolIdx += 1
                if metadataAvailable:
                    # Run query in a way that supports BuildComprehensiveSft-style
                    # metadata.
                    keys = pd.Series( itemToFix.attrs['UserData'].keys() )
                    dictKeyBool = [isinstance(itemToFix.attrs['UserData'][key], dict) for key in keys]
                    for key in keys[dictKeyBool]:
                        if 'protocolNames' in itemToFix.attrs['UserData'][key].keys():
                            protocolLookupTable.applyProtocol( itemToFix.attrs['UserData'][key]['protocolNames'][0] )
                            if protocolLookupTable.protocolRecognized():
                                identifiedProtocol = protocolLookupTable.protocol
                                protocolNeeded = False
                                break
                            else:
                                warnings.warn( "Warning: protocol '{protocol}' found in metadata, but not recognized by our lookup table.".format( \
                                    protocol=itemToFix.attrs['UserData'][key]['protocolNames'][0] ) )
                                    
            elif protocolIdx==2:
                # TODO: check database if able
                protocolIdx += 1
            
            else:
                break
                
    if protocolNeeded:
        warnings.warn( "Warning: unable to identify protocol." )
    
    #%% Affected Experiment Evaluation
    # Determine whether this data set is from an affected experiment, setting
    # an "affectedExperiment" flag.
    ## Priority:
        # affectedExperimentOverride == True
        # ImagingTime > database rollout date (table only)
        # protocol matches lookup table
        # query a tag in the database for all rows (table only)
        # error and request manual assertion with affectedExperimentOverride
    # breakpoint()
    priorityIdx = 0
    experimentStatusNeeded=True
    while experimentStatusNeeded:
        if priorityIdx==0:
            # Manual Override
            priorityIdx += 1
            if affectedExperimentOverride:
                affectedExperiment = True
                experimentStatusNeeded = False
                
        elif priorityIdx==1:
            # ImagingTime > database rollout date (table only)
            priorityIdx += 1
            if itemIsDataFrame and ('ImagingStart' in itemToFix.columns):
                try:
                    if (pd.to_datetime(itemToFix.ImagingStart).min() > pd.to_datetime(dateOfFixRollout)) and \
                    (pd.to_datetime(itemToFix.ImagingStart).max() > pd.to_datetime(dateOfFixRollout)):
                        affectedExperiment = False
                        experimentStatusNeeded = False
                except ValueError:
                    # not parseable as datetime, continue to next priority 
                    pass
                
        elif priorityIdx==2:
            # protocol matches lookup table
            priorityIdx += 1
            if identifiedProtocol is not None:
                if protocolLookupTable.protocolRecognized():
                    #protocol is recognized.
                    affectedExperiment = protocolLookupTable.protocolAffected()
                    experimentStatusNeeded = False
        
        elif priorityIdx==3:
            # query a tag in the database for all rows (table only)
            # breakpoint()
            priorityIdx += 1
            if itemIsDataFrame and expIdsAvailable and databaseAvailable:
                q = qsmysql.get_qsmysql(schema='optodb', instance='prod')
                expIDstring = ','.join([str(x) for x in experimentIDs])
                # TODO: Okay this works very quickly even if you give it ~1,700
                #       experiment IDs... as long as an early one is bad. What's the 
                #       performance if only a later experiment ID is bad? Also, 
                #       Are there limits on the number of elements you can put in
                #       an 'in' clause?
                queryString = f"""SELECT x.EXPERIMENT_ID
                                    FROM epoch_fixed_ids efi
                                    JOIN epoch e ON e.EPOCH_ID = efi.epoch_id
                                    JOIN subprotocol sp ON sp.SUBPROTOCOL_ID = e.SUBPROTOCOL_ID
                                    JOIN experiment x ON x.PROTOCOL_ID = sp.PROTOCOL_ID
                                    WHERE x.EXPERIMENT_ID in ({expIDstring})
                                    LIMIT 1"""
                result = q.query(queryString)
                if len(result) == 0:
                    affectedExperiment = False
                else:
                    affectedExperiment = True
                experimentStatusNeeded = False
                        
        else:
            # error and request manual assertion with affectedExperimentOverride
            raise NotImplementedError("Unable to determine whether this is a affected experiment. Please manually confirm that it is affected, and pass affectedExperimentOverride=True if so.")
    
    if affectedExperiment==False:
        print('Experiment is not affected by the epoch order bug.')
        if 'UserData' in itemToFix.attrs.keys():
            itemToFix.attrs['UserData']['epochOrderFixed'] = True
        else: 
            itemToFix.attrs['UserData'] = {'epochOrderFixed': True}
        return itemToFix
        
    
    #%% Affected Data Set Evalaution 
    # Determine whether this data set is presently out of order, setting
    # a "needsFixing" flag.
    ## Priority:
        # needsFixingOverride == True
        # check order of comb_frequency or SC_stimulusPower if protocol is known
        # if comb_frequency or SC_stimulusPower is available but protocol not known, error and ask for protocol
        # error and request manual assertion with needsFixingOverride
    # breakpoint()
    needsFixing = checkProtocolColumnsToSeeIfFixNeeded(
        itemToFix, protocolLookupTable, needsFixingOverride, identifiedProtocol)
    if needsFixing==False:
        print('Data set is already correct.\n')
        if 'UserData' in itemToFix.attrs.keys():
            itemToFix.attrs['UserData']['epochOrderFixed'] = True
        else: 
            itemToFix.attrs['UserData'] = {'epochOrderFixed': True}
        return itemToFix
    
    #%% Find and map affected Values in data set 
    # Identify values (column names) to change, and set their target.
    ## Method: find affected epoch types. For each epoch type, populate array of 
    ## affected measurements for that epoch type, with a corresponding array 
    ## of the desired value.
    
    # Early exits have now all passed. Fail if no protocol is available.
    # breakpoint()
    if identifiedProtocol is None:
        raise Exception(('Data set is affected by the epoch order bug and requires fixing, '
                         'but protocol is not known. Please manually specify the protocol using the '
                         '"protocol" argument.'))
    
    # Populate candidate list of possibly affected columns.
    affectedColCandidates, fixedColCandidates = protocolLookupTable.generateColumnNameArrays()
    
    # Filter out anything not in the itemToFix
    if itemIsDataFrame:
        sourceCols = itemToFix.columns.values
    else:
        sourceCols = itemToFix
    inItemMask = np.array([candidate in sourceCols for candidate in affectedColCandidates])
    affectedCols = affectedColCandidates[inItemMask]
    fixedCols = fixedColCandidates[inItemMask]
    
    # Ensure that mapping looks accurate.
    epochMapping = protocolLookupTable.mapOriginalToFixed()
    for idx in range(0,len(affectedCols)):
        # metrics match
        assert affectedCols[idx].split('_')[-1] == fixedCols[idx].split('_')[-1], 'Metrics mapping failed. Please contact software team.'
        # epoch fix match
        assert epochMapping[affectedCols[idx].split('_')[0] + '_' + affectedCols[idx].split('_')[1]] == \
            fixedCols[idx].split('_')[0] + '_' + fixedCols[idx].split('_')[1], 'Epoch mapping failed. Please contact software team.'
        
        
    #%% Execute correction
    # Execute the correction
    targetCols = sourceCols.copy()
    sourceColIdx = np.array(range(0,len(sourceCols)))
    for colIdx, col in enumerate(affectedCols):
        # Set fixed name
        targetPositionAffected = np.where(sourceCols==col)[0]
        targetCols[targetPositionAffected] = fixedCols[colIdx]
        
        # Track current location of target if able
        if fixedCols[colIdx] in sourceCols:
            targetPositionExisting = np.where(sourceCols==fixedCols[colIdx])[0]
            sourceColIdx[targetPositionExisting] = targetPositionAffected
    
    # Apply fix
    if itemIsDataFrame:
        itemToFix.columns = targetCols
    else:
        itemToFix = list(targetCols)
    
    # Preserve sort?
    if preserveOrder: #data tables only
        itemToFix = itemToFix[targetCols[sourceColIdx]]
        
    if itemIsDataFrame:
        if 'UserData' in itemToFix.attrs.keys():
            itemToFix.attrs['UserData']['epochOrderFixed'] = True
        else: 
            itemToFix.attrs['UserData'] = {'epochOrderFixed': True}
    return itemToFix

def checkProtocolColumnsToSeeIfFixNeeded(
    itemToFix, protocolLookupTable, needsFixingOverride=False, identifiedProtocol=None) -> bool:
    priorityIdx = 0
    dataStatusNeeded=True
    while dataStatusNeeded:
        if priorityIdx==0:
            # Manual Override
            priorityIdx += 1
            if needsFixingOverride:
                needsFixing = True
                dataStatusNeeded = False
                continue
        
        if priorityIdx==1:
            # Check order of SC_stimulusPower or comb_frequency
            # breakpoint()
            priorityIdx += 1
            if isinstance( itemToFix, pd.DataFrame ):
                evidenceOfCorrect = False
                dictAvailable = False
                if identifiedProtocol is not None:
                    try:
                        fixedValuesDict = protocolLookupTable.mapFixedValuesLookup()
                        dictAvailable = True
                    except KeyError:
                        # protocol is not recognized.
                        print('placeholder')
                
                wantedColPatterns = ["^SC_\d+_stimulusPower$", "^Comb_\d+_frequency$"]
                if dictAvailable:
                    # We do two passes through this loop - first to check for 
                    # situations like the Loki protocol, where fullProtocolName
                    # matches one of our fenrir types, but the protocol has extra
                    # columns that we're not set up to fix - second to complete
                    # the rest of the checks. This is necessary because the second
                    # loop exits as soon as it finds evidence of problems, but we
                    # need a more exhaustive check for the first part
                    for colPattern in wantedColPatterns:
                        # require that all reference columns be present in order to run test
                        colPatternRegex = re.compile(colPattern)
                        foundColsData = list( filter( colPatternRegex.search, itemToFix.columns ) )
                        if len(foundColsData) == 0:
                            continue
                        foundColsReference = list( filter( colPatternRegex.search, fixedValuesDict.keys() ) )
                        if not all( [col in foundColsData for col in foundColsReference] ):
                            continue
                        if not all( [col in foundColsReference for col in foundColsData] ):
                            raise RuntimeError("itemToFix contains columns that shouldn't be in protocol")

                    for colPattern in wantedColPatterns:
                        # require that all reference columns be present in order to run test
                        colPatternRegex = re.compile(colPattern)
                        foundColsData = list( filter( colPatternRegex.search, itemToFix.columns ) )
                        if len(foundColsData) == 0:
                            continue
                        foundColsReference = list( filter( colPatternRegex.search, fixedValuesDict.keys() ) )
                        if not all( [col in foundColsData for col in foundColsReference] ):
                            continue
                        if not all( [col in foundColsReference for col in foundColsData] ):
                            raise RuntimeError("itemToFix contains columns that shouldn't be in protocol")
                            
                        fixedValuesData = itemToFix[foundColsData].mode().round(3).values.ravel()
                        fixedValuesReference = np.array( [fixedValuesDict[col] for col in foundColsData] )
                        maxPercentDifferent = np.abs( np.divide( (fixedValuesData - fixedValuesReference), fixedValuesReference, where=fixedValuesReference!=0 ), 
                            out=np.zeros_like(fixedValuesReference) ).max()
                        if maxPercentDifferent > 0.01:
                            print('Needs Fixing')
                            # Doesn't match expectations, needs fixing.
                            needsFixing = True
                            evidenceOfCorrect = False
                            dataStatusNeeded = False
                            break
                        else:
                            # This one checks out, but there are still more to check.
                            evidenceOfCorrect = True
                else:
                    wantedColumnsFound = False
                    for colPattern in wantedColPatterns:
                        colPatternRegex = re.compile(colPattern)
                        foundColsData = list( filter( colPatternRegex.search, itemToFix.columns ) )
                        if len(foundColsData) > 0:
                            wantedColumnsFound = True
                            break
                            
                if evidenceOfCorrect:
                    # found at least one method of verifying correctness, and no violations
                    needsFixing = False
                    dataStatusNeeded = False
                elif dictAvailable==False:
                    if wantedColumnsFound:
                        raise RuntimeError('Found columns that may allow us to correct data, but could not find protocol. Please specify with the protocol argument.')
            
        else:
            raise NotImplementedError("Unable to determine if this is an affected data set. Please manually confirm that it needs fixing, and pass needsFixingOverride=True if so.")

    return needsFixing

#%% Helper class for lookup tables.
class ProtocolLookupTable:
    '''A storage class to return information about relevant protocols.'''
    def __init__(self):
        self.protocol = None
        self._recognizedProtocol = False
        self._protocolAffected = None
    
    def applyProtocol(self, protocol):
        # # Fenrir
        # breakpoint()
        if protocol in \
            ['DFP_FENRIR_OD08_6short2long_LCR_red7_FF1']:
            self.protocol = 'fenrir_FF1'
            self._recognizedProtocol = True
            self._protocolAffected = True
        elif protocol in \
            ['DFP_FENRIR_OD08_6short2long_LCR_red7_FF1_v2']:
            self.protocol = 'fenrir_FF1_v2'
            self._recognizedProtocol = True
            self._protocolAffected = True
        # 'Fenrir' and 'fenrir' entries below make this the 'standard' fenrir protocol.
        # Put another way, users can request 'fenrir' abstractly by name without knowing
        # the exact name of their protocol, and we'll assume they mean the most commonly
        # used and affected variant
        elif protocol in \
            ['Fenrir',
             'fenrir',
             'DFP_FENRIR_OD08_6short2long_LCR_red7',
             'DFP_FENRIR_OD08_6short2long_LCR_red8',
             'DFP_FENRIR_OD08_6short2long_LCR_red9.5',
             'fenrir protocol 8.5V',
             'fenrir protocol 9.5V',
             'FENRIR PROTOCOL 5.5V',
             'fenrir protocol 6.5V',
             'FENRIR PROTOCOL 6.5V',
             'fenrir protocol 7.5V',
             'FENRIR PROTOCOL 7.5V',
             'FENRIR PROTOCOL 7V',
             'extended spontaneous fenrir protocol 6.5V',
             'extended spontaneous fenrir protocol 7.5V',
             'extended spontaneous fenrir protocol 8.5V',
             'extended spontaneous fenrir protocol 9.5V',
             'Fenrir Protocol 12sec Spont 4V',
             'Fenrir Protocol 12sec Spont 5V',
             'Fenrir Protocol 12sec Spont 6V',
             'Fenrir Protocol 12sec Spont 7V']:
            self.protocol = 'fenrir'
            self._recognizedProtocol = True
            self._protocolAffected = True
        elif protocol in \
            ['fenrir protocol 9.5V OD 0',
             'Fenrir_withSupplementals_EIB']:
            self.protocol = 'fenrir_OD_0'
            self._recognizedProtocol = True
            self._protocolAffected = True
        elif protocol in \
            ['fenrir protocol 9.5V OD 0.3v']:
            self.protocol = 'fenrir_OD_0.3'
            self._recognizedProtocol = True
            self._protocolAffected = True

        # # Pain
        # 'Pain' and 'pain' entries here make this the 'standard' pain protocol.
        # Put another way, users can request 'pain' abstractly by name without knowing
        # the exact name of their protocol, and we'll assume they mean the most commonly
        # used and affected variant
        elif protocol in \
            ['Pain',
             'pain',
             'Streamline_Red7_wSuppl', # 120, 90
             'Streamlinedprotocol', # 120, 90
             'Streamlinedprotocol (1)', # 120, 90
             'Streamlinedprotocol_red4', # 120, 90
             'Streamlinedprotocol_red5', # 120, 90
             'Streamlinedprotocol_red6', # 120, 90
             'Streamlinedprotocol_red7', # 120, 90
             'Streamlinedprotocol_red8', # 120, 90
             'Streamlinedprotocol_red9', # 120, 90
             'Streamlinedprotocol_wRFPSuppl', # 120, 90
             'Streamlinedprotocol_wSuppl_RFP', # 120, 90
             'QoA protocol 7.5V',  # 120, 90
             'QOA Protocol 7.5V',
             'QoA protocol 8.5V',  # 120, 90
             'QOA Protocol 8.5V']: 
            self.protocol = 'pain_120'
            self._recognizedProtocol = True
            self._protocolAffected = True
        elif protocol in \
            ['GNT_005_StreamlineProtocol_3p5RedPower_GMattek', # 500, 350
             'Streamlinedprotocol_red7_supple', # 500, 350 (check, approx)
             'Streamlinedprotocol_redPower7']: # 500, 350
            self.protocol = 'pain_352'
            self._recognizedProtocol = True
            self._protocolAffected = True
        elif protocol in \
            ['Streamlinedprotocol_FF1_BeRST', # 120, 300
             'Streamlinedprotocol_FF3']: # 120, 300
            self.protocol = 'pain_300'
            self._recognizedProtocol = True
            self._protocolAffected = True
        elif protocol in \
            ['Streamlinedprotocol_red7_QSN']: # 100, 88
            self.protocol = 'pain_100'
            self._recognizedProtocol = True
            self._protocolAffected = True
        elif protocol in \
            ['StreamlinedProtocol_Red7']: # 110, 88
            # Note that this protocol name is different from one above
            # only by casing - StreamlinedProtocol_Red7 vs Streamlinedprotocol_red7
            # MySQL is not always sensitive to that difference
            self.protocol = 'pain_110'
            self._recognizedProtocol = True
            self._protocolAffected = True
        elif protocol in \
            ['Streamlinedprotocol_w4Combs_wRFPSuppl',
             'StreamlinedprotocolwithComb,'
             'Autofocus-protocol-3V',
             'Esteve_DRG_ACUTE',
             'Esteve_DRG_ACUTE_v2',
             'FOCUS TEST PROTOCOL',
             'FOCUS TEST PROTOCOL 7-20',
             'Vertex_ACUTE_v2']:
            self.protocol = 'misc'
            self._recognizedProtocol = False
            self._protocolAffected = True
        else:
            self._recognizedProtocol = False
            self._protocolAffected = False
    
    def protocolAffected(self):
        'Access to _protocolAffected attribute requires applyProtocol() to have been run first.'
        assert self.protocol is not None, 'Must applyProtocol() before calling this method.'
        return self._protocolAffected
    
    def protocolRecognized(self):
        'Access to _recognizedProtocol attribute requires applyProtocol() to have been run first.'
        assert self.protocol is not None, 'Must applyProtocol() before calling this method.'
        return self._recognizedProtocol
    
    def mapOriginalToFixed(self):
        'Construct a dictionary of mappings that return a fixed value given an \
        affected key. Only affected epochs have keys.'
        if self.protocolAffected():
            epochMapping = dict()
            if self.protocol in ('fenrir', 'fenrir_FF1', 'fenrir_FF1_v2',
                                 'fenrir_OD_0.3', 'fenrir_OD_0'):
                epochMapping['SC_4'] = 'SC_8'
                epochMapping['SC_5'] = 'SC_4'
                epochMapping['SC_6'] = 'SC_5'
                epochMapping['SC_7'] = 'SC_6'
                epochMapping['SC_8'] = 'SC_9'
                epochMapping['SC_9'] = 'SC_7'
                epochMapping['Comb_1'] = 'Comb_3'
                epochMapping['Comb_3'] = 'Comb_1'
            elif self.protocol in ('pain_120', 'pain_110', 'pain_100', 
                                   'pain_300', 'pain_352'):
                epochMapping['SC_2'] = 'SC_4'
                epochMapping['SC_3'] = 'SC_5'
                epochMapping['SC_4'] = 'SC_6'
                epochMapping['SC_5'] = 'SC_2'
                epochMapping['SC_6'] = 'SC_7'
                epochMapping['SC_7'] = 'SC_8'
                epochMapping['SC_8'] = 'SC_9'
                epochMapping['SC_9'] = 'SC_10'
                epochMapping['SC_10'] = 'SC_3'
            elif self.protocol=='misc':
                raise ValueError('Your protocol is listed as affected, but it was rare/old enough that we did not construct the instructions to fix the table - talk to someone in analytics so we can define a fix for this data set.')
        elif self.protocolRecognized() and (self.protocolAffected()==False):
            print('No changes required.\n')
        else:
            raise ValueError('Protocol not recognized.')
        
        return epochMapping
    
    def generateColumnNameArrays(self, extraMetrics=None):
        'Construct an array of all possible affected column names, and a corresponding\
        array of target names for those columns. Returns affectedCols, fixedCols'
        standardMetrics = ['averageIsi', 'firstInstantaneousFrequency', 'lastSpikeTime', 
                        'firstSpikeTime', 'frequency', 'numSpikes', 'phasicSpiking',
                        'protocolSequenceIndex', 'spikeFrequencyAdaptation', 'stimulusPower', 
                        'stimulusDuration', 'stimulusVoltage', 'rundown', 'spikeFraction',
                        'frequency_propZero', 'frequency_spikingSources', 'numSpikes_propZero',
                        'numSpikes_spikingSources', 'numStim', 'propSingleSpiker', 
                        'realIsi', 'spikeFrequencyAdaptation_bulk', 'spikeFrequencyAdaptation_propMinusOne',
                        'spikeFrequencyAdaptation_propOne']
        if extraMetrics is not None:
            if isinstance(extraMetrics, str):
                standardMetrics.append(extraMetrics)
            elif isinstance(extraMetrics, list):
                standardMetrics = standardMetrics + extraMetrics
            else:
                raise TypeError('extraMetrics must be a string or a list of strings.')
        standardMetrics = np.unique(standardMetrics)
        epochMapping = self.mapOriginalToFixed()
        affectedEpochs = list(epochMapping.keys())
        fixedEpochs = [epochMapping[key] for key in affectedEpochs]
        affectedColConstructor = list( itertools.product(affectedEpochs, standardMetrics) )
        fixedColConstructor = list( itertools.product(fixedEpochs, standardMetrics) )
        affectedCols = [item[0]+'_'+item[1] for item in affectedColConstructor]
        fixedCols = [item[0]+'_'+item[1] for item in fixedColConstructor]
        return np.array(affectedCols), np.array(fixedCols)
        
    
    def mapFixedValuesLookup(self):
        'Construct a dictionary of mappings that return the expected value given\
        a column name (e.g. stimulusPower, comb frequency). Values\
        are rounded to the thousdanths place. This includes unaffected cols, so\
        a user can ensure that they correctly have not changed.'
        if self.protocolAffected():
            fixedValuesDict = dict()
            if self.protocol=='fenrir':
                fixedValuesDict['SC_1_stimulusPower'] = 0.
                fixedValuesDict['SC_2_stimulusPower'] = 1.426
                fixedValuesDict['SC_3_stimulusPower'] = 2.853
                fixedValuesDict['SC_4_stimulusPower'] = 5.864
                fixedValuesDict['SC_5_stimulusPower'] = 12.045
                fixedValuesDict['SC_6_stimulusPower'] = 24.883
                fixedValuesDict['SC_7_stimulusPower'] = 79.244
                fixedValuesDict['SC_8_stimulusPower'] = 3.011
                fixedValuesDict['SC_9_stimulusPower'] = 30.113
                fixedValuesDict['Ramp_1_stimulusPower'] = 80.
                fixedValuesDict['Comb_1_frequency'] = 60.
                fixedValuesDict['Comb_2_frequency'] = 40.
                fixedValuesDict['Comb_3_frequency'] = 27.
            elif self.protocol in ('fenrir_FF1', 'fenrir_FF1_v2'):
                fixedValuesDict['SC_1_stimulusPower'] = 0.
                fixedValuesDict['SC_2_stimulusPower'] = 1.426
                fixedValuesDict['SC_3_stimulusPower'] = 2.853
                fixedValuesDict['SC_4_stimulusPower'] = 5.864
                fixedValuesDict['SC_5_stimulusPower'] = 12.045
                fixedValuesDict['SC_6_stimulusPower'] = 24.883
                fixedValuesDict['SC_7_stimulusPower'] = 79.244
                fixedValuesDict['SC_8_stimulusPower'] = 3.011
                fixedValuesDict['SC_9_stimulusPower'] = 30.113
                if self.protocol == 'fenrir_FF1':
                    fixedValuesDict['Ramp_1_stimulusPower'] = 79.
                elif self.protocol == 'fenrir_FF1_v2':
                    fixedValuesDict['Ramp_1_stimulusPower'] = 79.7
                fixedValuesDict['Comb_1_frequency'] = 60.
                fixedValuesDict['Comb_2_frequency'] = 40.
                fixedValuesDict['Comb_3_frequency'] = 27.
            elif self.protocol=='fenrir_OD_0':
                fixedValuesDict['SC_1_stimulusPower'] = 0.
                fixedValuesDict['SC_2_stimulusPower'] = 9.
                fixedValuesDict['SC_3_stimulusPower'] = 18.
                fixedValuesDict['SC_4_stimulusPower'] = 37.
                fixedValuesDict['SC_5_stimulusPower'] = 76.
                fixedValuesDict['SC_6_stimulusPower'] = 157.
                fixedValuesDict['SC_7_stimulusPower'] = 500.
                fixedValuesDict['SC_8_stimulusPower'] = 19.
                fixedValuesDict['SC_9_stimulusPower'] = 190.
                fixedValuesDict['Ramp_1_stimulusPower'] = 504.766
                fixedValuesDict['Comb_1_frequency'] = 60.
                fixedValuesDict['Comb_2_frequency'] = 40.
                fixedValuesDict['Comb_3_frequency'] = 27.
            elif self.protocol=='fenrir_OD_0.3':
                fixedValuesDict['SC_1_stimulusPower'] = 0.
                fixedValuesDict['SC_2_stimulusPower'] = 4.511
                fixedValuesDict['SC_3_stimulusPower'] = 9.02
                fixedValuesDict['SC_4_stimulusPower'] = 18.544
                fixedValuesDict['SC_5_stimulusPower'] = 38.091
                fixedValuesDict['SC_6_stimulusPower'] = 78.686
                fixedValuesDict['SC_7_stimulusPower'] = 250.594
                fixedValuesDict['SC_8_stimulusPower'] = 9.522
                fixedValuesDict['SC_9_stimulusPower'] = 95.226
                fixedValuesDict['Ramp_1_stimulusPower'] = 252.982
                fixedValuesDict['Comb_1_frequency'] = 60.
                fixedValuesDict['Comb_2_frequency'] = 40.
                fixedValuesDict['Comb_3_frequency'] = 27.
            elif self.protocol in ('pain_100', 'pain_110', 'pain_120'):
                fixedValuesDict['SC_1_stimulusPower'] = 0.
                fixedValuesDict['SC_2_stimulusPower'] = 11.303
                fixedValuesDict['SC_3_stimulusPower'] = 58.276
                fixedValuesDict['SC_4_stimulusPower'] = 2.452
                fixedValuesDict['SC_5_stimulusPower'] = 5.526
                fixedValuesDict['SC_6_stimulusPower'] = 9.475
                fixedValuesDict['SC_7_stimulusPower'] = 14.740
                fixedValuesDict['SC_8_stimulusPower'] = 22.105
                fixedValuesDict['SC_9_stimulusPower'] = 33.157
                fixedValuesDict['SC_10_stimulusPower'] = 51.574
                fixedValuesDict['SC_11_stimulusPower'] = 88.418
                if self.protocol=='pain_100':
                    fixedValuesDict['Ramp_1_stimulusPower'] = 100.
                elif self.protocol== 'pain_110':
                    fixedValuesDict['Ramp_1_stimulusPower'] = 110.
                elif self.protocol=='pain_120':
                    fixedValuesDict['Ramp_1_stimulusPower'] = 120.
            elif self.protocol=='pain_300':
                fixedValuesDict['SC_1_stimulusPower'] = 0.
                fixedValuesDict['SC_2_stimulusPower'] = 45.
                fixedValuesDict['SC_3_stimulusPower'] = 232.
                fixedValuesDict['SC_4_stimulusPower'] = 9.76
                fixedValuesDict['SC_5_stimulusPower'] = 22.
                fixedValuesDict['SC_6_stimulusPower'] = 37.72
                fixedValuesDict['SC_7_stimulusPower'] = 58.68
                fixedValuesDict['SC_8_stimulusPower'] = 88.
                fixedValuesDict['SC_9_stimulusPower'] = 132.
                fixedValuesDict['SC_10_stimulusPower'] = 205.32
                fixedValuesDict['SC_11_stimulusPower'] = 300.
                fixedValuesDict['Ramp_1_stimulusPower'] = 120.
            elif self.protocol=='pain_352':
                fixedValuesDict['SC_1_stimulusPower'] = 0.
                fixedValuesDict['SC_2_stimulusPower'] = 45.
                fixedValuesDict['SC_3_stimulusPower'] = 232.
                fixedValuesDict['SC_4_stimulusPower'] = 9.76
                fixedValuesDict['SC_5_stimulusPower'] = 22.
                fixedValuesDict['SC_6_stimulusPower'] = 37.72
                fixedValuesDict['SC_7_stimulusPower'] = 58.68
                fixedValuesDict['SC_8_stimulusPower'] = 88.
                fixedValuesDict['SC_9_stimulusPower'] = 132.
                fixedValuesDict['SC_10_stimulusPower'] = 205.32
                fixedValuesDict['SC_11_stimulusPower'] = 352.
                fixedValuesDict['Ramp_1_stimulusPower'] = 477.729
            else:                
                raise NotImplementedError("This protocol is listed as affected, but wasn't included in the fix. Get Nate or Steve to update fixEpochOrder.py")
        elif self.protocolRecognized() and (self.protocolAffected()==False):
            print('No changes required.\n')
        else:
            raise ValueError('Protocol not recognized.')
            
        return fixedValuesDict

#%% Database access



#%% Support run from console
if __name__ == "__main__":
    '''Running from command line. Optional inputs are specified via --kwarg=value
    syntax.
    example: python fixEpochOrder.py dataToFix.zip fixedData.zip --preserveOrder=True --protocol=fenrir'''
    
    # Extra imports
    import os
    
    # Script is being run from console
    if len(sys.argv)-1 == 0:
        raise SyntaxError("Must pass a filepath to a data frame to fix.")
    elif len(sys.argv)-1 == 1:
        raise SyntaxError("Must pass a save location for the fixed data file.")
    elif len(sys.argv)-1 == 2:
        noKwargs = True
    elif len(sys.argv)-1 > 2:
        # There are keyword arguments
        noKwargs = False
        assert all( arg.startswith('--') for arg in sys.argv[3:] ), 'Arguments must be in the form --kwarg=value'
    else:
        raise SyntaxError("Must be in the form: fixEpochOrder dataPath savePath kwargs")
    
    # Load data
    inputFile = sys.argv[1]
    saveFile = sys.argv[2]
    if inputFile.endswith('.zip') or saveFile.endswith('.zip'):
        from importlib.machinery import SourceFileLoader
        fullPath = os.path.dirname(os.path.abspath(__file__) ) 
        ioZip = SourceFileLoader("ioZip",fullPath + os.sep + "io_ZipTable.py").load_module()
    
    if inputFile.endswith('.zip'):
        inputData = ioZip.ReadTableFromZip( inputFile )
    elif inputFile.endswith('.csv'):
        inputData = pd.read_csv(inputFile, header=0, low_memory=False)
    else:
        raise TypeError('Input file must be Zip or CSV')
    
    # Apply fix
    if noKwargs:
        fixedDf = fixEpochOrder( inputData ) 
    else:
        fixedDf = fixEpochOrder(inputData, **dict(arg.strip('--').split('=') for arg in sys.argv[3:]) )
    
    if saveFile.endswith('.zip'):
        ioZip.WriteTableToZip( fixedDf, saveFile )
    elif saveFile.endswith('.csv'):
        fixedDf.to_csv( saveFile, index = False )
    else:
        raise TypeError('Save file must be Zip or CSV')