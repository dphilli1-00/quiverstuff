#!/usr/bin/env
import os
import MySQLdb
from qsmysql import QSMySQL
from qsmysql import get_qsmysql
from qsoracle import QSOracle
import re
import logging
import glob
import csv
import datetime
import json
import statistics
import shutil
import time
import data_model_tables as dmt
import ntpath
import openpyxl
from openpyxl import Workbook, load_workbook
import pandas as pd
import numpy as np
import validate as v

logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='assay_validation.log')
logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='assay_validation.err')

# drug discovery database
assay_db_schema = 'assaydb'
assay_db_instance = 'prod'
cached_readout_id = {}
cached_qsm = None
cached_qso = None

# admin database
dba_schema = 'dba'
dba_instance = 'prod'


def linux_path(windows_path):
    return windows_path.replace("\\","/").replace("U:","/mnt/storage/analytics").replace("S:","/mnt/storage/productionData").replace("T:","/mnt/storage/internalData")

def windows_path(linux_path):
    return linux_path.replace("/mnt/storage/analytics","U:").replace("/mnt/storage/productionData","S:").replace("/mnt/storage/internalData","T:").replace("/","\\")

def pad_center(s, target_length, string_pattern=None):
    zeros = '0' * (target_length - len(s))
    if string_pattern:
        the_rest = list(s.replace(string_pattern,''))
        first = string_pattern
    else:
        first, *the_rest = list(s)
    return '{}{}{}'.format(first, zeros, ''.join(the_rest))

data_valid = False
# these are the required columns in the ASOs and Small Molecules input files
required_columns_sm = ['assay_name','project','experiment_id','compound_id (e.g. QS0001007)','batch_id (01, 02, 12)',
                    'concentration (e.g. 0, 0.3, 1)','concentration_units',
                    'cell_id (e.g. SPS-012)','cell_plate_barcode (e.g. SPH0001)','compound_plate_barcode (SPH-FL0001-1)',
                    'operator_name','instrument_name','screening_plate_contents','screening_well_contents','short_barcode',
                    'assay_date (e.g. 11/23/2020)','uploaded_by','test_occasion_id (e.g. SPH_2020-07-10_SPS-012)',
                    'well_location (e.g. A01, B17)']
required_columns_aso = ['assay_name','project','experiment_id','compound_id (e.g. QS0001007)','batch_id (01, 02, 12)',
                    'concentration (e.g. 0, 0.3, 1)','concentration_units', 'qpcr_id (e.g. UBE-qPCR-012)',
                    'cell_id (e.g. SPS-012)','operator_name','instrument_name','screening_plate_contents',
                    'screening_well_contents','assay_date (e.g. 11/23/2020)','uploaded_by','well_location (e.g. A01, B17)']
required_columns = {'sm':required_columns_sm,'aso':required_columns_aso}


def clean_data(df,filetype):
    """ pass in dataframe and filetype 'aso' or 'sm' to be cleaned. """

    # Clean data
    for column in required_columns[filetype]:
        try:
            df[column]
        except:
            raise Exception("Required column '{}' is missing.".format(column))

        # check if entire column is null, skip it (don't cast as string)
        if (df[column].isnull().values.any()):
            continue


        # pad 0 to batch_number if 1 char long
        if column in ('batch_id (01, 02, 12)'):
            df[column] = df[column].apply(str)
            df[column] = df[column].apply(lambda x: '{0:0>2}'.format(x))

        # remove any empty spaces for all columns except these 2
        if column not in ('assay_name','page_number', 'concentration (e.g. 0, 0.3, 1)'):
            df[column] = df[column].astype(str).str.replace(' ', '') # casting empty cell as string = NaN

        # rounding operations for things like 'concentration'
        ### PLACEHOLDER ###

        # remove ':', '_', '-' from these columns
        if column in ('compound_id (e.g. QS0001007)','scope_name','screening_plate_contents','screening_well_contents'):
            df.loc[df[column] == ':', column] = ''
            df.loc[df[column] == '_', column] = ''
            df.loc[df[column] == '-', column] = ''

        # capitalize characters
        if column in ('project','compound_id (e.g. QS0001007)','cell_id (e.g. SPS-012)','cell_plate_barcode (e.g. SPH0001)',
                      'compound_plate_barcode (SPH-FL0001-1)','well_location (e.g. A01, B17)'):
            df[column] = df[column].str.upper()

        # lowercase first char, uppercase second char
        if column in ('well_location (e.g. A01, B17)'):
            df[column] = df[column].apply(lambda x: pad_center(x,3))

        # remove 'na' and 'n/a' from any columns so that they resolve to NULL (empty cell)
        df.loc[df[column] == 'na', column] = None
        df.loc[df[column] == 'NONE', column] = None
        df.loc[df[column] == 'NA', column] = None
        df.loc[df[column] == 'n/a', column] = None
        df.loc[df[column] == 'N/A', column] = None

    # remove NaN from entire dataframe
    df.replace(np.nan, '')

    # output a cleaned file (same name with "_cleaned" appended)
    df.to_csv(filepath.replace('.csv','_cleaned.csv'),index=None,header=True)

    return df



def clean_validate_data(filepath,filetype):

    # xlsx to csv
    if filepath[-3:] != 'csv' and filepath[-4:] == 'xlsx':
        # Read and store content of an excel file
        read_file = pd.read_excel(filepath,engine='openpyxl')

        csv_file_name = filepath.replace('xlsx','csv')
        read_file.to_csv(csv_file_name,index=None,header=True)
        filepath = csv_file_name

    # create dataframe
    df = pd.read_csv(filepath)

    # clean the data
    clean_data(df,filetype)

    # validate the data. If anything fails validation, log it in assaydb_validation.log
    qsm = dmt.get_qsm('assaydb', 'prod')        # db connection
    c = qsm.cursor

    validator = v.validate(df,filetype,c)   # validator obj
    validator.required_columns = required_columns[filetype] # set required columns for filetype
    validator.filepath = filepath

    # stamp the report
    report_timestamp = 'Validation Report \nFilename: '+filepath+'\nDate Run: '+str(datetime.datetime.now())+'\n'
    validator.validation_result.append(report_timestamp)

    # loop through all the validation tests required for this file type
    for val_test in validator.val_tests:
        val_test()

    validator.write_validation_report()

    return validator.data_valid


if __name__ == "__main__":
    clean_validate_data(filepath)
    logging.info("Finished cycle, sleeping for {} seconds.".format(sleep_time))