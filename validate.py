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



class validate:
    """ Class for validating data. contains methods for all sorts of data validation.
    """
    def __init__(self,dataframe,filetype,cursor):
        self.filetype = filetype
        self.df = dataframe
        self.filepath = None
        self.data_valid = True
        self.cursor = cursor
        self.validation_result = []
        self.required_columns = None
        self.val_tests = self.__validation_test_list()
        self.column_names = self.df.columns.values.tolist()
        logging.basicConfig(level=logging.INFO, format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')

    # private methods used within the class
    def __validation_test_list(self):
        """ This is the list of tests that will be run for each file type.  A file type here is really just the molecule
        type. ASOs have their tests, Small Molecules have their tests etc."""
        val_tests_sm = [
            self.val_test_assay_name,
            self.val_test_project_name,
            self.val_test_compound_id,
            self.val_test_batch_id,
            self.val_test_concentration,
            self.val_test_concentration_units,
            self.val_test_cell_id,
            self.val_test_operator_name,
            self.val_test_instrument_name,
            self.val_test_screening_plate_contents,
            self.val_test_screening_well_contents,
            self.val_test_uploaded_by,
            self.val_test_well_location
        ]
        val_tests_aso = [
            self.val_test_assay_name,
            self.val_test_project_name,
            self.val_test_compound_id,
            self.val_test_batch_id,
            self.val_test_concentration,
            self.val_test_concentration_units,
            self.val_test_cell_id,
            self.val_test_operator_name,
            self.val_test_instrument_name,
            self.val_test_screening_plate_contents,
            self.val_test_screening_well_contents,
            self.val_test_uploaded_by,
            self.val_test_well_location
        ]
        val_tests = {'sm': val_tests_sm, 'aso': val_tests_aso}
        return val_tests[self.filetype]


    def __log_failures(self, column_name, failures):
        """ Logs all the validation failures into a list """
        if failures:
            self.data_valid = False
            self.validation_result.append("Failed:  {}. Fix issue[s] below:\n".format(column_name.split()[0]) + failures)

    def __run_validation_tests(self, column_name, val_tests):
        """ private method called to run the actual validation test """
        raw_col_name = column_name.split()[0]
        for idx in val_tests:
            problem_values = ''
            if not idx.all():
                failure_rows = self.df.loc[~idx, column_name]
                for ind, val in failure_rows.items():
                    problem_values = problem_values + '\tLine: ' + str(ind + 2) + ', Value: ' + str(val) + ';\n'
            self.__log_failures(raw_col_name, problem_values)

    def __get_distinct_db_names(self,col,table):
        """ Get a list of distinct values from the db to do a set 'is in' comparisons against"""
        sql = "SELECT distinct {} FROM {}".format(col,table)
        self.cursor.execute(sql)
        db_distinct_names = [element for tupl in self.cursor.fetchall() for element in tupl]
        return db_distinct_names

    # public methods accessed by caller (the actual tests)
    # print all the validation errors/info
    def write_validation_report(self):
        f = open(self.filepath.replace('.csv', '_validation_report.txt'), "w")
        for result in self.validation_result:
            f.write('\n')
            f.write(result)
        f.close()

    def val_test_required_fields(self):
        """ check to see that all required fields exist in input file"""
        if not all(elem in self.column_names for elem in self.required_columns):
            self.validation_result.append("Failed:  Some required columns are missing.")

    def val_test_assay_name(self):
        """ assay_name:
        Must match name in db table 'assay'
        Not NULL
        get all assay names from db then do a set comparison against all unique assay_names in dataframe column """
        db_assay_names = self.__get_distinct_db_names('name', 'assay')
        column_name = 'assay_name'
        idx_list = [self.df[column_name].isin(db_assay_names)]
        self.__run_validation_tests(column_name, idx_list)

    def val_test_project_name(self):
        """project:
        Must match 3 - letter code in db
        table 'project' """
        db_project_codes = self.__get_distinct_db_names('code3', 'project')
        column_name = 'project'
        idx_list = [self.df[column_name].isin(db_project_codes)]
        self.__run_validation_tests(column_name, idx_list)

        # experiment_id:
        # Check if ID exists in OptoDB

    def val_test_compound_id(self):
        """ compound_id:
        First 2 characters are “QS”
        9 characters long
        last 7 digits are numbers """
        column_name = 'compound_id (e.g. QS0001007)'
        idx_list = [((self.df[column_name].str[:2] == 'QS') & (
                self.df[column_name].str.len() == 9))]  # IDs have 'QS' number but string length != 9
        self.__run_validation_tests(column_name, idx_list)

    def val_test_batch_id(self):
        """ batch_id
        2 characters long
        each character is a number
        If above 99 then 3 characters long """
        column_name = 'batch_id (01, 02, 12)'
        idx1 = (self.df[column_name].str.len() == 2) | (self.df[column_name].str.len() == 3)  # 2 or 3 chars long
        idx2 = self.df[column_name].str.isnumeric()  # value must resolve to a number
        idx_list = [idx1, idx2]
        self.__run_validation_tests(column_name, idx_list)

    def val_test_concentration(self):
        """ concentration
        must be a FLOAT """
        column_name = 'concentration (e.g. 0, 0.3, 1)'
        idx_list = [self.df.apply(pd.to_numeric, errors="ignore").applymap(lambda x: isinstance(x, float))[column_name]]
        self.__run_validation_tests(column_name, idx_list)

    def val_test_concentration_units(self):
        """ concentration_units
        must be uM, mM or nM """
        column_name = 'concentration_units'
        idx_list = [self.df[column_name].isin(['uM', 'mM', 'nM'])]
        self.__run_validation_tests(column_name, idx_list)

    def val_test_cell_id(self):
        """ cell_id
        First 3 chars match 3-letter project code in db
        Contains hyphen after 3 letter project code
        Second set of 3 chars after hyphen is a number
        7 characters long
        If above 999 then 4 character long Number """
        column_name = 'cell_id (e.g. SPS-012)'
        db_project_codes = self.__get_distinct_db_names('code3', 'project')
        idx1 = self.df[column_name].str[:3].isin(db_project_codes)  # project code valid
        idx2 = self.df[column_name].str[3] == '-'  # hyphen after project code
        idx3 = self.df[column_name].str.len().isin([7, 8])  # len = 7 OR 8
        idx_list = [idx1, idx2, idx3]
        self.__run_validation_tests(column_name, idx_list)

    def val_test_cell_plate_barcode(self):
        """ cell_plate_barcode
        First 3 chars match 3-letter project code in db
        Last 4 chars after is a number
        7 characters long
        column_name = 'cell_plate_barcode (e.g. SPH0001)' """
        db_project_codes = self.__get_distinct_db_names('code3', 'project')
        idx1 = self.df[column_name].str[:3].isin(db_project_codes)  # project code valid
        idx2 = self.df[column_name].str.len().isin([7])  # len = 7 OR 8
        idx_list = [idx1, idx2]
        self.__run_validation_tests(column_name, idx_list)

    def val_test_operator_name(self):
        """ operator_name
        Must be email format
        must match someone in qstate person table """
        db_person_names = self.__get_distinct_db_names('email', 'person')
        column_name = 'operator_name'
        idx_list = [self.df[column_name].isin(db_person_names)]
        self.__run_validation_tests(column_name, idx_list)

    def val_test_instrument_name(self):
        """ scope_name
        Must be one of the instruments already in the db """
        column_name = 'instrument_name'
        idx_list = [self.df[column_name].str.lower().isin(['fireflyfour', 'highmag', 'swarmone','biorad'])]
        self.__run_validation_tests(column_name, idx_list)

    def val_test_screening_plate_contents(self):
        """ screening_plate_contents
        must be sentinel, screen, doseResponse, hitConfirmation """
        column_name = 'screening_plate_contents'
        idx_list = [self.df[column_name].str.lower().isin(['sentinel', 'screen', 'doseresponse', 'hitconfirmation'])]
        self.__run_validation_tests(column_name, idx_list)

    def val_test_screening_well_contents(self):
        """ screening_well_contents
        must be negative, positive, referenceCompound, or experimental """
        column_name = 'screening_well_contents'
        idx_list = [self.df[column_name].str.lower().isin(['negative', 'positive', 'referencecompound', 'experimental'])]
        self.__run_validation_tests(column_name, idx_list)

        # assay_date
        # date format mm/dd/yyyy

    def val_test_uploaded_by(self):
        """ uploaded_by:
        Must be email format
        must match someone in qstate person table """
        column_name = 'uploaded_by'
        db_person_names = self.__get_distinct_db_names('email', 'person')
        idx_list = [self.df[column_name].isin(db_person_names)]
        self.__run_validation_tests(column_name, idx_list)

    def val_test_well_location(self):
        """ well_location:
        3 chars long
        First char is letter
        Second and third chars are numbers """
        column_name = 'well_location (e.g. A01, B17)'
        idx1 = self.df[column_name].str.len() == 3
        # idx2 = df[column_name].str[:2].isdecimal()
        idx_list = [idx1]
        # idx_list = [idx1, idx2]
        self.__run_validation_tests(column_name, idx_list)



