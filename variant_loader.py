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


data_valid = False
required_columns = ['assay_name','project','experiment_id','compound_id (e.g. QS0001007)','batch_id (01, 02, 12)',
                    'concentration (e.g. 0, 0.3, 1)','concentration_units',
                    'cell_id (e.g. SPS-012)','cell_plate_barcode (e.g. SPH0001)','compound_plate_barcode (SPH-FL0001-1)',
                    'operator_name','scope_name','screening_plate_contents','screening_well_contents','short_barcode',
                    'assay_date (e.g. 11/23/2020)','uploaded_by','test_occasion_id (e.g. SPH_2020-07-10_SPS-012)',
                    'well_location (e.g. A01, B17)','notebook_number','page_number']





def load_variant():
    # db connection
    qsm = dmt.get_qsm('assaydb', 'prod')
    c = qsm.cursor
    sql = "SELECT variant_type_id, name FROM variant_type"
    c.execute(sql)
    # variant_types = [element for tupl in c.fetchall() for element in tupl]
    variant_types = dict((y, x) for x, y in c.fetchall())
    variant_type_names = list(variant_types.keys())

    # create table "variant_group" w/ all latest variant_types as columns
    columns = " " + " VARCHAR(300), ".join(variant_type_names) + " VARCHAR(300)"
    sql = "DROP TABLE IF EXISTS variant_group; CREATE TABLE IF NOT EXISTS variant_group (variant_group_id INT NOT NULL AUTO_INCREMENT,{},PRIMARY KEY(variant_group_id));".format(columns)
    c.execute(sql)

    # loop over type
    for id,val in variant_types.items():
        # first variant: potassium_concentrate
        a = 1
        insert = "INSERT INTO variant_group(...) VALUES()"



# load_variant()















