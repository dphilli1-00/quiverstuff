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
import assay_validation as av
import ntpath
import openpyxl
from openpyxl import Workbook, load_workbook
import pandas as pd
import numpy as np
import validate as v
import mysql.connector as connection


logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='qpcr_file_processing.log')
logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='qpcr_file_processing.err')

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

def delete_non_xlsx(path):
    """ Delete all files that are not .xlsx files"""
    for subdir, dirs, files in os.walk(path):
        if not files:
            continue
        for file in files:
            if not re.match(r'^.*.xlsx$',file):
                os.remove(os.path.join(subdir,file))
                print("deleting {}".format(file))

def delete_non_expression_files(path):
    """ Delete all files that are not biorad qpcr expression .xlsx files"""
    qpcr_root_directory = os.path.join(path, "qPCR")
    problem_files_directory = os.path.join(path, "problem_files")
    deleted_excel_files = []
    problem_files = []
    for subdir, dirs, files in os.walk(qpcr_root_directory):
        if not files:
            continue
        for file in files:
            if file[-3:] != 'csv' and file[-4:] == 'xlsx':
                # open file and see if it has an "Expression" column. Keep if it does, delete if it doesn't
                filepath = os.path.join(subdir, file)
                try:
                    wb = load_workbook(filename=filepath, read_only=True)
                    # wb = load_workbook(filename="T:\\drug_discovery_data\\aso\prepare\\qPCR\\UBE-qPCR-371 and 372\\problem_files.txt", read_only=True)
                    ws = wb.worksheets[0]
                    is_expression_file = False
                    for cell in ws[1]:
                        if cell.value == 'Expression':
                            is_expression_file = True
                            break
                    if is_expression_file == False:
                        print("Non expression file. Deleting file: {}".format(filepath))  # remove bad files
                        deleted_excel_files.append(filepath)
                        wb.close()
                        os.remove(os.path.join(subdir,file))

                except:
                    # log bad files to root dir problem_files.txt
                    print("problem opening file. Moving to '/problem_files' directory: {}".format(filepath))
                    problem_files.append(subdir+","+file+"\n")

        # write log files in root "prepare" directory
    with open("deleted_excel_files.txt", "w") as f2:
        f2.writelines(deleted_excel_files)
    with open(os.path.join(problem_files_directory, "problem_files.txt"), "w") as f1:
        f1.writelines(problem_files)

def move_files(source_file_path,destination_path):
    """ Move files from one directory to another.  Files to be moved specified in source directories file.
    End location specified as parameter """
    with open(os.path.join(source_file_path, "problem_files.txt")) as f:
        lines = f.readlines()
        # lines = [l for l in lines if "problem opening file" in l]
        for line in lines:
            line = line.replace("\n","")
            file_dir,file_name = line.split(',')
            full_path = os.path.join(file_dir, file_name)
            new_filepath = os.path.join(destination_path, file_name)
            shutil.move(full_path, new_filepath)

def convert_to_csv(path):
    """ Create CSV equivalent to all files.  Easier to read them this way """
    for subdir, dirs, files in os.walk(path):
        if not files:
            continue

        for file in files:
            if file[-3:] != 'csv' and file[-4:] == 'xlsx':
                # open file and see if it has an "Expression" column. Keep if it does, delete if it doesn't
                filepath = os.path.join(subdir, file)
                read_file = pd.read_excel(filepath, engine='openpyxl')

                csv_file_name = filepath.replace('xlsx', 'csv')
                read_file.to_csv(csv_file_name, index=None, header=True)
                filepath = csv_file_name
                print('File created: ' + filepath)

root_volume = "/mnt/storage/internalData"
if os.name == 'nt':
    root_volume = windows_path(root_volume)
qPCR_root_directory = os.path.join(root_volume, "drug_discovery_data","aso","prepare")
problem_file_dir = os.path.join(qPCR_root_directory, "problem_files")

# delete anything but .xlsx files
delete_non_xlsx(os.path.join(qPCR_root_directory,"qPCR"))

# delete anything but biorad qpcr expression files
delete_non_expression_files(qPCR_root_directory)

# move problem files specified in "problem_files.txt"
# move_files(problem_file_dir,problem_file_dir)

path = 'T:\\drug_discovery_data\\aso\\prepare\\qPCR'
convert_qpcr_files_to_csv(path)




