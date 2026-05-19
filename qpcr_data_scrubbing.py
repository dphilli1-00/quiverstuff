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
import data_clean as dc
import mysql.connector as connection


# probes = [
# 'ACTIN (Rn00667869_m1)'
# ,'ACTINB (Hs99999903_m1)'
# ,'ACTINB (Mm02619580_g1)'
# ,'CAMK2A (Hs00947041_m1)'
# ,'FUS (Hs01100223_m1)'
# ,'FUS (Mm00836363_g1)'
# ,'GAPDH (Hs02758991_g1)'
# ,'GAPDH (Mf04392546_g1)'
# ,'GAPDH (Rn01775763_g1)'
# ,'KCNC3 (Mm07295825_m1)'
# ,'MALAT (Hs01910177_s1)'
# ,'SCN9A (Rn00680092)'
# ,'STXBP1 (Hs01119037_m1)'
# ,'SYNAPSIN1 (Hs00199577_m1)'
# ,'SYNGAP (Hs00405348_m1)'
# ,'TDP43 (Hs00980424_s1)'
# ,'TUBB3 (Hs00801390_s1)'
# ,'TUBB3 (Mm00727586_s1)'
# ,'TUBB3 (Rn01431594_m1)'
# ,'UBE3A (Hs00166580_m1)'
# ,'UBE3A (Hs00963662_g1)'
# ,'UBE3A (Hs00963663_g1)'
# ,'UBE3A (Hs01665678_cn)'
# ,'UBE3A (Hs03908756_cn)'
# ,'UBE3A (Mf00963674_m1)'
# ,'UBE3A (Mm00839910_m1)'
# ,'UBE3A (Rn01409765_m1)'
# ,'UBE3A (Rn01409804_m1)'
# ,'UBE3A (Mm00839910_m1)'
# ,'UBE3A (Mm01409805_m1)'
# ,'UBE3A (Mm02580987_m1)'
# ,'UBE3A (Mm02580989_m1)'
# ,'MALAT-1 probe (IDT)'
# ,'RNaseP'
# ]
# extract probe names
# xlsx to csv
# probes = set([])
# filepath = os.path.join("C:\\Users\gus.munoz\Downloads","UBE-CellBio-SummaryofRounds_v4.xlsx")
# if filepath[-3:] != 'csv' and filepath[-4:] == 'xlsx':
#     # Read and store content of an excel file
#     read_file = pd.read_excel(filepath,engine='openpyxl',sheet_name='qPCR')
#
#     csv_file_name = filepath.replace('xlsx','csv')
#     read_file.to_csv(csv_file_name,index=None,header=True)
#     filepath = csv_file_name
#
#     # summary of rounds
#     all_data = []
#     with open(filepath) as input_file:
#         dict_reader = csv.DictReader(input_file)
#         for row in dict_reader:
#             if row['qPCR ID'] == '':
#                 continue
#             else:
#                 data = []
#                 qpcr_id = row['qPCR ID']
#                 probe = row['Probe b']
#                 if probe not in probes:
#                     a = 1


                # all_probes = all_probes.split('and')
                # data.append(row['qPCR ID'])
                # for index, probe in enumerate(all_probes):
                #     probe = probe.strip()
                #     data.append(probe)
                # all_data.append(data)


# write prefixes, suffixes, short-hand ASO names to file
# probes_ordered = sorted(list(probes))





# drug discovery databases
assay_db_schema = 'assaydb'
assay_db_instance = 'prod'
assay_db_processing_schema = 'assaydb_processing'
assay_db_processing_instance = 'prod'
cached_readout_id = {}
cached_qsm = None
cached_qso = None

# admin database
dba_schema = 'dba'
dba_instance = 'prod'


# newfp = os.path.join("C:\\Users\gus.munoz\Downloads","cell_types.csv")
# with open(newfp, 'w', encoding='UTF8', newline='') as f:
#     writer = csv.writer(f)
#     for data in all_data:
#         # write the data
#         writer.writerow(data)


# get unique probe names
# probes = set([])
# filepath = os.path.join("C:\\Users\gus.munoz\Downloads","cell_types.csv")
# with open(filepath) as input_file:
#     dict_reader = csv.DictReader(input_file)
#     for row in dict_reader:
#         # probe_a = row['probe_a']
#         # probe_b = row['probe_b']
#         # probe_c = row['probe_c']
#         # probes.add(probe_a + '\n')
#         # probes.add(probe_b + '\n')
#         # probes.add(probe_c + '\n')
# # write prefixes, suffixes, short-hand ASO names to file
# probes_ordered = sorted(list(probes))
# with open(os.path.join("C:\\Users\gus.munoz\Downloads", "unique_cell_types.txt"), "w") as f1:
#     f1.writelines(probes_ordered)




# # get all "Sample" values. Strip concentration. Create mapping
# sample_names = set([])
# prefixes = set([])
# suffixes = set([])
# unmatched_sample_names = set([])
# for subdir, dirs, files in os.walk(path):
#     if not files:
#         continue
#
#     for file in files:
#         if file[-3:] == 'csv':
#             # print('Working through: ' + file)
#             with open(os.path.join(subdir, file)) as input_file:
#                 qsms = get_qsmysql(schema='assaydb', instance='prod')
#                 mydb = connection.connect(host=qsms.host, database=qsms.db, user=qsms.user, passwd=qsms.password,use_pure=True)
#                 sql = "select name from assay"
#                 # c = qsms.cursor
#                 # c.execute(sql)
#                 # all_rows = c.fetchall()
#                 # av.clean_validate_data(os.path.join(subdir, file),'aso')
#                 df = pd.read_sql(sql,mydb)
#
#                 dict_reader = csv.DictReader(input_file)
#                 for row in dict_reader:
#                     if row['Expression'] == '':
#                         continue
#                     else:
#                         raw_sample_name = row['Sample']
#                         # different match cases. You must keep these in this order.  If a case matches then you don't
#                         # want it to match the next case
#                         match_cases = []
#                         match_cases.append(r'ASO-\d\d\d')
#                         match_cases.append(r'ASO-\d\d')
#                         match_cases.append(r'ASO-\d')
#
#                         match_cases.append(r'ASO_\d\d\d')
#                         match_cases.append(r'ASO_\d\d')
#                         match_cases.append(r'ASO_\d')
#
#                         match_cases.append(r'ASO\d\d\d')
#                         match_cases.append(r'ASO\d\d')
#                         match_cases.append(r'ASO\d')
#
#                         match_cases.append(r'ASO\s\d\d\d')
#                         match_cases.append(r'ASO\s\d\d')
#                         match_cases.append(r'ASO\s\d')
#
#                         match_cases.append(r'\d\d-\d')
#                         match_cases.append(r'\d-\d')
#
#                         match_cases.append(r'vehicle only')
#                         match_cases.append(r'vehicle')
#                         match_cases.append(r'cells only')
#                         match_cases.append(r'cells')
#                         match_cases.append(r'malat1')
#                         match_cases.append(r'malat')
#                         match_cases.append(r'mal')
#                         match_cases.append(r'ionis')
#                         match_cases.append(r'meisler')
#                         match_cases.append(r'mei')
#
#
#                         # loop through match cases, if you hit one, exit since you'll most likely hit the next too
#                         matched = ''
#                         for match_case in match_cases:
#                             matched = re.search(match_case, raw_sample_name, re.IGNORECASE)
#                             if matched:
#                                 break
#
#                         if matched:
#                             # print("Matched: "+raw_sample_name)
#                             root_name = matched.group(0)  # this is 7 digit 'ASO-ddd' match
#                             begin_root_name = raw_sample_name.find(root_name)
#                             # end_root_name = raw_sample_name[len(root_name):]
#                             prefix = raw_sample_name[:begin_root_name]
#                             suffix = raw_sample_name[begin_root_name+len(root_name):]
#                             sample_names.add(root_name + '\n')
#                             prefixes.add(prefix + '\n')
#                             suffixes.add(suffix + '\n')
#                             test_prefixes = ['9.3 Fdup','Cells-','C','Cntrl 5','Dupl','Ionis','MeislrSc-1','QT','QT-16','SC','SCC1','Tg16-','UBE','UBE m','h','m','GFP']
#                             test_suffixes = ['0_03', '50nM-1', 'NT-150nM-1','_01','_01_Opti','_01_water','_1 0.6_new','_1 100nM','_100nM_V1','_150nM_01','_1_P2','_IDT','_P1',
#                                              '01_30k','100','100nM','100nM_1',' 12,5nM','Scr_01','on 06_100_1','scr_P1','- 200nM','-150nM-1','_500_1','_500nM_30k','_5_1','_AXO']
#                             # for test_prefix in test_prefixes:
#                             #     if test_prefix in prefix:
#                             #         print('prefix: '+test_prefix+' Raw name: '+raw_sample_name)
#                             for test_suffix in test_suffixes:
#                                 if test_suffix in suffix:
#                                     print('prefix: '+test_suffix+' Raw name: '+raw_sample_name)
#                         else:
#                             # print("Unmatched: " + raw_sample_name)
#                             unmatched_sample_names.add(raw_sample_name + '\n')
#                         # sample_name = row['Sample'].replace('500nM','').replace('100nM','').replace('200nM','').replace('400nM','').replace('50nM','').replace('12.5nM','').replace('6.25nM','').replace('20nM','').replace('25nM','').replace('5nM','')
#                         # sample_name = sample_name.replace('500nM','').replace(' 200','').replace(' 400','').replace(' 50','').replace(' 12.5','').replace(' 6.25','').replace(' 20','').replace(' 25','').replace(' 5','')
#                         # sample_name = sample_name.replace('_500','').replace('_100','').replace('200','').replace('_400','').replace('_50','').replace('_12.5','').replace('_6.25','').replace('_20','').replace('_25','').replace('_5','')
#
#
#                         # sample_names.add(sample_name+'\n')
# # write prefixes, suffixes, short-hand ASO names to file
# sample_names_ordered = sorted(list(sample_names))
# with open(os.path.join(path, "ASO_shorthand_names.txt"), "w") as f1:
#     f1.writelines(sample_names_ordered)
#
# prefixes_ordered = sorted(list(prefixes))
# with open(os.path.join(path, "prefixes.txt"), "w") as f1:
#     f1.writelines(prefixes_ordered)
#
# suffixes_ordered = sorted(list(suffixes))
# with open(os.path.join(path, "suffixes.txt"), "w") as f1:
#     f1.writelines(suffixes_ordered)
#
# unmatched_sample_names_ordered = sorted(list(unmatched_sample_names))
# with open(os.path.join(path, "unmatched_sample_names.txt"), "w") as f1:
#     f1.writelines(unmatched_sample_names_ordered)








