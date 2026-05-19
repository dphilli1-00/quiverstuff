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


logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='qpcr_data_processing.log')
logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='qpcr_data_processing.err')

# drug discovery database
assaydb_schema = 'assaydb'
assaydb_processing_schema = 'assaydb_processing'
optodb_schema = 'optodb'

db_instance = 'prod'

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

def get_primary_key(table,where_column,where_value,db_schema,db_instance):
    primary_key = table + '_id'
    sql = "select {} from {} where {} = %s".format(primary_key,table,where_column)
    qsm = dmt.get_qsm(db_schema, db_instance)
    c = qsm.cursor
    c.execute(sql, (where_value,))
    pk = c.fetchone()
    return pk

def get_batch_id(corp_id,batch_number):
    sql = "select compound_id from compound where corp_id = %s"
    qsm = dmt.get_qsm(assaydb_schema, db_instance)
    c = qsm.cursor
    c.execute(sql, (corp_id,))
    compound_id = c.fetchone()

    sql = "select batch_id from batch where compound_id = {} and batch_number = {}".format(compound_id[0], batch_number)
    c.execute(sql)
    batch_id = c.fetchone()
    return batch_id

def load_qpcr_import(path):
    """Load raw qpcr expression data into table 'qpcr_import_expression' """
    for subdir, dirs, files in os.walk(path):
        if not files:
            continue

        for file in files:
            if file[-3:] == 'csv':
                fp = os.path.join(subdir, file)
                qpcr_id = os.path.basename(os.path.normpath(subdir))
                with open(fp) as input_file:
                    dict_reader = csv.DictReader(input_file)
                    for row in dict_reader:
                        if row['Expression'] == '':
                            continue
                        else:
                            qsm = get_qsmysql(schema='assaydb_processing', instance='prod') # assaydb_processing = name of db,
                            insert_table = "will_data_daq"
                            data = {'QPCR_ID': qpcr_id,
                                    'SAMPLE': row['Sample'],
                                    'EXPRESSION': row['Expression'],
                                    'SEM': row['Expression SEM'],
                                    'FILEPATH': fp
                                    }
                            qsm.insert(insert_table, data, attempts=10)

def clean_aso_sample_name():
    """Clean all %ASO% Sample names from assaydb_processing.qpcr_import_expression
        1. Cache all Sample names labelled as %ASO%
        2. Remove all spaces (leading, trailing, in between)
        3. Pad with 0s if less than 7 chars long
        4. load in """
    # pipe mySQL table into pandas dataframe to use cleaning infrastructure
    qsms = get_qsmysql(schema='assaydb_processing', instance='prod')
    mydb = connection.connect(host=qsms.host, database=qsms.db, user=qsms.user, passwd=qsms.password, use_pure=True)
    sql = "select qpcr_id,sample,expression,sem,filepath from qpcr_import_expression where sample like '%ASO%'"
    df = pd.read_sql(sql, mydb)
    # adding column names that exist in "clean" table but not in "raw" table
    df.insert(loc=1,column='clean_sample',value=df['sample'])
    df.insert(loc=3,column='root',value='')
    df.insert(loc=4,column='prefix',value='')
    df.insert(loc=5,column='suffix',value='')

    # clean anything with "ASO" in its name
    df['sample'] = df['sample'].replace('ASO_','ASO-', regex=True)
    df['sample'] = df['sample'].replace('ASO ','ASO-', regex=True)
    df['sample'] = df['sample'].replace('_',' ', regex=True)

    df['clean_sample'] = df['clean_sample'].replace('ASO_','ASO-', regex=True)
    df['clean_sample'] = df['clean_sample'].replace('ASO ','ASO-', regex=True)
    df['clean_sample'] = df['clean_sample'].replace('_',' ', regex=True)

    # remove prefix and suffixes--get the root ASO-ddd
    df2 = df.copy()
    df2['root'] = df2['clean_sample'].str.findall('ASO-\d\d\d').apply(pd.Series)
    df2['clean_sample'] = df2['clean_sample'].str.findall('ASO-\d\d\d').apply(pd.Series)
    df = df2.combine_first(df)

    # remove prefix and suffixes--get the root ASO-dd. Add a dash in between
    df2 = df.copy()
    df2['root'] = df2['clean_sample'].str.findall('ASO\d\d').apply(pd.Series)
    df2['clean_sample'] = df2['clean_sample'].str.findall('ASO\d\d').apply(pd.Series)
    df2['clean_sample'] = df2['clean_sample'].replace('ASO', 'ASO-', regex=True)
    df = df2.combine_first(df)

    # remove prefix and suffixes--get the root ASO-d. Add a dash in between
    df2 = df.copy()
    df2['root'] = df2['clean_sample'].str.findall('ASO\d').apply(pd.Series)
    df2['clean_sample'] = df2['clean_sample'].str.findall('ASO\d').apply(pd.Series)
    df2['clean_sample'] = df2['clean_sample'].replace('ASO', 'ASO-', regex=True)
    df = df2.combine_first(df)

    # retrieve root ASO-d with whitespace after and add to list
    df2 = df.copy()
    df2['root'] = df2['clean_sample'].str.findall('ASO-\d\d\s').apply(pd.Series)
    df2['clean_sample'] = df2['clean_sample'].str.findall('ASO-\d\d\s').apply(pd.Series)
    df = df2.combine_first(df)

    # retrieve root ASO-d with whitespace after and add to list
    df2 = df.copy()
    df2['root'] = df2['clean_sample'].str.findall('ASO-\d\s').apply(pd.Series)
    df2['clean_sample'] = df2['clean_sample'].str.findall('ASO-\d\s').apply(pd.Series)
    df = df2.combine_first(df)

    # pad 0s to make ASO-ddd format.  strip leading and trailing whitespace
    df['clean_sample'] = df['clean_sample'].str.strip()
    cd = dc.data_clean(df,'aso')
    cd.clean_pad_with_chars('clean_sample',7,'0',string_pattern='ASO-')
    df = cd.df
    df['clean_sample'] = df['clean_sample'].str.findall('ASO-\d\d\d').apply(pd.Series)

    # clean suffixes like "100nM 01" to "100nM"
    df2 = df.copy()
    df2['suffix'] = df2['suffix'].str.findall('\d\d\dnM').apply(pd.Series)
    df = df2.combine_first(df)
    df['suffix'] = df['suffix'].str.strip()

    # clean suffixes like "10nM 01" to "10nM"
    df2 = df.copy()
    df2['suffix'] = df2['suffix'].str.findall('\d\d\dnM').apply(pd.Series)
    df = df2.combine_first(df)
    df['suffix'] = df['suffix'].str.strip()

    # clean suffixes like "1nM 01" to "1nM"
    df2 = df.copy()
    df2['suffix'] = df2['suffix'].str.findall('\d\d\dnM').apply(pd.Series)
    df = df2.combine_first(df)
    df['suffix'] = df['suffix'].str.strip()

    # Now that it's cleaned, insert into the clean table
    df = df.where(pd.notnull(df), None)

    # get the prefix and suffix from a string using the "root" attribute. "hASO-001 100nM"--root="ASO-001"
    for i,row in df.iterrows():
        if row["root"]:
            (prefix,suffix) = row["sample"].split(row["root"])
            df["prefix"][i] = prefix.strip()
            df["suffix"][i] = suffix.strip()

    # clean suffix
    df["suffix"] = df["suffix"].replace(to_replace="new",value="")
    df["suffix"] = df["suffix"].replace(to_replace="old", value="")
    df["suffix"] = df["suffix"].replace(to_replace="v1", value="")
    df["suffix"] = df["suffix"].replace(to_replace="v2", value="")
    df["suffix"] = df["suffix"].replace(to_replace="v3", value="")
    df["suffix"] = df["suffix"].replace(to_replace="1 ", value="")
    df["suffix"] = df["suffix"].replace(to_replace="2 ", value="")
    df["suffix"] = df["suffix"].replace(to_replace="3 ", value="")

    # creating column list for insertion
    # df = df.rename(columns={'sample': 'clean_sample'})    #rename 'sample' to 'sample_clean'
    cols = "`,`".join([str(i) for i in df.columns.tolist()])
    # cols = cols.replace('sample','clean_sample')
    # Insert DataFrame records one by one.
    for i,row in df.iterrows():
        sql = "INSERT INTO `qpcr_clean_expression` (`" +cols + "`) VALUES (" + "%s,"*(len(row)-1) + "%s)"
        qsms.cursor.execute(sql, tuple(row))
        # the connection is not autocommitted by default, so we must commit to save our # changes
        qsms.cursor.connection.commit()

    # delete any nulls that got inserted (suboptimal but it was like 4 records in ~5k, so it'll do for now)
    sql = "delete from qpcr_clean_expression where clean_sample is null"
    qsms.cursor.execute(sql)
    # the connection is not autocommitted by default, so we must commit to save our # changes
    qsms.cursor.connection.commit()



def load_summary_of_rounds(filepath):
    """ Load UBE-CellBio-SummaryofRounds_v4.xlsx (contains metadata for qpcr rounds) """
    # pipe mySQL table into pandas dataframe to use cleaning infrastructure
    qsms = get_qsmysql(schema='assaydb_processing', instance='prod')
    mydb = connection.connect(host=qsms.host, database=qsms.db, user=qsms.user, passwd=qsms.password, use_pure=True)
    # sql = "select qpcr_id,sample,expression,sem,filepath from qpcr_import_expression where sample like '%ASO%'"
    # df = pd.read_sql(sql, mydb)
    if filepath[-3:] != 'csv' and filepath[-4:] == 'xlsx':
        # Read and store content of an excel file
        read_file = pd.read_excel(filepath, engine='openpyxl', sheet_name='qPCR')

        csv_file_name = filepath.replace('xlsx', 'csv')
        read_file.to_csv(csv_file_name, index=None, header=True)
        filepath = csv_file_name
    # create dataframe
    df = pd.read_csv(filepath)
    df = df.where(pd.notnull(df), None)
    del df['Purpose of Experiment (brief)']
    del df['Short Summary/Conclusions']
    del df['Outcome']
    del df['Additional Notes']
    del df['Unnamed: 15']
    # creating column list for insertion
    df = df.rename(columns={'qPCR ID': 'qpcr_id'})    #rename 'sample' to 'sample_clean'
    df = df.rename(columns={'Cell Production ID': 'cell_id'})
    df = df.rename(columns={'Cell Type': 'cell_type'})
    df = df.rename(columns={'Probe a': 'probe_a'})
    df = df.rename(columns={'Probe b': 'probe_b'})
    df = df.rename(columns={'Probe c': 'probe_c'})
    df = df.rename(columns={'Assay': 'assay_name'})
    df = df.rename(columns={'Concentration units': 'concentration_units'})
    columns = df.columns.tolist()

    cols = "`,`".join([str(i) for i in columns])
    # Insert DataFrame records one by one.
    for i,row in df.iterrows():
        if not row['qpcr_id']:
            continue
        sql = "INSERT INTO `summary_of_rounds` (`" +cols + "`) VALUES (" + "%s,"*(len(row)-1) + "%s)"
        qsms.cursor.execute(sql, tuple(row))
        # the connection is not autocommitted by default, so we must commit to save our # changes
        qsms.cursor.connection.commit()

def load_qpcr_metadata():
    """ This is almost the equivalent of load_summary_of_rounds except its normalized and cleaned up a bit
     Load data from assaydb_processing.summary_of_rounds to assaydb.qpcr """
    # pipe mySQL table into pandas dataframe to use cleaning infrastructure
    qsms = get_qsmysql(schema='assaydb_processing', instance='prod')
    mydb = connection.connect(host=qsms.host, database=qsms.db, user=qsms.user, passwd=qsms.password, use_pure=True)
    sql = "select sor.qpcr_id,sor.cell_id,sor.cell_type,sor.probe_a,sor.probe_b,sor.probe_c,sor.assay_name,sor.concentration,sor.concentration_units,sor.operator,sor.instrument from assaydb_processing.summary_of_rounds sor left join assaydb.qpcr qpcr on qpcr.qpcr_id = sor.qpcr_id where qpcr.qpcr_id is null;"
    df = pd.read_sql(sql, mydb)
    # remove prefix and suffixes--get the root cell_id (e.g. UBE-001)
    df2 = df.copy()
    df2['cell_id'] = df2['cell_id'].str.findall('\D\D\D-\d\d\d').apply(pd.Series)
    df = df2.combine_first(df)

    # Insert DataFrame records one by one.
    for i,row in df.iterrows():
        cell_type_id = get_primary_key('cell_type', 'name', row["cell_type"], assaydb_schema, db_instance)
        probe_a_id = get_primary_key('qpcr_probe', 'name', row["probe_a"], assaydb_schema, db_instance)
        probe_b_id = get_primary_key('qpcr_probe', 'name', row["probe_b"], assaydb_schema, db_instance)
        probe_c_id = get_primary_key('qpcr_probe', 'name', row["probe_c"], assaydb_schema, db_instance)
        assay_id = get_primary_key('assay', 'name', row["assay_name"], assaydb_schema, db_instance)
        operator_id = get_primary_key('person', 'email', row["operator"], assaydb_schema, db_instance)
        instrument_id = get_primary_key('scope', 'name', 'Biorad', optodb_schema, db_instance)

        # creating column list for insertion
        df = df.rename(columns={'cell_type': 'cell_type_id', 'probe_a': 'probe_a_id', 'probe_b': 'probe_b_id',
                                'probe_c': 'probe_c_id', 'assay_name': 'assay_id', 'operator': 'operator_id',
                                'instrument': 'instrument_id'})  # rename columns

        db_row = {'qpcr_id': row["qpcr_id"],
                  'cell_id': row["cell_id"],
                  'cell_type_id': cell_type_id,
                  'probe_a_id': probe_a_id,
                  'probe_b_id': probe_b_id,
                  'probe_c_id': probe_c_id,
                  'assay_id': assay_id,
                  'operator_id': operator_id,
                  'instrument_id': instrument_id,
                  }
        dmt.load_table('qpcr', 'dim', assaydb_schema, db_instance, db_row,'qpcr_id')

def load_final_qpcr_table():
    """ load assaydb_processing.qpcr_expression. maps QS-Tg, batch_id, and corp_id """
    # connect to oracle
    qso = get_qso()
    c = qso.cursor
    sql = "select cb.corp_id,batch_num,molweight,formula_weight,saltform,saltcoeff,solvate,solvate_coeff,vendor_name,object_supplier_object_id,object_supplier_batchref,percent_active,amount_submitted,units,clogp,tpsa,cns_mpo_score,pka,pka_acidic,pka_basic,qed,logd_ph_7_4, structural_alert_text,mechanism_of_action,common_name from chemreg.chemreg_batch cb join chemreg.chemreg_compound cc on cb.corp_id = cc.corp_id where cb.corp_id = :1 order by batch_num"
    c.execute(sql,(compound_id,))

def get_compound_metadata():
    compound_id = request.values.get('compound_id') or ""

    qso = get_qso()
    c = qso.cursor
    sql = "select cb.corp_id,batch_num,molweight,formula_weight,saltform,saltcoeff,solvate,solvate_coeff,vendor_name,object_supplier_object_id,object_supplier_batchref,percent_active,amount_submitted,units,clogp,tpsa,cns_mpo_score,pka,pka_acidic,pka_basic,qed,logd_ph_7_4, structural_alert_text,mechanism_of_action,common_name from chemreg.chemreg_batch cb join chemreg.chemreg_compound cc on cb.corp_id = cc.corp_id where cb.corp_id = :1 order by batch_num"

    c.execute(sql,(compound_id,))
    all_rows = c.fetchall()
    first_row = [all_rows[0][:8]]
    second_row = [all_rows[0][8:14]]
    third_row = [all_rows[0][14:20]]
    fourth_row = [all_rows[0][20:23]]
    template = render_template('compound_metadata.html', first_row=first_row,second_row=second_row,third_row=third_row,fourth_row=fourth_row,compound_id=compound_id)
    return template

def load_assay_results():
    """ Load the assaydb.assay_result table after you have all the metadata loaded into 'assaydb.qpcr'.
    For CRC data this counts as raw_feature_value loading only. Other computed values like ec50, rSquared, hillCoefficient
    are loaded separately in the next step. """
    # pipe mySQL table into pandas dataframe to use cleaning infrastructure
    qsms = get_qsmysql(schema='assaydb', instance='prod')
    mydb = connection.connect(host=qsms.host, database=qsms.db, user=qsms.user, passwd=qsms.password, use_pure=True)
    sql = "select e.qpcr_id,corp_id,batch_id,assay_id,expression,sem,filepath,assay_format,genotype,time_of_reading from assaydb_processing.qpcr_expression e join assaydb.qpcr qpcr on qpcr.qpcr_id = e.qpcr_id;"
    df = pd.read_sql(sql, mydb)
    df = df.where(pd.notnull(df), None)
    for i, row in df.iterrows():
        batch_id = get_batch_id(row["corp_id"], row["batch_id"])
        readout_id = get_primary_key('readout', 'name', 'Rel_RNA_Level', assaydb_schema, db_instance)
        insert_date = time.strftime('%Y-%m-%d %H:%M:%S')
        project_id = get_primary_key('project', 'code3', 'UBE', assaydb_schema, db_instance)

        # get variant_group_id: need species, assay_format, genotype, time_of_reading
        qso = QSOracle()
        qso.connect()
        qso.cursor.execute('ALTER SESSION SET NLS_COMP=LINGUISTIC')
        qso.cursor.execute('ALTER SESSION SET NLS_SORT=BINARY_CI')
        logging.info("CONNECTED to oracle")
        c = qso.cursor
        sql = "select aso_primary_target_species from chemreg.chemreg_batch cb join chemreg.chemreg_compound cc on cb.corp_id = cc.corp_id where cb.corp_id = :1 order by batch_num"
        c.execute(sql, (row["corp_id"],))

        # necessary values to get a variant group
        species = c.fetchone()[0]
        assay_format = row["assay_format"]
        genotype = row["genotype"]
        time_of_reading = row["time_of_reading"]
        c = qsms.cursor
        sql = "select variant_group_id from variant_group where species = {} and assay_format = {} and genotype = {} and time_of_reading = {};".format(species,assay_format,genotype,time_of_reading)
        c.execute(sql)
        variant_group_id = c.fetchone()[0]

        if row["assay_id"]:
            db_row = {'assay_id': row["assay_id"], 'batch_id': batch_id, 'qpcr_id':row["qpcr_id"], 'readout_id':readout_id,
                      'sem':row["sem"], 'analysis_datetime': None, 'insert_date': insert_date, 'data_file': row["filepath"],
                      'result_value': row["expression"], 'project_id':project_id,'variant_group_id':variant_group_id
                      }
            dmt.load_table('assay_result', 'fact', assaydb_schema, db_instance, db_row,
                                         'batch_id,assay_id,readout_id,qpcr_id,result_value')  # 1st main goal (load assay_result)

def load_crc_computed_data():
    """Load CRC-related metrics and computed result properties (EC50/IC50).
    raw_feature_values relate to other CRC metrics via compound_id, assay_id, readout_id.
    Loads the assaydb.assay_result table.
    """



path = 'T:\\drug_discovery_data\\aso\\prepare\\qPCR'
load_qpcr_import(path)
clean_aso_sample_name()
filepath = os.path.join("C:\\Users\gus.munoz\Downloads", "UBE-CellBio-SummaryofRounds_v4.xlsx")
load_summary_of_rounds(filepath)
load_qpcr_metadata()
load_assay_results()

print("mission complete.")

