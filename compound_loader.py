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

logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='compound_loader.log')
logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='compound_loader.err')

db_schema = 'assaydb'
db_instance = 'prod'
cached_readout_id = {}
cached_qsm = None
cached_qso = None


def get_compound_metadata():
    qso = get_qso()
    c = qso.cursor

    sql = "select corp_id, batch_num,salt_formula,formula_weight,vendor_name,object_supplier_object_id,object_supplier_batchref,common_name,batch_formula from chemreg.chemreg_batch "

    c.execute(sql)
    all_rows = c.fetchall()
    return all_rows

def get_qso():
    """Opens a new database connection if there is none yet for the
    current application context.
    """
    logging.info("connecting to oracle")
    global cached_qso
    if cached_qso is not None:
        return cached_qso

    qso = QSOracle()
    qso.connect()
    qso.cursor.execute('ALTER SESSION SET NLS_COMP=LINGUISTIC')
    qso.cursor.execute('ALTER SESSION SET NLS_SORT=BINARY_CI')
    logging.info("CONNECTED to oracle")
    return qso


def compound_loader_main():
    qsm = get_qsm()
    c = qsm.cursor
    all_compound_metadata = {}
    compound_metadata = get_compound_metadata()
    for compound in compound_metadata:
        all_compound_metadata[compound[0]] = {'MW': compound[3],
                                              'MF': compound_metadata[0][8],
                                              'vendor_name': compound_metadata[0][4],
                                              'vendor_batch_id': compound_metadata[0][5],
                                              'salt': compound_metadata[0][2]}

    db_row = {'name': 'small molecules'}  # PLACEHOLDER: this needs to be added to chemcart (ask Amy)
    compound_type_id = dmt.load_table('compound_type', 'dim', db_row, 'name')

    # db_row = {'compound_type_id': compound_type_id, 'property':'MW', 'value':'1'} # PLACEHOLDER: also registered in chemcart
    # compound_property_id = load_assaydb_table('compound_property','dim',db_row,'compound_type_id,property')

    compound_row = {}

    for compound,attributes in all_compound_metadata.items():
        compound_row['corp_id'] = compound
        compound_row['type_id'] = compound_type_id
        compound_row['MW'] = all_compound_metadata[compound]['MW']
        compound_row['MF'] = all_compound_metadata[compound]['MF']
        compound_id = dmt.load_table('compound', 'dim', compound_row, 'corp_id')

        # load vendor tables to fulfill batch table FK dependency
        vendor_row = {'name': all_compound_metadata[compound]['vendor_name']}
        vendor_id = dmt.load_table('vendor', 'dim', vendor_row, 'name')

        vendor_xref_row = {'vendor_id': vendor_id,
                          'name': all_compound_metadata[compound]['vendor_name'],
                          'active': 1}
        vendor_xref_row_num = dmt.load_table('vendor_xref', 'xref', vendor_xref_row)

        # load batch table to fulfill assay_result dependency
        batch_row = {'vendor_batch_id': all_compound_metadata[compound]['vendor_batch_id'],
                      'compound_id': compound_id,
                      'vendor_id': vendor_id,
                      'salt': all_compound_metadata[compound]['salt'],
                      'State': 'powder',
                      'batch_number': None,
                      'registration_date': '19000101'}  # PLACEHOLDER:
        batch_id = dmt.load_table('batch', 'dim', batch_row, 'vendor_batch_id,compound_id,vendor_id')

    logging.info("manually committing...")
    qsm.cursor.connection.commit()
    logging.info("finished loading")

if __name__ == "__main__":
    compound_loader_main()
