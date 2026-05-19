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
import csv
import data_model_tables as dmt


logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='load_SPH_14k.log')
logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='load_SPH_14k.err')

# drug discovery database
assay_db_schema = 'assaydb'
assay_db_instance = 'prod'
cached_readout_id = {}
cached_qsm = None
cached_qso = None

def load_data(data_file):

    qsm = dmt.get_qsm(assay_db_schema, assay_db_instance)
    c = qsm.cursor
    # trying this to speed loading; not sure it helps
    c.execute('set foreign_key_checks = OFF')
    c.execute('set unique_checks = OFF')

    if data_file == 'HTS.txt':
        readouts = []
        with open(data_file, newline='') as data:
            data_reader = csv.DictReader(data, delimiter='\t')
            for row in data_reader:
                for column in [*row]:
                    if '_' in column:
                        readouts.append(column)
                break
        with open(data_file, newline='') as data:
            data_reader = csv.DictReader(data, delimiter='\t')
            for row in data_reader:
                try:
                    assay_id = row.get('Assay',None)
                    assay_id = 36 # explicitly overriding previous line
                    compound_name = row.get('compoundName', None).split(':')
                    corp_id = compound_name[0]
                    # batch_num = compound_name[1]
                    concentration = row.get('concentration', None)
                    concentration_units = 'uM'
                    cell_plate_barcode = row.get('plateId', None)
                    test_occasion_id = row.get('plateId', None)
                    compound_plate_barcode = row.get('compoundPlate', None)
                    well_location = row.get('column', None)+row.get('column', None)
                    assay_date = row.get('date', None).split('/')
                    assay_date = datetime.datetime.strptime('20'+assay_date[2] +'-'+ assay_date[0].zfill(2) +'-'+ assay_date[1].zfill(2), "%Y-%m-%d")
                    plate_number = row.get('plateNumber', None)
                    plate_id = plate_number[1:]
                    data_file = '\sph\HTS.txt'

                    # load first table
                    db_row = {'operator_plate_id': plate_id,
                              'operator_plate_number': plate_number,
                              'cell_id': None,
                              'operator': None}
                    imaging_id = dmt.load_table('imaging','dim',assay_db_schema,assay_db_instance,db_row,
                                                    'operator_plate_id,operator_plate_number,cell_id,operator')

                    # build a db_row to be inserted into assay_result
                    db_row = {'assay_id':assay_id,
                              'concentration':concentration,
                              'concentration_units':concentration_units,
                              'test_occasion_id':test_occasion_id,
                              'cell_plate_barcode':cell_plate_barcode,
                              'compound_plate_barcode':compound_plate_barcode,
                              'well_location':well_location,
                              'assay_date':assay_date,
                              'data_file':data_file,
                              'insert_date':time.strftime('%Y-%m-%d %H:%M:%S')
                              }  # dict with everything that you want to insert (1 line per readout)

                    for readout in readouts:
                        readout_name = readout.split('_')[0]
                        if readout_name == 'LDA':
                            db_row['result_type'] = 'LDA'
                        else:
                            db_row['result_type'] = 'Normalized Peak Amplitude'
                        db_row['result_value'] = row.get(readout, None)
                        db_row['readout_id'] = get_readout_id(readout_name)


                        sql = "select compound_id from compound where corp_id = %s"
                        c.execute(sql, (corp_id,))
                        compound_id = c.fetchone()

                        sql = "select batch_id from batch where compound_id = {}".format(compound_id[0])
                        c.execute(sql)
                        batch_id = c.fetchone()

                        db_row['batch_id'] = batch_id
                        db_row['imaging_id'] = imaging_id
                        db_row['insert_date'] = time.strftime('%Y-%m-%d %H:%M:%S')
                        # load assay_result table
                        assay_result_id = dmt.load_table('assay_result','fact',assay_db_schema,assay_db_instance,db_row,
                                                             'batch_id,test_occasion_id,assay_id,readout_id,imaging_id')  # 1st main goal (load assay_result)
                except:
                    logging.info("problem with row, skipping... ")
                    continue
            logging.info("manually committing...")
            qsm.cursor.connection.commit()
        c.execute('set foreign_key_checks = ON')



def get_readout_id(name):
    if not name:
        raise Exception("Tried to get an readout id for nothing ({})".format(name))
    if name in cached_readout_id:
        return cached_readout_id[name]
    qsm = dmt.get_qsm(assay_db_schema, assay_db_instance)
    object_id = qsm.get_object_id('readout',name)
    cached_readout_id[name] = object_id
    return object_id


def assay_loader_main():
    for data_file in data_files:
        load_data(data_file)
        logging.info("Cycle complete.")



# find all .txt files
dir_path = os.path.dirname(os.path.realpath(__file__))
root_volume = dir_path+"\sph"
os.chdir(root_volume)
data_files = []
for file in glob.glob("*.txt"):
    data_files.append(file)


if __name__ == "__main__":
    assay_loader_main()