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
import variant_loader as vl
import ntpath
import xlrd

# Note: many places in this code assume a canonical directory structure for data and metadata files:
# Assumed:
#       All data can be found in the directories /mnt/storage/productionData/[project]/[project]_[year]
#         - Subdirectories of these directories are the "names" of movies, e.g. "2018-12-03_JaneJacques_FireflyFour_UCB-104"
#           - an immediate subdirectory is called 'Figures'
#            - At least one subdirectory of Figures is called "HTS %b-%d-%Y", where the date string is the date of analysis
#              - This "HTS <datestring>" directory contains htsMetadata.json and a subirectory called "data"
#                - The data subdirectory contains a data file called "scoreTable.csv"


logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='assay_loader.log')
logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='assay_loader.err')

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
    qsm = dmt.get_qsm(assay_db_schema, assay_db_instance)
    c = qsm.cursor
    c.execute(sql, (corp_id,))
    compound_id = c.fetchone()

    sql = "select batch_id from batch where compound_id = {} and batch_number = {}".format(compound_id[0], batch_number)
    c.execute(sql)
    batch_id = c.fetchone()
    return batch_id




def load_non_hts_tests(tests):
    for test in tests:
        qsm = dmt.get_qsm('dba', dba_instance)
        c = qsm.cursor
        well_count = 0
        row_count = 0
        full_path = test
        if os.name == 'nt':
            full_path = windows_path(full_path)
        with open(full_path) as input_file:
            dict_reader = csv.DictReader(input_file)
            for row in dict_reader:
                row_count += 1
                try:
                    corp_id = row['compound_id (e.g. QS0001007)']

                    if corp_id[:2] == 'QS':  # Filter for only 'QS%' numbers (this will eliminate DMSO, Torin, XE-991)
                        well_count += 1  # used for logging: how many rows we have worked through

                        corp_id = row.get('compound_id (e.g. QS0001007)', None)
                        batch_number = row.get('batch_id (01, 02, 12)', None)
                        result_type = row.get('result_type', None)
                        concentration = row.get('concentration (e.g. 0, 0.3, 1)', None)
                        concentration_units = row.get('concentration_units', None)
                        well_location = row.get('well_location (e.g. A01, B17)', None)
                        compound_plate_barcode = row.get('compound_plate_barcode (SPH-FL0001-1)', None)
                        cell_plate_barcode = row.get('cell_plate_barcode (e.g. SPH0001)', None)
                        screening_plate_contents = row.get('screening_plate_contents', None)
                        screening_well_contents = row.get('screening_well_contents', None)
                        assay_name = row.get('assay_name', None)
                        project = row.get('project', None)
                        uploader_email = row.get('uploaded_by', None)
                        test_occasion_id = row.get('test_occasion_id', None)
                        insert_date = time.strftime('%Y-%m-%d %H:%M:%S')
                        assay_date = row.get('assay_date (e.g. 11/23/2020)', None)
                        data_file = full_path

                        # get primary keys to use in assay_result
                        result_type = get_primary_key('result_type', 'name', result_type, db_schema, db_instance)
                        result_type = get_primary_key('well_b', 'well_location', well_location, db_schema, db_instance)
                        result_type = get_primary_key('result_type', 'name', result_type, db_schema, db_instance)
                        result_type = get_primary_key('result_type', 'name', result_type, db_schema, db_instance)
                        result_type = get_primary_key('result_type', 'name', result_type, db_schema, db_instance)
                        result_type = get_primary_key('result_type', 'name', result_type, db_schema, db_instance)
                        result_type = get_primary_key('result_type', 'name', result_type, db_schema, db_instance)
                        result_type = get_primary_key('result_type', 'name', result_type, db_schema, db_instance)



                        assay_id = get_primary_key('assay_name', 'name', assay_name, db_schema, db_instance)
                        project_id = get_primary_key('project', 'name', project_name, db_schema, db_instance)
                        uploader_id = get_primary_key('person', 'email', uploader_email, db_schema, db_instance)
                        batch_id = get_batch_id(corp_id, batch_number)
                        #lookup variant_group_id
                        #lookup well location id
                        #lookup screening plates contents Id
                        #lookup screening_well_contents_id

                        # load imaging table to fulfill assay_result dependency
                        db_row = {'cell_id': row.get('cell_id (e.g. SPS-012)', None),
                                  'operator': row.get('operator_name', None),
                                  'scope_name': row.get('scope_name', None)}
                        imaging_id = dmt.load_table('imaging', 'dim', assay_db_schema, assay_db_instance, db_row,
                                                    'cell_id,scope,operator')




                        field_map_assay_result['assay_date'] = 'assay_date (e.g. 11/23/2020)'



                        all_fields = ['lda','tp1','tp8','tp10']
                        for readout in all_fields:

                            # build a db_row to be inserted into assay_result
                            db_row = {'assay_id': assay_id,
                                      'batch_id': batch_id,
                                      'result_type_id': result_type_id,
                                      'project_id': project_id,
                                      'imaging_id': imaging_id,
                                      'analysis_datetime': insert_date,
                                      'insert_date': insert_date,
                                      'metadata_file': '',
                                      'result_value': row.get('rp_' + readout, None),
                                      'upload_by': uploader_id,
                                      'data_file': full_path
                                      }

                            # loop through all the rest of the columns in the file
                            for db_field,file_field in field_map_assay_result.items():
                                db_row[db_field] = row.get(file_field,None)

                            # get readout_id
                            try:
                                readout_id = get_readout_id(readout)
                            except:
                                raise Exception("Failed to get readout_id for {} {}".format(test,readout))

                            db_row['readout_id'] = readout_id


                            # load assay_result table
                            assay_result_id = dmt.load_table('assay_result','fact',assay_db_schema,assay_db_instance,db_row,
                                                             'batch_id,test_occasion_id,assay_id,readout_id,imaging_id,result_value')  #1st main goal (load assay_result)
                            qsm.cursor.connection.commit()
                    logging.info("compound_inserted")

                except:
                    logging.info("problem with row, skipping...")
                    continue
        # do all the commits at the end to be faster...
        logging.info("manually committing...")
        # qsm.cursor.connection.commit()
        logging.info("Loaded {} rows from {} wells for {}".format(row_count,well_count,full_path))
    c.execute('set foreign_key_checks = ON')

def load_dose_response_non_hts_tests(tests):
    for test in tests:
        qsm = dmt.get_qsm('dba', dba_instance)
        c = qsm.cursor
        full_path = test
        if os.name == 'nt':
            full_path = windows_path(full_path)
        with open(full_path) as input_file:
            dict_reader = csv.DictReader(input_file)
            for row in dict_reader:
                try:
                    corp_id = row['corp_id']
                    if corp_id[:2] == 'QS':  # Filter for only 'QS%' numbers (this will eliminate DMSO, Torin, XE-991)

                        corp_id = row.get('corp_id', None)
                        batch_number = row.get('batch_id', None)
                        concentration_units = row.get('concentration_units', 'uM')
                        well_location = row.get('well_location', None)
                        compound_plate_barcode = row.get('compound_plate_barcode', None)
                        cell_plate_barcode = row.get('cell_plate_barcode', None)
                        screening_plate_contents = row.get('screening_plate_contents', None)
                        screening_well_contents = row.get('screening_well_contents', None)
                        assay_id = row.get('assay_id', None)
                        project_id = row.get('project_id', None)
                        uploader_email = row.get('uploaded_by', None)
                        test_occasion_id = row.get('test_occasion_id', None)
                        insert_date = time.strftime('%Y-%m-%d %H:%M:%S')
                        assay_date = row.get('assay_date', None)
                        data_file = full_path
                        scope_id = row.get('instrument_id', None)
                        operator_id = row.get('operator_name', None)
                        cell_id = row.get('cell_id', None)
                        qpcr_id = row.get('qpcr_id', None)

                        # get primary keys to use in assay_result

                        # fix this: add well_a (96 well), change Id, create view in assaydb
                        # well_location_id = get_primary_key('well_b', 'WELLl_LOCATION', well_location, assay_db_schema, assay_db_instance)

                        # compound_plate_id = get_primary_key('result_type', 'name', result_type, assay_db_schema, assay_db_instance)
                        uploader_id = get_primary_key('person', 'email', uploader_email, assay_db_schema, assay_db_instance)
                        batch_id = get_batch_id(corp_id, batch_number)
                        #lookup variant_group_id
                        #lookup screening plates contents Id
                        #lookup screening_well_contents_id

                        # load imaging table to fulfill assay_result dependency
                        db_row = {'cell_id': cell_id,
                                  'operator_id': operator_id,
                                  'scope_id': scope_id }
                        imaging_id = dmt.load_table('imaging', 'dim', assay_db_schema, assay_db_instance, db_row,
                                                    'cell_id,scope_id,operator_id')


                        # get all readouts from file (anything that begins with "rp_")

                        result_types = ['EC50','pEC50','lowDoseResponse','highDoseResponse','hillCoefficient',
                                        'percentRecovery','span','halfRecoveryDose','minSignificantDose',
                                        'meanSquaredError','rSquared','floorParameter','ceilingParameter',
                                        'phaseParameter','halfReductionDose','twentyPercentReductionDose',
                                        'twentyPercentRecoveryDose','model','highDoseDistanceToCurve','crcIsMonotonic',
                                        'EC50IsCaptured','EC50IsCapturedByTwo','doseUnits_resultsTable','scoreVar',
                                        'responseAtMaxDose','maxPercentResponse','doseAtMaxPercentResponse',
                                        'maxPercentResponseAtAsymptote']
                        readouts = ['Rel_RNA_Level']

                        for readout in readouts:
                            # build a db_row to be inserted into assay_result
                            for result_type in result_types:
                                result_type_id = get_primary_key('result_type','name',result_type,assay_db_schema, assay_db_instance)
                                readout_id = get_primary_key('readout', 'name', readout, assay_db_schema, assay_db_instance)
                                result_value = row.get(result_type, None)
                                if result_value == 'NaN':
                                    result_value = None
                                db_row = {'assay_id': assay_id,
                                          'batch_id': batch_id,
                                          'result_type_id': result_type_id,
                                          'project_id': project_id,
                                          'imaging_id': imaging_id,
                                          'analysis_datetime': insert_date,
                                          'insert_date': insert_date,
                                          'metadata_file': '',
                                          'result_value': result_value,
                                          'upload_by_id': uploader_id,
                                          'data_file': full_path,
                                          'readout_id': readout_id,
                                          'test_occasion_id': test_occasion_id,
                                          'qpcr_id': qpcr_id
                                          }


                                # load assay_result table
                                assay_result_id = dmt.load_table('assay_result','fact',assay_db_schema,assay_db_instance,db_row,
                                                                 'batch_id,test_occasion_id,assay_id,readout_id,imaging_id,result_value,result_type_id')  #1st main goal (load assay_result)
                                qsm.cursor.connection.commit()

                                png_dir, csv_file = os.path.split(full_path)
                                dest = os.path.join("disqo", "static", "images", "crc", test_occasion_id)
                                if os.name == 'nt':
                                    dest = windows_path(dest)
                                if not os.path.isdir(dest):
                                    os.makedirs(dest)

                                pattern = "(.*{}.*{}.png)".format(qpcr_id,corp_id)
                                hits = []
                                p = re.compile(pattern)
                                for f in os.listdir(png_dir):
                                    m = p.search(f)
                                    if m:
                                        hits.append(m.group(0))
                                        shutil.copyfile(os.path.join(png_dir, f), os.path.join(dest, f))
                                # CRC_UBE_qPCR_181_QS0321944_log_logistic__expression.png

                    logging.info("compound_inserted")

                # except:
                except Exception as e:
                    logging.error(e)
                    logging.info("problem with row, skipping...")
                    continue
        # do all the commits at the end to be faster...
        logging.info("manually committing...")
        # qsm.cursor.connection.commit()
    c.execute('set foreign_key_checks = ON')

def load_hts_tests(tests):
    """ 'tests' here  is shorthand for 'test_occasions'.  In the context of the HTS 
    pipeline, a test_occasion is a set of data that comes through the pipeline as a unit, currently
    defined by a project code, a date, and a cell ID. An htsMetadata.json file is named with
    the test_occasion_id, e.g. htsMetadata_UCB_2019-11-13_UCB-149.json. Also, a test_occasion 
    corresponds to a single resultTable.csv file (for single-point data)
    """
    qsm = dmt.get_qsm(assay_db_schema, assay_db_instance)
    c = qsm.cursor
    # trying this to speed loading; not sure it helps
    c.execute('set foreign_key_checks = OFF')
    c.execute('set unique_checks = OFF')


    for test in tests:

        qsm = dmt.get_qsm('dba', dba_instance)
        c = qsm.cursor
        well_count = 0
        row_count = 0

        full_path = test['full_path']
        if os.name == 'nt':
            full_path = windows_path(full_path)
        project = test['project']
        metadata_file = test['metadata_file']
        assay_id_column = test['assay_id_column']
        analysis_datetime = test['analysis_datetime']
        logging.info("Starting {}".format(full_path))
        if test['historical'] == False:
            test_occasion_id = test['test_occasion_id']
            # delete any existing data for this test_occasion (an older HTS analysis that is now being overwritten)
            delete_existing_data(test_occasion_id)
        analysis_metadata = get_analysis_metadata(test['metadata_file'])

        loader_name = ntpath.basename(__file__)
        # get list of field mappings between input file and destination table
        sql = "SELECT dest_column,source_column FROM source_dest_col_map sdcm JOIN column_names cn ON sdcm.source_dest_col_map_id = cn.source_dest_col_map_id JOIN reference_table rt ON sdcm.reference_table_id = rt.reference_table_id wHERE sdcm.loader_name = '{}' AND rt.name = 'assay_result' and sdcm.project_code = '{}' AND database_name = '{}';".format(
            loader_name, project, assay_db_schema)
        c.execute(sql)
        all_rows = c.fetchall()
        field_map_assay_result = dict(all_rows)

        # compound
        sql = "SELECT dest_column,source_column FROM source_dest_col_map sdcm JOIN column_names cn ON sdcm.source_dest_col_map_id = cn.source_dest_col_map_id JOIN reference_table rt ON sdcm.reference_table_id = rt.reference_table_id wHERE sdcm.loader_name = '{}' AND rt.name = 'compound' and sdcm.project_code = '{}' AND database_name = '{}';".format(
            loader_name, project, assay_db_schema)
        c.execute(sql)
        all_rows = c.fetchall()
        field_map_compound = dict(all_rows)

        with open(full_path) as input_file:
            dict_reader = csv.DictReader(input_file)

            # for each line of the file
            for row in dict_reader:
                if test['historical'] == True:
                    test_occasion_id = row['TestOccasionId']
                row_count += 1
                try:
                    corp_id = row[field_map_compound['corp_id']]
                    if corp_id[:2] == 'QS':  # Filter for only 'QS%' numbers (this will eliminate DMSO, Torin, XE-991)

                        well_count += 1  # used for logging: how many rows we have worked through
                        all_keys = row.keys()
                        assay_id = row.get(assay_id_column, None)
                        try:
                            if project == 'SPH':
                                row['assay_date'] = datetime.datetime.strptime(row['ImagingStart'],"%d-%b-%Y %H:%M:%S")
                                corp_id = corp_id.split(':')[0]
                                batch_number = corp_id.split(':')[1]
                            else:
                                row['assay_date'] = datetime.datetime.strptime(row['ImagingStart'], '%Y-%m-%d %H:%M:%S.%f')
                        except:
                            raise

                        cutoff_date = datetime.datetime.strptime('Dec-03-2018','%b-%d-%Y')
                        if row['assay_date'] < cutoff_date:
                            # don't load any data before 12/3/2018
                            logging.info("{} is prior to {}, do not load.".format(row['assay_date'],cutoff_date))
                            continue

                        # identify drugs (drug1 = compound_id for ucb and sph)
                        all_drugs = [x for x in all_keys if re.match(r'^drug\d+$',x)]
                        for drug_field in all_drugs:
                            row[drug_field] = row[drug_field].rstrip()
                            concentration_field = "{}Concentration".format(drug_field)
                            concentration = row.get(concentration_field,None)
                            batch_id = None
                            try:
                                row[drug_field],batch_id = row[drug_field].split(':')
                            except:
                                pass
                            if concentration:
                                match = re.match(r'([\d\.e\-]*)\s*([a-zA-Z%]+)',concentration)
                                if match:
                                    row[concentration_field] = match.group(1)
                                    units_field = "{}Units".format(concentration_field)
                                    row[units_field] = match.group(2)

                        row['test_occasion_id'] = test_occasion_id
                        # get which readouts to import from the metadata
                        all_fields = analysis_metadata['databaseColumnsToImport']

                        # load imaging table to fulfill assay_result dependency
                        db_row = {'operator_plate_id': row.get('PlateId', None),
                                  'operator_plate_number': row.get('PlateNumber', None),
                                  'cell_id': row.get('CellId', None), 'operator': row.get('Operator', None)}
                        imaging_id = dmt.load_table('imaging', 'dim', assay_db_schema, assay_db_instance, db_row,
                                                    'operator_plate_id,operator_plate_number,cell_id,operator')

                        batch_id = get_batch_id(corp_id, batch_number)
                        insert_date = time.strftime('%Y-%m-%d %H:%M:%S')

                        for readout in all_fields:

                            # build a db_row to be inserted into assay_result
                            db_row = {'assay_id': assay_id, 'batch_id': batch_id, 'imaging_id': imaging_id,
                                      'analysis_datetime':analysis_datetime,'insert_date':insert_date, 'metadata_file':metadata_file,
                                      }
                            db_row['result_value'] = row.get(readout,None)
                            readout = readout.replace('_Pos_Zscore','_Zscore')
                            for db_field,file_field in field_map_assay_result.items():
                                db_row[db_field] = row.get(file_field,None)
                            try:
                                readout_id = get_readout_id(readout)
                            except:
                                raise Exception("Failed to get readout_id for {} {}".format(test,readout))

                            db_row['readout_id'] = readout_id
                            if db_row['result_value'] == 'NaN': #matlab output to be converted ("infinity" may happen too)
                                db_row['result_value'] = None #None translates to NULL in python to sql
                            if "NPI" in readout:
                                db_row['result_type'] = 'normalized_percent_inhibition'
                            elif 'Zscore' in readout:
                                db_row['result_type'] = 'Zscore' # None
                            else:
                                db_row['result_type'] = 'raw_feature_value'

                            # load assay_result table
                            assay_result_id = dmt.load_table('assay_result','fact',assay_db_schema,assay_db_instance,db_row,'batch_id,test_occasion_id,assay_id,readout_id,imaging_id,result_value')  #1st main goal (load assay_result)
                            qsm.cursor.connection.commit()
                            # looped = 1
                            # break
                            # experiment_ids = row.get('ExperimentID','[]').replace('[[','[').replace(']]',']').replace('"','')
                            # experiment_ids = json.loads(experiment_ids)
                            # if isinstance(experiment_ids,i 320
                            # .nt):
                            #     experiment_ids = [experiment_ids]
                            # analysis_ids = row.get('AnalysisID','[]').replace('[[','[').replace(']]',']').replace('"','')
                            # analysis_ids = json.loads(analysis_ids)
                            # if isinstance(analysis_ids,int):
                            #     analysis_ids = [analysis_ids]
                            # for i in range(len(experiment_ids)):
                            #     # record in assay_result_to_experiment
                            #     experiment_id = experiment_ids[i]
                            #     try:
                            #         analysis_id = analysis_ids[i]
                            #     except IndexError:
                            #         analysis_id = None
                            #     insert_data = {'assay_result_id':assay_result_id,
                            #                    'experiment_id':experiment_id,
                            #                    'analysis_id':analysis_id};
                            #     qsm.insert('assay_result_to_experiment',insert_data=insert_data);
                    logging.info("compound_inserted")
                    # if looped == 1:
                    #     break
                except:
                    logging.info("problem with row, skipping...")
                    continue
        # do all the commits at the end to be faster...
        logging.info("manually committing...")
        # qsm.cursor.connection.commit()
        logging.info("Loaded {} rows from {} wells for {}".format(row_count,well_count,full_path))
    c.execute('set foreign_key_checks = ON')

def load_dose_response_tests(tests):
    """ 'tests' in this context is shorthand for 'test_occasions'.  In the context of the HTS 
    pipeline, a test_occasion is a set of data that comes through the pipeline as a unit, currently
    defined by a project code, a date, and a cell ID. An htsMetadata.json file is named with
    the test_occasion_id, e.g. htsMetadata_UCB_2019-11-13_UCB-149.json. Also, a test_occasion 
    corresponds to a single resultTable.csv file.
    """
    qsm = dmt.get_qsm()
    c = qsm.cursor
    # trying this to speed loading; not sure it helps
    c.execute('set foreign_key_checks = OFF')
    c.execute('set unique_checks = OFF')
    for test in tests:
        project = test['project']
        assay_id_column = test['assay_id_column']
        analysis_datetime = test['analysis_datetime']
        test_occasion_id = test['test_occasion_id']
        match = re.search(r'(\d{4}-\d{2}-\d{2})',test_occasion_id)
        assay_date = None
        try:
            assay_date = match.group(1)
        except TypeError:
            raise Exception("Couldn't get assay date for {}".format(
                test_occasion_id))
        analysis_metadata = get_analysis_metadata(test['metadata_file'])
        # aggregation_starting_level = analysis_metadata['aggregationStartingLevel']
        # aggregation_ending_level = analysis_metadata['aggregationEndingLevel']
        # aggregation_level = ":".join([aggregation_starting_level,aggregation_ending_level])
        dose_response_dir = os.path.join(test['output_path'],'doseResponse')
        # there can be multiple .csv files in the directory (don't know why); load all of them.

        if project == 'SPH':
            dose_response_files = glob.glob(  # glob searches for multiple files at once
                "{}/*.csv".format(
                    dose_response_dir))
        else:
            dose_response_files = glob.glob(  # glob searches for multiple files at once
                "{}/*/*.csv".format(
                    dose_response_dir))

        for dose_response_file in dose_response_files:
            # logging.warning("Found {}".format(dose_response_file))
            path, csv_file = os.path.split(dose_response_file)
            # the same directory will contain dose response curve .pngs
            png_dir = path
            # break up path into subdirectory "pieces"
            # do this iterative, how ever many levels there are...
            pieces = [csv_file]
            while (1):
                path, folder = os.path.split(path)
                if folder != '':
                    pieces.append(folder)
                else:
                    if path != '':
                        pieces.append(path)
                    break
            # the pieces get added backwards, so reverse them
            pieces.reverse()
            # different bits have different info
            if os.name == 'nt':
                project = pieces[1]
                readout = pieces[7]
                full_path = os.path.join(*pieces)

            else:
                project = pieces[4]
                readout = pieces[10]
                full_path = os.path.join(*pieces)
            # open the datafile as a list of dicts, with column headers as keys
            # project = dose_response_file_metadata[dose_response_file]['project']
            # readout = dose_response_file_metadata[dose_response_file]['readout']
            # full_path = dose_response_file_metadata[dose_response_file]['full_path']
            if os.path.isfile(full_path):
                with open(full_path) as input_file:
                    dict_reader = csv.DictReader(input_file)
                    for row in dict_reader:
                        for key in row:
                            row[key] = row[key].strip()
                        assay_id = row.get(assay_id_column,None)
                        row['assay_date'] = assay_date
                        # row['aggregation_level'] = aggregation_level
                        # row['aggregation_starting_level'] = aggregation_starting_level
                        # row['aggregation_ending_level'] = aggregation_ending_level
                        row['data_file'] = full_path
                        row['test_occasion_id'] = test_occasion_id
                        corp_id = row.get('doseCurveName','')
                        if corp_id[:2] == 'QS':
                            compound_id,batch_id = corp_id.split(":")
                            row['compound_id'] = compound_id
                            row['batch_id'] = batch_id
                            for result_type in dose_response_result_types:
                                # load imaging table to fulfill assay_result dependency
                                db_row = {'operator_plate_id': row.get('PlateId', None),
                                          'operator_plate_number': row.get('PlateNumber', None),
                                          'cell_id': row.get('CellId', None), 'operator': row.get('Operator', None)}
                                imaging_id = load_table('imaging','dim',assay_db_schema,assay_db_instance,db_row,
                                                                'operator_plate_id,operator_plate_number,cell_id,operator')

                                # build a db_row to be inserted into assay_result
                                db_row = {
                                    'assay_id': assay_id}  # dict with everything that you want to insert (1 line per readout)
                                db_row['result_value'] = row.get(readout, None)
                                readout = readout.replace('_Pos_Zscore', '_Zscore')
                                for db_field, file_field in field_map_assay_result.items():
                                    db_row[db_field] = row.get(file_field, None)
                                try:
                                    readout_id = get_readout_id(readout)
                                except:
                                    raise Exception("Failed to get readout_id for {} {}".format(test, readout))
                                db_row['analysis_datetime'] = analysis_datetime
                                db_row['readout_id'] = readout_id
                                if db_row[
                                    'result_value'] == 'NaN':  # matlab output to be converted ("infinity" may happen too)
                                    db_row['result_value'] = None  # None translates to NULL in python to sql
                                if "NPI" in readout:
                                    db_row['result_type'] = \
                                        'normalized_percent_inhibition'
                                elif 'Zscore' in readout:
                                    db_row['result_type'] = None
                                else:
                                    db_row['result_type'] = 'raw_feature_value'

                                db_row['imaging_id'] = imaging_id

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
                                assay_result_id = load_table('assay_result','fact',assay_db_schema,assay_db_instance,db_row,
                                                                         'batch_id,test_occasion_id,assay_id,readout_id,imaging_id')  # 1st main goal (load assay_result

                # logging.info("Loaded {} rows from {} compounds for {}".format(row_count,compound_count,full_path))
            # copy png files to /compbio/www/disqo
            dest = os.path.join("/","mnt","compbio","www","disqo",test_occasion_id)
            if not os.path.isdir(dest):
                os.makedirs(dest)
            for f in os.listdir(png_dir):
                if f.endswith('.png'):
                    # logging.warning("File is {}".format(f));
                    shutil.copyfile(os.path.join(png_dir,f),os.path.join(dest,f))
        logging.info("manually committing...")
        qsm.cursor.connection.commit()
    c.execute('set foreign_key_checks = ON')

def load_sc_qpcr():

    # find readout_id
    readout_id = get_primary_key('readout', 'name', 'Rel_RNA_Level', assay_db_schema, assay_db_instance)

    # find result_type_id
    result_type_id = get_primary_key('result_type', 'name', 'NPI', assay_db_schema, assay_db_instance)

    qsm = dmt.get_qsm('prod', assay_db_instance)
    c = qsm.cursor
    imaging_insert = "insert into imaging(cell_id, operator_id, scope_id) \
    select distinct cell_id, operator_id, instrument_id as scope_id \
    from assaydb_processing.qpcr_expression e \
    join assaydb.qpcr qpcr on e.qpcr_id = qpcr.qpcr_id \
    where e.assay_format = 'SC' \
    and not exists( \
        select 1 from imaging i \
        where ifnull(qpcr.cell_id,'') = ifnull(i.cell_id,'') \
        and ifnull(qpcr.operator_id,'') = ifnull(i.operator_id,'') \
        and ifnull(qpcr.instrument_id,'') = ifnull(i.scope_id,'') \
    ) ;\
    "
    c.execute(imaging_insert)

    assay_result_insert = "	insert into assay_result (batch_id,result_type_id,concentration,concentration_units, \
    result_value,sem,readout_id,imaging_id,screening_plate_contents_id,screening_well_contents_id,assay_id, \
    project_id,test_occasion_id,QPCR_id,insert_date,assay_date,data_file) \
    select \
    	b.batch_id,{},e.CONCENTRATION,e.CONCENTRATION_UNITS,e.expression,e.sem,{},i.imaging_id, \
    	screening_plate_contents_id,screening_well_contents_id,qpcr.assay_id,project_id, \
    	e.test_occasion_id,e.QPCR_id,now(),e.assay_date,filepath \
    from assaydb_processing.qpcr_expression e \
    join qpcr qpcr on e.qpcr_id = qpcr.qpcr_id \
    join compound c on c.corp_id = e.corp_id \
    join batch b on b.compound_id = c.compound_id and b.batch_number = e.batch_id \
    join imaging i on qpcr.cell_id = i.cell_id and IFNULL(qpcr.OPERATOR_ID,'') = IFNULL(i.OPERATOR_ID,'') and IFNULL(qpcr.INSTRUMENT_ID,'') = IFNULL(i.scope_id,'')\
    where assay_format = 'SC'\
    and not exists (select 1 from assay_result ar \
		where b.batch_id = ar.batch_id \
		and e.test_occasion_id = ar.test_occasion_id\
		and qpcr.assay_id = ar.assay_id \
		and i.imaging_id = ar.imaging_id \
		and e.expression = ar.result_value \
		);".format(result_type_id,readout_id)
    c.execute(assay_result_insert)

    # assign variant_group_id


def get_analysis_metadata(metadata_file):
    if os.path.isfile(metadata_file):
        with open(metadata_file,'r') as infile:
            json_data = infile.read()
            obj = json.loads(json_data)
    else:
        obj = {}
    return obj

def delete_existing_data(test_occasion_id):
    qsms = dmt.get_qsm(assay_db_schema,assay_db_instance)
    c = qsms.cursor
    sql = "delete from assay_result where test_occasion_id = %s"
    c.execute(sql,(test_occasion_id,))
    c.connection.commit()
    return True

def get_readout_id(name):
    if not name:
        raise Exception("Tried to get an readout id for nothing ({})".format(name))
    if name in cached_readout_id:
        return cached_readout_id[name]
    qsm = dmt.get_qsm(assay_db_schema,assay_db_instance)
    object_id = qsm.get_object_id('readout',name)
    cached_readout_id[name] = object_id
    return object_id

def get_test_parameters(options):
    """ options comes from the analyzeHtsOptions node of the metadata file
    """
    metadata_file = options['metadata_file']

    # these are the parameters I will need from the .json file (mapped fields that i want to get out of .json)
    if options['historical'] == True:
        parameters = ['outputPath', 'htsResultsLifecycleState', 'assayDbAssayId','assayDbProject', 'metadata_file']
    else:
        parameters = ['outputPath', 'htsResultsLifecycleState', 'assayDbAssayId', 'assayDbCellId', 'assayDbDate',
                      'assayDbProject', 'metadata_file']

    #,'badMovieColumn','compoundColumn','doseColumn','excludeCompounds','plateTypeColumn','wellTypeColumn']
    test_parameters = {'datetimeOfAnalysis':options['datetimeOfAnalysis'],
                       'saveCrcResults':options.get('saveCrcResults',False)
                   }
    # try to get them
    for parameter in parameters:
        try:
            test_parameters[parameter] = options[parameter]
        except KeyError:
            logging.warning("Metadata File {} has no value for {}. Quitting.".format(metadata_file,parameter))
            raise
    logging.warning(test_parameters)
    # construct test_occasion_id from components (if it's a historical file, do not do this since a file can contain more than 1 toid)
    if options['historical'] == False:
        test_parameters['test_occasion_id'] = "_".join((test_parameters['assayDbProject'],test_parameters['assayDbDate'],test_parameters['assayDbCellId']))

    # make analysis datetime a datetime
    test_parameters['datetimeOfAnalysis'] = datetime.datetime.strptime(test_parameters['datetimeOfAnalysis'],"%Y-%m-%d %H.%M.%S")
    # linusize or windowize the output path if necessary (based on platform you are running on)
    default_output_path = test_parameters['outputPath']
    if os.name == 'nt':
        output_path = windows_path(default_output_path)
    else:
        output_path = linux_path(default_output_path)

    # rename some things for convenience
    test_parameters['output_path'] = output_path
    test_parameters['full_path'] = os.path.join(output_path,'data','scoreTable.csv')
    test_parameters['project'] = test_parameters['assayDbProject']
    test_parameters['year'] = test_parameters['datetimeOfAnalysis'].year
    test_parameters['analysis_datetime'] = test_parameters['datetimeOfAnalysis']
    # some fields contain the name of a column in the scoreTable file where a value can be found rather than
    # the value itself.  Adopt a naming convention for these:
    test_parameters['assay_id_column'] = test_parameters['assayDbAssayId']

    return test_parameters        

def get_pending_historical_files(path):
    """ There are 2 directories: ASO and Small Molecule. Each has a project code folder which then has SC or Dose_response.
    Within SC or Dose_response there is a "raw" directory where input .xlsx files are dropped into. They get cleaned and 
    validated and a new "_validated.csv" file is dropped into "validated" folder. This is then picked up by the loader."""
    hfp = []
    for subdir, dirs, files in os.walk(path):
        if not files:
            continue
        for file in files:
            if re.match(r'^assayData.*.xlsx$',file):
                logging.warning(file)
                hfp.append(os.path.join(path,file))


    return hfp

def get_pending_tests(path):
    qsm = dmt.get_qsm(assay_db_schema,assay_db_instance)
    c = qsm.cursor
    pending = []
    for filename in os.listdir(path):
        if re.match(r'^htsMetadata.*.json$',filename):
            logging.warning(filename)
            metadata_file = os.path.join(path,filename)
            with open(metadata_file) as f:
                metadata = f.read()
            try:
                metadata = json.loads(metadata)
            except:
                logging.warning("problem with file: "+metadata_file+" skipping...")
                continue
            #
            options = metadata.get('analyzeHtsOptions',{})
            options['datetimeOfAnalysis'] = metadata.get('datetimeOfAnalysis',None)
            options['metadata_file'] = metadata_file
            options['filename'] = filename
            options['historical'] = False
            if re.match(r'^htsMetadata.*_Historical.json$', filename):
                options['historical'] = True
            try:
                tp = get_test_parameters(options)
            except:
                logging.warning("Could not get relevant parameters from {}, skipping".format(metadata_file))
                continue
            if options['historical'] == False:
                tp['historical'] = False
                toccid = tp['test_occasion_id']
                sql = "select distinct analysis_datetime from assay_result where test_occasion_id = %s order by analysis_datetime desc"
                c.execute(sql,(toccid,))
                rows = c.fetchall()
                if rows:
                    try:
                        assert len(rows) == 1
                    except AssertionError:
                        logging.error("More than one {} analysis_datetime for toccid = {}.".format(len(rows), toccid, ))
                    (db_datetime,) = rows[0]
                    if tp['datetimeOfAnalysis'] > db_datetime:
                        logging.info("{} is stale in the db, add to pending tests.".format(toccid))
                        pending.append(tp)
                    else:
                        logging.info("{} is in the database and current...skipping.".format(toccid))
                else:
                    logging.info("{} has not been loaded, add to pending tests.".format(toccid))
                    pending.append(tp)

            else:
                tp['historical'] = True
                # for historical files, check if that historical file has been loaded with the same date
                sql = "select distinct data_file from assay_result where data_file = %s"
                c.execute(sql, (filename,))
                rows = c.fetchall()
                if not rows:
                    logging.info("{} has not been loaded, add to pending tests.".format(filename))
                    pending.append(tp)
    return pending
    
def assay_loader_main():
    for project in all_projects:
        # Process and load HTS assay data
        # metadata_dir = os.path.join(root_volume,project,"HTS Metadata")
        # pending_tests = get_pending_tests(metadata_dir)
        # logging.warning(pending_tests)

        # cleanse and validate scoreTable.csv. Create new CSV into same directory. scoreTable_cv.csv (clean and validated)
        # remove any files that do not pass validation
        # for test in pending_tests:
        #     validated = av.clean_validate(test['full_path'])
        #     if not validated:
        #         # remove from queue
        #         a = 1

        # load_hts_tests(pending_tests)
        # load_dose_response_tests(pending_tests)


        # Process and load historical data (standard format
        # historical_files_dir = os.path.join(root_volume,"drug_discovery_data")
        # historical_files_dirs = [os.path.join(historical_files_dir,"aso"), os.path.join(historical_files_dir,"sm")]

        # historical_files_dir = "T:\\drug_discovery_data\\aso\\SC"
        # historical_files_dir = "C:\\Users\gus.munoz\OneDrive - Q-State Biosciences\Documents\Downloads"
        # filetypes = ['sm','aso']
        # for filetype in filetypes:
        #     pending_historical_files = get_pending_historical_files(os.path.join(historical_files_dir,filetype))
        #     if not pending_historical_files:
        #         continue
        #     logging.warning(pending_historical_files)
        #
        #     # cleanse and validate scoreTable.csv. Create new CSV into same directory. scoreTable_cv.csv (clean and validated)
        #     # remove any files that do not pass validation
        #     for idx, file in enumerate(pending_historical_files):
        #         validated = av.clean_validate_data(file,filetype)
        #         if not validated:
        #             # remove from queue
        #             pending_historical_files.remove(file)
        #         pending_historical_files[idx] = file.replace('.xlsx','_cleaned.csv')

            # load_non_hts_tests(pending_historical_files)
        load_dose_response_non_hts_tests(["T:\\Users\\steve.ryan\\UBE3A\\qPCR CRCs for DiscoDB\\doseResponse\\doseResponse_expression_by_drug1Concentration_for_groupingOverride_using_log-logistic_plate_.csv"])

        logging.info("Cycle complete.")


all_projects = ['SPH']

# this is the metadata file containing a location for the analysis output file
# root_volume = "/mnt/storage/productionData"
root_volume = "/mnt/storage/internalData"
if os.name == 'nt':
    root_volume = windows_path(root_volume)

if __name__ == "__main__":
    assay_loader_main()
