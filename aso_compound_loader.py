#!/usr/bin/env
import openpyxl
from openpyxl import Workbook, load_workbook
import os
import re
import logging
import MySQLdb
from qsmysql import QSMySQL
from qsmysql import get_qsmysql
import data_model_tables as dmt
import time

logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='aso_compound_loader.log')
logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename='aso_compound_loader.err')

# validate columns
num_columns = 19
# header_names = {1: ('assay_id', 2), 2: ('target', 2), 3: ('exonic_or_intronic', 2), 4: ('quell_experiment_label', 2),
#                 5: ('quelltx_aso_id', 2), 6: ('idt_sequence', 2), 7: ('pk', 3), 8: ('concentration', 3),
#                 9: ('concentration_units', 3), 10: ('cell_id', 3), 11: ('cell_type', 3), 12: ('cell_line', 3),
#                 13: ('media', 3), 14: ('glia', 3), 15: ('transfection_reagent', 3), 16: ('aso_treatment_time', 3),
#                 17: ('reference_probe', 3), 18: ('instrument', 3), 19: ('primer', 3)}

required_headers = ['qstate_id','aso_sequence','intended_mechanism','designer','target_description','chemistry_summary',
                    'idt_sequence','target_species_primary','species_homology','target_symbol','target_accession',
                    'target_allele','legacy_id']

# drug discovery database
assay_db_schema = 'assaydb'
assay_db_instance = 'prod'
cached_readout_id = {}
cached_qsm = None

# admin database
dba_schema = 'dba'
dba_instance = 'prod'


def linux_path(windows_path):
    return windows_path.replace("\\","/").replace("U:","/mnt/storage/analytics").replace("S:","/mnt/storage/productionData").replace("T:","/mnt/storage/internalData")


def windows_path(linux_path):
    return linux_path.replace("/mnt/storage/analytics","U:").replace("/mnt/storage/productionData","S:").replace("/mnt/storage/internalData","T:").replace("/","\\")


def load_pending_files(aso_files):
    """Load aso files into assaydb. Input list of full filepaths."""
    qsm = dmt.get_qsm(assay_db_schema, assay_db_instance)
    c = qsm.cursor
    # trying this to speed loading; not sure it helps
    c.execute('set foreign_key_checks = OFF')
    for file_path in aso_files:
        logging.info("Begin loading file: {}".format(file_path))
        header_names_and_pos = {}
        # analysis_datetime = file_path[-13:-5]
        wb = load_workbook(file_path)
        sheets = wb.sheetnames
        row_data = {}
        for sheet in sheets:
            ws= wb[sheet]
            row_count = 0
            for i in range(1,ws.max_row+1):
                # load row_data with all data in a single row of the excel file. dict with column_name: value
                for j in range(1, ws.max_column+1):
                    # if first row, store header names and order
                    if i == 1:
                        header_names_and_pos[j] = ws.cell(row=i, column=j).value.lower()
                        continue
                    else:
                        #if row is empty (assumed empty if it doesn't have a Qstate-id) skip it. some empty rows are
                        # picked up by ws.max_row for some reason..whatever
                        cell_obj = ws.cell(row=i, column=j)
                        cell_obj_value = cell_obj.value
                        if header_names_and_pos[j] == 'qstate_id' and cell_obj_value is None:
                            continue
                        print('row: '+str(i))
                        print (cell_obj_value)
                        # cell_obj = ws.cell(row=i, column=j)
                        row_data[header_names_and_pos[j]] = cell_obj_value
                if i == 1:
                    continue

                # expression/percent knockdown readouts are "non-standard" headers. separate them from standard headers.
                header_names = [each_string.lower() for each_string in list(header_names_and_pos.values())]
                readouts = [x for x in header_names if x not in required_headers]


                # load compound_type table
                db_row = {'name': 'aso'}  # PLACEHOLDER: this needs to be added to chemcart (ask Amy)
                compound_type_id = dmt.load_table('compound_type', 'dim', assay_db_schema, assay_db_instance, db_row, 'name')


                # 1st run -----
                # Qstate_Id = QS-Tg14-ASO-135
                # Legacy_id = n/a

                # 2nd run -----
                # Qstate_Id = QS12345
                # Legacy_id = QS-Tg14-ASO-135


                # load compound table
                # check if Qstate_id exists in xref table. Make sure it is set to primary
                field = 'compound_id'
                table_name = 'compound_id_xref'
                field = (field,)
                table_name = (table_name,)
                where_data = {'id':row_data['legacy_id'],'primary_id':'1'}
                compound_id = qsm.select(field, table_name, where_data=where_data)
                # "select compound_id from compound_id_xref where id = 'QS-Tg14-ASO-135' "
                if compound_id:
                    # incoming Legacy_id is considered primary so we gotta update the compound table with new corp_id
                    sql = "update compound set corp_id = {} where compound_id = %s".format(row_data['qstate_id'])
                    qsms.cursor.execute(sql, (compound_id,))

                    # insert new qstate_id into xref table if not already there
                    id_xref_row = {'compound_id': compound_id,
                                   'id': row_data['qstate_id'],
                                   'primary': 1}
                    xref_id = dmt.load_table('compound_id_xref','xref',assay_db_schema,assay_db_instance,id_xref_row)

                    # update previous primary_id to "0"
                    sql = "update compound_id_xref set primary_id = 0 where compound_id = %s and id = '{}'".format(row_data['legacy_id'])
                    qsms.cursor.execute(sql, (compound_id,))

                else:
                    # primary id is new or still the same primary as before, run insert if not exists
                    db_row = {}
                    db_row['corp_id'] = row_data['qstate_id']
                    db_row['type_id'] = compound_type_id
                    compound_id = dmt.load_table('compound', 'dim', assay_db_schema, assay_db_instance, db_row, 'corp_id')

                # insert legacy_id into compound_id_xref table if it' not already there
                id_xref_row = {'compound_id': compound_id,
                               'id': row_data['legacy_id'],
                               'primary_id': 0}
                xref_id = dmt.load_table('compound_id_xref', 'xref', assay_db_schema, assay_db_instance,id_xref_row)


                # load target table
                target_row = {'symbol': row_data['target_symbol'],
                             'description': row_data['target_description'],
                             'primary_homology': row_data['target_species_primary'],
                             'species_homology': row_data['species_homology'],
                             'allele': row_data['target_allele'],
                             'accession': row_data['target_accession'] }
                target_id = dmt.load_table('target', 'dim', assay_db_schema, assay_db_instance, target_row, 'symbol,description,primary_homology,species_homology,allele,accession')

                # load mechanism table
                mechanism_row = {'intended_mechanism': row_data['intended_mechanism']}
                mechanism_id = dmt.load_table('mechanism', 'dim', assay_db_schema, assay_db_instance, mechanism_row, 'intended_mechanism')

                # load aso_sequence table
                aso_sequence_row = {'aso_sequence': row_data['aso_sequence'],
                             'idt_sequence': row_data['idt_sequence'] }
                aso_sequence_id = dmt.load_table('aso_sequence', 'dim', assay_db_schema, assay_db_instance, aso_sequence_row, 'aso_sequence,idt_sequence')

                # load aso_properties table
                aso_properties_row = {'compound_id': compound_id,
                             'aso_sequence_id': aso_sequence_id,
                             'chemistry_summary': row_data['chemistry_summary'],
                             'designer': row_data['designer'],
                             'mechanism_id': mechanism_id,
                             'target_id': target_id }
                aso_properties_id = dmt.load_table('aso_properties', 'dim', assay_db_schema, assay_db_instance, aso_properties_row, 'compound_id,aso_sequence_id,chemistry_summary,designer,mechanism_id,target_id')




            # do all the commits at the end to be faster...
            logging.info("manually committing...")
            qsm.cursor.connection.commit()
            logging.info("Loaded {} rows from worksheet: {}".format(row_count,sheet))
        logging.info("Finished loading file: {}".format(file_path))
    c.execute('set foreign_key_checks = ON')



def validate_file(fp):
    """ Check for correct number of headers and order, wrap. Check for data in 1st row
        Throw warning if any are incorrect
        args: file path """
    pass_validation = 1
    wb = load_workbook(fp)
    sheet_names = wb.sheetnames
    logging.info("Begin file validation for: {}".format(fp))
    header_names_and_pos = {}
    for sheet_name in sheet_names:
        worksheet = wb[sheet_name]
        # check headers to make sure "required_headers" are met
        for i in range(1, 2):
            # load row_data with all data in a single row of the excel file. dict with column_name: value
            for j in range(1, worksheet.max_column + 1):
                # if first row, store header names and order
                if i == 1:
                    header_names_and_pos[worksheet.cell(row=i, column=j).value.lower()] = j
                    continue
            if i == 1:
                try:
                    # see if all required headers are there
                    header_names = [each_string.lower() for each_string in list(header_names_and_pos.keys())]
                    if set(required_headers).issubset(header_names) is True:
                        continue
                    else:
                        logging.warning("File: {}, Worksheet: {} Column {} in header is not '{}'... skipping file.".format(fp,sheet_name,header_col,header_name))
                        pass_validation = 0
                except:
                    logging.warning("File: {}, Worksheet: {} has problems... skipping file".format(filename, sheet_name))
                    pass_validation = 0
                    continue

        # check for assay_id
        if pass_validation == 1:
            try:
                int(worksheet.cell(row=2, column=header_names_and_pos['assay_id']).value)
            except:
                logging.warning("File: {}, Worksheet: {} Missing or incorrect assay id... skipping file".format(filename,sheet_name))
                pass_validation = 0
                continue

    return pass_validation


def get_pending_tests(path):
    pending = []
    # find all aso xlsx files to potentially load
    for filename in os.listdir(path):
        if re.match(r'^aso_compound_data.*.xlsx$',filename):
            logging.warning(filename)
            filepath = os.path.join(path,filename)
            # validate file. If one worksheet doesn't work, fail the entire file.
            # pass_validation = validate_file(filepath)
            # pass_validation = 1
            # if pass_validation == 1:
            pending.append(filepath)
    return pending


def aso_assay_loader_main():
    for project in all_projects:
        dir = os.path.join(root_volume,project,"ASO_efficacy_data")
        pending_files = get_pending_tests(dir)
        logging.warning(pending_files)
        load_pending_files(pending_files)

        logging.info("Cycle complete.")


all_projects = ['SPH']
root_volume = "/mnt/storage/internalData"
if os.name == 'nt':
    root_volume = windows_path(root_volume)

if __name__ == "__main__":
    aso_assay_loader_main()








