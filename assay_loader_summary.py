#!/usr/bin/env
import os
import MySQLdb
from qsmysql import QSMySQL
from qsmysql import get_qsmysql
# from qsoracle import QSOracle
import re
import logging
import glob
import csv
import datetime
import json
import statistics
import shutil
import time

# Summarize then denormalize assay_result to format for reading from the Disqo application

# info_log_file = "/var/log/qstate/assay_loader_summary.log"
# err_log_file = "/var/log/qstate/assay_loader_summary.err"
#
# logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename=info_log_file)
# logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s',filename=err_log_file)


db_schema = 'assaydb'
db_instance = 'prod'
cached_readout_id = {}
cached_qsm = None
cached_qso = None


def linux_path(windows_path):
    return windows_path.replace("\\","/").replace("U:","/mnt/storage/analytics").replace("S:","/mnt/storage/productionData").replace("T:","/mnt/storage/internalData")

def windows_path(linux_path):
    return linux_path.replace("/mnt/storage/analytics","U:").replace("/mnt/storage/productionData","S:").replace("/mnt/storage/internalData","T:").replace("/","\\")



def summarize_and_pivot(assay_name):
    qsm = get_qsmysql(schema=db_schema,instance=db_instance)
    c = qsm.cursor

    c.execute('set foreign_key_checks = OFF')
    c.execute('set unique_checks = OFF')

    sql = "delete from assay_result_summary_pivot where assay_id in (select assay_id from assay where name='{}')".format(assay_name)
    # sql = "truncate table assay_result_summary_pivot"
    c.execute(sql)
    c.connection.commit()
    dose_response = {}
    sql = "select assay_id,dose_response,primary_result_type from assay where name = '{}'".format(assay_name)
    c.execute(sql)
    all_rows = c.fetchall()
    # assumption: all dose response assays will have a primary result type and others will not...
    for row in all_rows:
        (assay_id,dr,primary_result_type) = row
        if dr:
            dose_response[assay_id] = primary_result_type
        else:
            dose_response[assay_id] = None
    new_insert_data = {}
    for assay_id in dose_response:
        sql = "select c.corp_id,batch_number,assay_id,ar.readout_id,r.name,result_value,result_type_id,concentration,concentration_units,variant_group_id from assay_result ar join readout r on r.readout_id = ar.readout_id JOIN batch b ON ar.batch_id = b.batch_id JOIN compound c on b.compound_id = c.compound_id where corp_id like 'QS%%' and assay_id = %s order by corp_id" #AND result_type in ('normalized_percent_inhibition','LDA','Normalized Peak Amplitude','ZScore','raw_feature_value',1)"
        c.execute(sql,(assay_id,))
        all_rows = c.fetchall()
        data = {}
        for row in all_rows:
            (compound_id,batch_id,assay_id,readout_id,readout_name,value,result_type,concentration,concentration_units,variant_group_id) = row
            tag = ":".join([str(x) for x in (compound_id,batch_id,assay_id,readout_id,readout_name,concentration,concentration_units,variant_group_id)])
            group_tag = ":".join([str(x) for x in (compound_id, batch_id, assay_id, readout_id, readout_name, variant_group_id)])
            data.setdefault(group_tag,{}).setdefault(tag,{}).setdefault(result_type,[]).append(value)
        for group_tag in data:
            compound_id,batch_id,assay_id,readout_id,readout_name,variant_group_id = group_tag.split(":")
            batch_id = int(batch_id)
            assay_id = int(assay_id)
            readout_id = int(readout_id)
            variant_group_id = int(variant_group_id)
            for tag in data[group_tag]:
                result_types = data[group_tag][tag].keys()
                if dose_response[assay_id]:
                    result_types = [dose_response[assay_id]]
                for result_type in result_types:
                    vals = data[group_tag][tag].get(result_type,None)
                    if vals is not None:
                        vals = [x for x in vals if x is not None]
                        if len(vals) == 0:
                            vals = None
                    if vals is not None:
                        mean = statistics.mean(vals)
                        n = len(vals)
                        stdev = None
                        if n > 1:
                            stdev = statistics.stdev(vals)
                    else:
                        mean = None
                        n = None
                        stdev = None
                    (compound_id,b_id,a_id,r_id,readout_name,concentration,concentration_units,variant_group_id) = tag.split(":")


                    # denormalize table across readout_id instead of by "average". Uniq by compound_id, assay_id, readout_id
                    compound_tag = ":".join([str(x) for x in (compound_id, batch_id, assay_id, result_type, variant_group_id)])

                    if compound_tag in new_insert_data:
                         new_insert_data[compound_tag].append({readout_name+' '+str(concentration)+' '+concentration_units:mean})
                    else:
                        new_insert_data[compound_tag] = []
                        new_insert_data[compound_tag].append({readout_name+' '+str(concentration)+' '+concentration_units:mean})

    for compound_tag in new_insert_data:
        (compound_id, b_id, a_id, result_type, variant_group_id) = compound_tag.split(":")
        insert_data = {'compound_id': compound_id,
                       'batch_id': b_id,
                       'assay_id': a_id,
                       'result_type': result_type,
                       'variant_group_id': variant_group_id
                       }
        readouts = new_insert_data[compound_tag]
        readout_names = []
        for readout in readouts:
            [(k, v)] = readout.items()
            insert_data[k] = str(v)
            readout_names.append(k)
        try:
            columns = readout_names
            table = 'assay_result_summary_pivot'
            rows = qsm.alter(table, columns)
            # print('Inserting row: '+)


            qsm.insert('assay_result_summary_pivot',insert_data=insert_data)
        except Exception as e:
            print('problem with compound_id: ' + compound_id + 'assay_id: ' + str(a_id))
            logging.error(e)

    # do all the commits at the end to be faster...
    logging.info("manually committing...")
    qsm.cursor.connection.commit()
    c.execute('set foreign_key_checks = ON')

if __name__ == "__main__":
    # assay_name = sys.argv[1]
    assay_names = ['UBE3A NGN2 Neurons qPCR','UBE3A Fibroblast qPCR','Nav1.7 SPH (HighMag.)']
    for assay_name in assay_names:
        summarize_and_pivot(assay_name)

