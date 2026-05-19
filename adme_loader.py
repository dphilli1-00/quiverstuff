#!/usr/bin/env
import os
import MySQLdb
from qsmysql import QSMySQL
from qsmysql import get_qsmysql
import re
import logging
import glob
import csv
import datetime
import json
import statistics
import shutil
from openpyxl import load_workbook
logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')
db_schema = 'assaydb'
db_instance = 'dev'
cached_qsm = None


def get_qsm():
    global cached_qsm
    if cached_qsm is not None:
        return cached_qsm
    print(db_schema)
    qsm = get_qsmysql(schema=db_schema,instance=db_instance)
    cached_qsm = qsm
    return qsm

def summarize():
    qsm = get_qsmysql(schema=db_schema,instance=db_instance)
    c = qsm.cursor
    sql = "select assay_id,dose_response,primary_result_type from assay where assay_class = 'adme'"
    c.execute(sql)
    all_rows = c.fetchall()
    for row in all_rows:
        (assay_id,dr,primary_result_type) = row
        sql = "delete from assay_result_summary where assay_id = %s"
        c.execute(sql,(assay_id,))
        c.connection.commit();
        sql = "select compound_id,batch_id,assay_id,ar.readout_id,result_value,result_value_modifier,result_type from assay_result ar join readout r on r.readout_id = ar.readout_id where compound_id like 'QS%%' and assay_id = %s"
        c.execute(sql,(assay_id,))
        all_results = c.fetchall()
        data = {}
        modifier_data = {}
        for result in all_results:
            (compound_id,batch_id,assay_id,readout_id,value,value_modifier,result_type) = result
            tag = ":".join([str(x) for x in (compound_id,batch_id,assay_id,readout_id)])
            data.setdefault(tag,{}).setdefault(result_type,[]).append(value)
            if value_modifier:
                modifier_data.setdefault(tag,{}).setdefault(result_type,set()).add(value_modifier)
        for tag in data:
            result_types = data[tag].keys()
            if primary_result_type:
                result_types = [primary_result_type]
            for result_type in result_types:
                vals = data[tag].get(result_type,None)
                modifiers = modifier_data.get(tag,{}).get(result_type,None)
                average_modifier = None
                if modifiers:
                    average_modifier = "".join(modifiers)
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
                (compound_id,b_id,a_id,r_id) = tag.split(":")
                insert_data = {'compound_id':compound_id,
                               'batch_id':b_id,
                               'assay_id':a_id,
                               'result_type':result_type,
                               'readout_id':r_id,
                               'average':mean,
                               'average_modifier':average_modifier,
                               'standard_deviation':stdev,
                               'n':n}
                qsm.insert('assay_result_summary',insert_data=insert_data)


def get_result_type(assay_id,readout_id):
    return None
                           


if __name__ == "__main__":
    qsm = get_qsmysql(schema=db_schema,instance=db_instance)
    sql = "delete from assay_result where assay_id in (select assay_id from assay where assay_class='adme')"
    qsm.query(sql)
    for prj in ('UCB','Nav1.7'):
        # TEMP shift some rows one to the right for nav1.7.  Need to 
        # obviate this by working with Amy on format
        shifter = 0
        #if prj == 'Nav1.7':
        #    shifter = 1
        excel_file = "./{}_eADME Data Summary.xlsx".format(prj)
        logging.warning("workbook file is {}".format(excel_file))
        wb = load_workbook(filename=excel_file)
        ws = wb["{} Data".format(prj)]
        logging.warning(ws)
        headers = ws[1]
        logging.warning(headers)
        assert headers[1].value == 'QS_BATCH_ID',"Row 1 Col 1 is not QS_BATCH_ID as expected, it is {}".format(headers[1].value)
        assay_descriptors = ws[2]
        for row in ws.iter_rows(min_row=3):
            corp_id = row[1].value
            if not corp_id:
                logging.warning("Blank corp_id, skipping");
                continue
            compound_id,batch_id = corp_id.split("-")
            if not compound_id:
                raise Exception("{} is not a valid corp ID.".format(corp_id))
            batch_id = int(batch_id)
            assay_date = row[shifter + 2].value
            logging.warning("{} has date {}".format(corp_id,assay_date))
            for j in range(shifter + 3,len(row)):
                result_value = row[j].value
    #            result_value = result_value.replace("%","")
                if not result_value:
                    continue
                m = re.match(r'([>=<]+)\s*(.*)',str(result_value))
                result_value_modifier = None
                if m:
                    result_value_modifier = m.group(1)
                    result_value = float(m.group(2))
                descriptor = assay_descriptors[j].value
                if not descriptor:
                    logging.warning("Blank descriptor for column {}.".format(j))
                    continue
                assay_id,readout_id = descriptor.split("_")
                assay_id = int(assay_id)
                readout_id = int(readout_id)
                result_type = get_result_type(assay_id,readout_id)
                test_occasion_id = "ASSAY_ID_{:05d}".format(assay_id) + "_" + assay_date.strftime('%Y.%m.%d')
                print("A {} R {}".format(assay_id,readout_id))
                insert_data = {'compound_id':compound_id,
                               'batch_id':batch_id,
                               'assay_id':assay_id,
                               'result_type': result_type,
                               'result_value':result_value,
                               'result_value_modifier':result_value_modifier,
                               'test_occasion_id':test_occasion_id,
                               'assay_date':assay_date,
                               'data_file':os.path.basename(excel_file)
                           }
                if readout_id:
                    insert_data['readout_id'] = readout_id
                print(insert_data)
                qsm.insert('assay_result',insert_data=insert_data)
    summarize()

