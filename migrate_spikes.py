#!/usr/bin/env
from optodb import OptoDB
import json
import os
import MySQLdb
import re
import traceback
import datetime
import glob
import logging
import _mysql_exceptions

def process_spikes(database,host='brubeck.qstatebio.com',port=3306,user='litminer',password='litminer'):
    """Load .json files according to options:
    source_directory: location of JSON files (currently not recursive).
    
    """
    odb = OptoDB()
    odb.testing = False
    odb.db = database
    odb.user = user
    odb.password = password
    odb.port = port
    odb.host = host
    odb.connect()
    cursor = odb.cursor
    dict_cursor = odb.qsm.dict_cursor
    sql = "select distinct a.analysis_id from analysis a join source so on so.analysis_id=a.analysis_id join spike2 sp2 on sp2.source_id=so.source_id"
    cursor.execute(sql)
    all_existing = cursor.fetchall()
    spike2 = []
    for row in all_existing:
        (analysis_id,) = row
        spike2.append(analysis_id)
    sql = "select project_id,analysis_id from experiment x join analysis a on x.experiment_id = a.experiment_id"
    cursor.execute(sql)
    all_analyses = cursor.fetchall()
    for row in all_analyses:
        project_id,analysis_id = row
        if analysis_id in spike2:
#            logging.info("Analysis {} loaded previously, skipping...")
            continue
        sql = "select so.source_id,spike_id from source so join spike sp on sp.source_id=so.source_id where analysis_id=%s and project_id=%s"
        cursor.execute(sql,(analysis_id,project_id))
        all_spikes = cursor.fetchall()
        analysis_spike_data = []
        source_spike_data = {}
        spike_count = len(all_spikes)
        for row in all_spikes:
            (source_id,spike_id,) = row
            sql = "select * from spike where spike_id = %s"
            dict_cursor.execute(sql,(spike_id,))
            # get the spike data in SPIKE
            spike_data = dict_cursor.fetchone()
            # now additional data from SPIKE_PROPERTY
            sql = "select spt.name,sp.value,sp.ind,sp.time,sp.trace_value,sp.units,spt.simple from spike_property sp join spike_property_type spt on sp.spike_property_type_id=spt.spike_property_type_id where spike_id = %s"
            dict_cursor.execute(sql,(spike_id,))
            all_properties = dict_cursor.fetchall()
            for properties in all_properties:
                name = properties['name']
                simple = properties['simple']
                simple_fields = ['value','units']
                complex_fields = ['ind','time','trace_value']
                for field in simple_fields:
                    field_name = name + "_" + field
                    spike_data[field_name] = properties[field]
                if not simple:
                    for field in complex_fields:
                        field_name = name + "_" + field
                        spike_data[field_name] = properties[field]
            analysis_spike_data.append(spike_data)
            source_spike_data.setdefault(source_id,[]).append(spike_data)
        logging.info("Doing insert for analysis {} ({} spikes)".format(analysis_id,spike_count))
        if (len(analysis_spike_data) > 0):
            try:
                odb.qsm.multi_insert('spike2',analysis_spike_data)
            except _mysql_exceptions.OperationalError:
                logging.warning("Analysis insert failed, try per-source insert:")
                source_total = len(source_spike_data)
                source_count = 1
                for source_id,data in source_spike_data:
                    logging.info("Trying insert for source {} ({} of {})".format(source_id,source_count,source_total))
                    try:
                        odb.qsm.multi_insert('spike2',source_spike_data[source_id])
                    except:
                        logging.error("Insert failed for analysis {} source {}".format(analysis_id,source_id))
                        continue
                    source_count += 1
                    
                

def _parseArguments():

  """
  Parse command-line arguments to client program
  """
  import argparse
  parser = argparse.ArgumentParser(description=
    """Load files from specified location""",
  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  parser.add_argument("--database", "-d",
                      help="destination db name",
                      nargs="?",type=str)
  parser.add_argument("--host", 
                      help="db host",default="brubeck.qstatebio.com",
                      nargs="?",type=str)
  parser.add_argument("--port", 
                      help="db port",
                      default=3306,
                      nargs="?",type=int)
  parser.add_argument("--user", 
                      help="db user",
                      default='litminer',
                      nargs="?",type=str)
  parser.add_argument("--password", 
                      help="db password",
                      default='litminer',
                      nargs="?",type=str)
  return parser.parse_args()

if __name__ == "__main__":
    options = _parseArguments()
    process_spikes(database=options.database)
