#!/usr/bin/env
from optodb import OptoDB
import os
import MySQLdb
import re
import traceback
import datetime

def process_experiments(database,host='brubeck.qstatebio.local',port=3306,user='litminer',password='litminer'):
    qsm = MySQLdb()
    qsm.db = database
    qsm.user = user
    qsm.password = password
    qsm.port = port
    qsm.host = host
    qsm.connect()
    cursor = qsm.cursor
    dict_cursor = qsm.dict_cursor
    sql = "select experiment_id,project_id from experiment x order by experiment_id"
    cursor.execute(sql)
    all_rows = cursor.fetchall()
    for row in all_rows:
        experiment_id,project_id = row
        sql = "select spike_id,so.source_id,spike_number,peak_index,start_index,end_index,peak_time,spike_waveform,first,evoked,stimulus_event_id,epoch_id from spike sp, analysis a, source so where a.experiment_id= %s and a.analysis_id=so.analysis_id and so.source_id=sp.source_id order by spike_id"
        dict_cursor.execute(sql,(experiment_id,))
        all_spikes = dict_cursor.fetchall()
        for spike in all_spikes:
            spike['project_id'] = project_id
            qsm.insert('spike_1',spike)
            raise Exception

def _parseArguments():
  """
  Parse command-line arguments to client program
  """
  import argparse
  parser = argparse.ArgumentParser(description=
    """Load files from specified location""",
  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  parser.add_argument("sourceDirectory",
                      help="location of .json files to load",
                      nargs="?", default="", type=str)
  parser.add_argument("--database", "-d",
                      help="destination db name",
                      nargs="?",type=str)
  parser.add_argument("--host", 
                      help="db host",default="brubeck.qstatebio.local",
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
  parser.add_argument("--limit", "-l",
                      help="stop after n files (for testing)",
                      nargs="?",type=int)
  parser.add_argument("--inputFile", "-i",
                      help="load only named file (for testing)",
                      nargs="?",type=str)
  parser.add_argument("--verbose", "-v",
                      help="verbose loading",
                      action='store_true')
  parser.add_argument("--forceReload", '-f',
                      help="Reload files already loaded",
                      action='store_true')
  return parser.parse_args()

if __name__ == "__main__":
    options = _parseArguments()
    print("Running with options:" + str(options))
    loadFiles(options.sourceDirectory,options.database,options.host,options.port,options.forceReload,options.verbose,options.limit,options.inputFile,options.user,options.password)
