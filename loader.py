#!/usr/bin/env
from optodb import OptoDB
import os
import MySQLdb
import re
import traceback
import datetime

def get_table_data(cursor,database):
    """As a temporary diagnostic, check row counts of tables to compare
    them before and after running.  As a rule of thumb, reloading data already
    loaded should not increase row counts
    """

    sql = "select table_name from information_schema.tables where table_schema=%s"
    cursor.execute(sql,(database,))
    all_rows = cursor.fetchall()
    table_data = {}
    for row in all_rows:
        (table,) = row
        sql = "select count(*) from {}".format(table)
        cursor.execute(sql)
        row_count = cursor.fetchone()[0]
        table_data[table] = row_count
    print("Collected row counts.")
    print(table_data)
    return table_data

def loadFiles(source_directory,schema,instance,force_reload=False,verbose=False,limit=None,input_file=None,user=None,password=None,config_database=None,config_instance=None):
    """Load .json files according to options:
    source_directory: location of JSON files (currently not recursive).
    database: name of database to load into (host, port, etc. currently relies on defaults in optdob.py
    force_reload: if false, ignore files already in db based on data in experiment.file_name
    verbose: if true, print lots of stuff (query strings, etc).
    limit: for testing, stop after n files (no matter how many files in source_directory
    input_file: name of file containing a list of files to load

    """
    
    odb = OptoDB()
    odb.testing = False
    odb.verbose = verbose
    odb.schema = schema
    odb.instance = instance
    odb.connect()
    cursor = odb.cursor
    skip = {}
    if not force_reload:
        sql = "select file_name from experiment where file_name is not null"
        cursor.execute(sql)
        all_rows = cursor.fetchall()
        for row in all_rows:
            file_name = row[0]
#            print(file_name)
            pat = re.compile(r'.*/([^/]+.qsm)')
            m = pat.match(file_name)
            if (m):
                date_string = re.sub(r'\.qsm$','',m.group(1))
                if date_string:
                    skip[date_string] = True
#    raise Exception(skip)
    if False:
        start_table_data = get_table_data(cursor,database)
    load_count = 0
    
    include  = {}
    if input_file:
        include = {}
        with open(input_file,'r') as f:
            for file_name in f:
                file_name = file_name.rstrip()
                if not file_name:
                    continue
                include[file_name] = True
    loading_start = datetime.datetime.now()
    files_to_load = []
    for file in os.listdir(os.path.join(source_directory)):
        if input_file:
            if not include.get(file,False):
                print("Excluding {}".format(file))
                continue
        pat = re.compile(r'(.*?)(pairwise)?\.json')
        m = pat.match(file)
        if (m):
            date_string = m.group(1)
            if skip.get(date_string,False):
                print("Skipping " + date_string) 
                continue
            if file.endswith(".json"):
                files_to_load.append(file)
    total_files = len(files_to_load)
    print("Loading {} files in {}.".format(str(total_files),source_directory))
    file_count = 0
    for file in files_to_load:
        file_count+=1
        if limit and load_count >= limit:
            print("Stopping at prescribed limit ({}).".format(str(limit)))
            break
        file_start = datetime.datetime.now()
        print('{:%Y-%m-%d %H:%M:%S}'.format(file_start) + " Running " + file + " ({} of {})".format(str(file_count),str(total_files)))
        load_count += 1
        infile = open(os.path.join(source_directory,file))
        json_string = infile.read()
        try:
            odb.load_analysis_json(json_string)
        except:
            traceback.print_exc()
            print("Failed loading: " + file)
            continue
        file_end = datetime.datetime.now()
        total_elapsed = file_end - loading_start
        file_elapsed = file_end - file_start
        per_file = total_elapsed/file_count
        print('{:%Y-%m-%d %H:%M:%S}'.format(datetime.datetime.now()) + " Completed " + file + " Elapsed: {}; this file: {}: per file: {}".format(str(total_elapsed),str(file_elapsed),str(per_file)))
    if False:
        end_table_data = get_table_data(cursor,database)
        table_change = False
        for table,start_row_count in start_table_data.items():
            end_row_count = end_table_data[table]
            if start_row_count != end_row_count:
                table_change = True
                print("Row Count Change: {} was {}, now {}".format(table,start_row_count,end_row_count))
        if not table_change:
            print("No rowcounts were changed.")
    finish_time = datetime.datetime.now()
    total_elapsed = finish_time - loading_start
    print("Finished.  Total run time: {}".format(str(total_elapsed)))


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
  parser.add_argument("--schema",
                      help="db schema",
                      nargs="?",type=str)
  parser.add_argument("--instance",
                      help="db instance",
                      nargs="?",type=str)
  parser.add_argument("--user", 
                      help="db user",
                      default='',
                      nargs="?",type=str)
  parser.add_argument("--password", 
                      help="db password",
                      default='',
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
  parser.add_argument("--configDatabase",
                      help="Config file database name",
                      nargs="?",type=str)
  parser.add_argument("--configInstance",
                      help="Config file instance name (e.g. dev or prod)",
                      nargs="?",type=str)
  return parser.parse_args()

if __name__ == "__main__":
    options = _parseArguments()
    print("Running with options:" + str(options))
    loadFiles(options.sourceDirectory,options.schema,options.instance,options.forceReload,options.verbose,options.limit,options.inputFile,options.user,options.password,options.configDatabase,options.configInstance)
