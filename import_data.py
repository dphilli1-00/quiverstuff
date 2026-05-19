#!/usr/bin/env
import os
import re
import datetime
import logging
import sys
import pandas as pd
import numpy as np
import sqlite3
from sqlite3 import Error

logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')
logging.basicConfig(level=logging.ERROR,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')

def get_dataframe(source_filepath):
    """ Get list of dataframe representations for .csv file """
    if re.match(r'^.*.csv$', source_filepath): # make sure its a csv file
        try:
            df = pd.read_csv(source_filepath)
        except:
            raise Exception("Problem converting file to dataframe: {}".format(file))

        return df
    else:
        raise Exception("No .csv files to be processed") # don't continue if not a good file

def audit_file(df, dest_db, dest_db_table):
    """ Minumum number of checks to allow file to proceed to cleansing, validation and processing """
    # Check that file has the columns required by the destination table to prevent things from breaking
    conn = sqlite3.connect(dest_db)
    cur = conn.cursor()
    cur.execute("SELECT name FROM PRAGMA_TABLE_INFO('{}');".format(dest_db_table))
    rows = cur.fetchall()
    conn.close()

    table_columns = [item for t in rows for item in t]
    file_columns = df.columns

    # does the file have *at least* the same columns as the table is expecting?
    if (all(x in table_columns for x in file_columns)):
        print('Columns required check passed.')
    else:
        raise Exception("File does not have required columns to load into this table.")
    return True

def import_raw_main(source_file, dest_db, dest_db_table):
    """ Import raw files into the "import" database. There are a few high-level checks but this is the raw form repo
        Inputs:
            source_file = name of the source file. This is very crude--the file is expected to be in the root dir
            dest_db = import database name, e.g. "import.db"
            dest_db_table = import table name
        Output: Loads data into "import" database
    """
    # location of project-named subdirectories contain downloaded files ready for loading.
    root_dir = os.getcwd()
    source_filepath = os.path.join(root_dir,source_file) # full path for source
    dest_db_path = os.path.join(root_dir,dest_db)

    df = get_dataframe(source_filepath) # get dataframe representation for the raw import file

    audit_passed = audit_file(df,dest_db_path,dest_db_table) # preliminary step to ensure a minimum requirement for processing
    if audit_passed:
        # load the import table
        conn = sqlite3.connect(dest_db_path)
        df.to_sql(dest_db_table, conn, if_exists='append', index=False)
        conn.close()


if __name__ == "__main__":
    """ sys.argv[1] = source_file
        sys.argv[2] = dest_db
        sys.argv[3] = dest_db_table
        Sample calls:
          import_raw_main('CollectionsData.csv', 'import.db','collections')
          import_raw_main('PhenotypeData.csv', 'import.db','phenotype')         
    """
    if len(sys.argv) == 3:
        print('Begin raw data import ...')
        import_raw_main(sys.argv[1], sys.argv[2], sys.argv[3])
        print('Raw data import complete')
    else:
        logging.error("Too many or too few input arguments to unpack")