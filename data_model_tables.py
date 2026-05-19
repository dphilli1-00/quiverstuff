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


cached_qsm = None

def get_qsm(db_schema,db_instance,auto_commit=True):
    global cached_qsm
    if cached_qsm is not None:
        if cached_qsm.db == db_schema:
            return cached_qsm
    qsm = get_qsmysql(schema=db_schema,instance=db_instance,auto_commit=auto_commit)
    cached_qsm = qsm
    return qsm

def load_table(table_name, table_type, db_schema, db_instance, insert_row, uniq_columns=None):
    """ Load table in database

            Keyword arguments:
            table_name: 'assay_result', 'imaging', ... etc
            table_type: 'dim', 'fact', 'xref', 'bridge'
            uniq_columns: the column(s) that must be unique in order to execute an insert.
                          comma delimited string: 'compound_type_id,property'
            insert_row: dictionary insertion where key is column and value is value
            """
    mapping = {
        "load_table_dim": load_table_dim,
        "load_table_xref": load_table_xref,
        "load_table_fact": load_table_fact,
        "load_table_bridge": load_table_bridge,
    }

    table_load_fxn_name = 'load_table_' + table_type
    table_load_fxn = mapping[table_load_fxn_name]
    # call the function
    id  = table_load_fxn(table_name, db_schema, db_instance, insert_row, uniq_columns)

    return id

def load_table_dim(table_name, db_schema, db_instance, insert_row, uniq_columns):
    """ Load dimension table in database

            Keyword arguments:
            uniq_columns: the column(s) that must be unique in order to execute an insert.
                          comma delimited string: e.g. 'compound_type_id,property'
            insert_row: dictionary insertion where key is column and value is value
            table_name: 'assay_result', 'imaging', ... etc
            """
    qsm = get_qsm(db_schema, db_instance)
    c = qsm.cursor
    field = table_name + "_ID"

    # get values for uniq_columns and make dict
    where_data = {}
    uniq_columns = uniq_columns.split(',')
    for uniq_column in uniq_columns:
        where_data[uniq_column] = insert_row[uniq_column]

    # making tuples out of strings
    field = (field,)
    table_name = (table_name,)
    id = qsm.select(field,table_name,where_data=where_data)

    if id:
        # already exists, update the record
        logging.info("Record in {} already exists. Updating row ...".format(table_name))
        id = id[0]
        # update only columns not in uniq_columns to reduce overhead
        insert_data = {}
        for key,value in insert_row.items():
            if key not in uniq_columns:
                insert_data[key] = value
        if insert_data:
            qsm.update(table_name[0], {field[0]:id}, insert_data)
    else:
        id = qsm.insert(table_name[0],insert_data=insert_row)
    return id

def load_table_xref(table_name, db_schema, db_instance, insert_row, unique_columns=None):
    qsm = get_qsm(db_schema, db_instance)
    id = qsm.insert(table_name, insert_data=insert_row)
    return id

def load_table_fact(table_name, db_schema, db_instance, insert_row, uniq_columns=None):
    """ Load fact table in database

                Keyword arguments:
                table_name: 'assay_result', 'imaging', ... etc
                insert_row: dictionary insertion where key is column and value is value
                uniq_columns: the column(s) that must be unique in order to execute an insert.
                              comma delimited string: e.g. 'compound_type_id,property'
                """
    qsm = get_qsm(db_schema, db_instance)
    c = qsm.cursor
    field = table_name + "_ID"

    # get values for uniq_columns and make dict
    where_data = {}
    uniq_columns = uniq_columns.split(',')
    for uniq_column in uniq_columns:
        where_data[uniq_column] = insert_row[uniq_column]

    # making tuples out of strings
    field = (field,)
    table_name = (table_name,)
    id = qsm.select(field, table_name, where_data=where_data)

    if id:
        # already exists, update the record
        logging.info("Record in {} already exists. Updating row ...".format(table_name))
        id = id[0]
        # update only columns not in uniq_columns to reduce overhead
        insert_data = {}
        for key, value in insert_row.items():
            if key not in uniq_columns:
                insert_data[key] = value
        if insert_data:
            qsm.update(table_name[0], {field[0]: id}, insert_data)
    else:
        id = qsm.insert(table_name[0], insert_data=insert_row)
    return id

def load_table_bridge(table_name, db_schema, db_instance, row, uniq_columns=None):
    qsm = get_qsm(db_schema, db_instance)
    id = qsm.insert(table_name,insert_data = row)
    return id