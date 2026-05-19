import MySQLdb
import struct
import re
import binascii
import array
import sys
import warnings
import datetime
import time
import _mysql_exceptions
import logging
import math # for get_list_from_hex()

class QSMySQL(object):

    def __init__(self):
        # db connection defaults
        self.db = "optodb_dev"
        self.host = "brubeck.qstatebio.com"
        self.user = "readonly"
        self.password = "readonly"
        self.port = 3306
        self.testing = False
        self.dbh = None
        self.cursor = None
        self.verbose = False
        self.last_error = None
        self.last_executed = None
        self.last_query = None
        self.auto_commit = True
        self.raise_query_method_errors = False
        logging.basicConfig(level=logging.INFO,format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')

    def connect(self):
        """Connect to the database and obtain a cursor object."""
        self.dbh = MySQLdb.connect(host=self.host,user=self.user,passwd=self.password,port=self.port,db=self.db)
        self.cursor = self.dbh.cursor()
        self.dict_cursor = self.dbh.cursor(MySQLdb.cursors.DictCursor)

    def insert(self,table,insert_data,attempts=10):
        """Do an insert and return the resulting primary key value.
        
        Keyword arguments:
        table -- the name of the table to insert into
        insert_data  -- a dictionary where keys are column names and values are values to be inserted therein
        returns: the value returned by the mysql function last_insert_id(), the underlying assumption being
        that the table in question has an auto_incrementing primary key (by convention named "tablename_id")
        which, by convention, it does.
        attempts -- the number of times to attempt the query before giving up in case of deadlocks
        """

        if self.cursor is None:
            self.connect()
        c = self.cursor;
        sql = "insert into {}".format(table)
        fields = []
        values = []
        placeholders = []
        for k,v in insert_data.items():
            fields.append(k)
            if (self.testing):
                v = str(v)
                v = v[0:19]
            values.append(v)
            placeholders.append('%s')
        delimiter = ","
        sql += " " + "(" + delimiter.join(fields) + ")"
        sql += " values (" + delimiter.join(placeholders) + ")"
        if (self.verbose):
            print(sql)
        if (self.testing):
            print("testing: " + sql)
            return 1
        else:
            attempt_count = 0
            while attempt_count < attempts:
                try:
                    c.execute(sql,tuple(values))
                    if self.auto_commit:
                        c.connection.commit()
                    attempt_count = attempts
                    if (self.verbose):
                        global insertString
                        insertString = str(c._last_executed)
                        insertString = insertString[0:200]
                        print("Executed: " + insertString)
                except _mysql_exceptions.OperationalError as e:
                    attempt_count+=1
                    print("Query {}: MySQL Error on try {} of {}:  {}: {}".format(sql,attempt_count,attempts,e.args[0], e.args[1]))
                    if attempt_count == attempts:
                        raise e
                    time.sleep(2)
                except:
                    raise

            c.execute("select last_insert_id()")
            return c.fetchone()[0]

    def update(self,table,where_data,update_data,attempts = 10):
        """ Do an 'UPDATE' according to provided parameters

        Keyword arguments:
        table: The table in which the update will take place
        where_data: dictionary where keys are columns and values are values, specifying
        rows to be updated
        update_data: dictionary where keys are rows to be updated, and values are values to be used
        attempts:  number of times to attemp execution before giving up (meant to overcome deadlocks)
        """
        if (self.cursor is None):
            self.connect
        c = self.cursor
        sql = "update {}".format(table)
        parameters = []
        set_info = []
        for k,v in update_data.items():
            set_info.append(k + " = %s ")
            parameters.append(v)
        where_info = []
        for k,v in where_data.items():
           where_info.append(k + " = %s")
           parameters.append(v)
        sql += " set " + ",".join(set_info) + " where " + " and ".join(where_info)
        attempt_count = 0
        while attempt_count < attempts:
            try:
                c.execute(sql,parameters)
                if self.auto_commit:
                    c.connection.commit()
                attempt_count = attempts
            except _mysql_exceptions.OperationalError as e:
                attempt_count+=1
                print("Query {}: MySQL Error on try {} of {}:  {}: {}".format(sql,attempt_count,attempts,e.args[0], e.args[1]))
                if attempt_count == attempts:
                    raise e
                time.sleep(2)

    def select(self,fields,tables,joins=None,where_data=None,order_data=None):
        """ Not-super-useful method to do a SELECT query.  In many cases it will not be
            worth the trouble, and constructing the query by hand will be easier.  But, it 
            seemed like there should be one.

        Keyword arguments:
        fields: list of fields to be returned
        tables: list of tables to be queried
        joins: list of join statements which will be used in the query.  Note: these
        will not be parameterized, so there is no protection provided against SQL injection
        where_data: dictionary where keys are columns and values are values, specifying
        rows to be returned
        order_data: dictionary where keys are columns and values are direction (ASC/DESC) of sort
        """
        if (self.cursor is None):
            self.connect()
        c = self.cursor
        parameters = []
        sql = "select " + ",".join(fields) + " from " + ",".join(tables) 
        if (where_data):
            sql += " where "
            where_info = []
            if (joins):
                for join in joins:
                    where_info.append(join)
            for k,v in where_data.items():
                where_info.append(k +  " = %s")
                parameters.append(v)
            sql += " and ".join(where_info)
        if (order_data):
           order_info = []
           for field,direction in order_data.items():
               order_info.append(field + " " + direction)
           sql += " order by " + ",".join(order_info)
        parameters = tuple(parameters)
        if (self.verbose):
            print(sql)
            print(parameters)
        c.execute(sql,tuple(parameters))
        return c.fetchall()


    def get_object_id(self,table,value,must_exist=False):
        """Return primary key for name=value in table, inserting it if necessary and not must_exist"""
        if self.cursor is None:
            self.connect()
        field = table + "_ID"
        sql = "select {} from {} where name=%s".format(field,table)
        if (self.verbose):
            print(sql)
        self.cursor.execute(sql,(value,))
        object_id = None
        try:
            object_id = self.cursor.fetchone()[0]
        except:
            if (must_exist):
                raise Exception("No existing value for '{}' in table {}.".format(value,table))
            else:
                data = {'name':value}
                object_id = self.insert(table,data)
        return object_id
    
    def query(self,query_string,attempts = 10,parameters=()):
        """ Perform arbitrary SQL command on subject database.  Default account ('readonly') cannot do any damage, but
        if using an account with write privileges (e.g. INSERT/DELETE/UPDATE/DROP) care should be taken.
        query_string: query string, which can contain %s values (see parameters)
        parameters: tuple containing values for parameterized query (if not empty, query_string should contain 
        len(parameters) %s's where the parameters are supposed to go.  NB: If you are doing a parameterized query
        that contains % wildcard characters, you must double ("%%") the %'s that are not part of a format code.
        If you are not passing parameters, this is not necessary.
        """
        self.last_query = query_string
        if self.cursor is None:
            self.connect()
        c = self.cursor
        attempt_count = 0
        while attempt_count < attempts:
            try:
                if len(parameters) > 0:
                    c.execute(query_string,parameters)
                else:
                    c.execute(query_string)
                if self.auto_commit:
                    c.connection.commit()
                self.last_error = None
                self.last_executed = c._last_executed
                attempt_count = attempts
            except _mysql_exceptions.OperationalError as e:
                attempt_count+=1
                logging.warning("Query {}: MySQL Error on try {} of {}:  {}: {}".format(query_string,attempt_count,attempts,e.args[0], e.args[1]))
                if attempt_count == attempts:
                    raise e             
                time.sleep(2)
            except MySQLdb.Error as e:
                if self.raise_query_method_errors:
                    raise e
                self.last_executed = c._last_executed
                try:
                    self.last_error = "MySQL Error {}: {}".format(e.args[0],e.args[1])
                except IndexError:
                    self.last_error = "Mysql Error {}".format(str(e))
                return
        all_rows = c.fetchall()
        return all_rows
        
    def get_list_from_hex(self,hex,list_type):
        """ Given a hex value and list_type, convert it (back) to a list
        """
        size = {'f':4,
                'd':8,
                'i':4,
                'l':8}
        output_list = list(struct.unpack('{}{}'.format(int(len(hex)/size[list_type]),list_type),hex))
        output_list = [int(x) if not math.isnan(x) and x == float(int(x)) else x for x in output_list]
        return output_list
