import struct
import re
import binascii
import array
import sys
import warnings
import datetime
import time
import logging
import math  # for get_list_from_hex()
import os
import glob
import json

import pymysql.cursors


if sys.version_info[0] == 3:
    import urllib.request

    urlopen = urllib.request.urlopen
else:
    import urllib2

    urlopen = urllib2.urlopen

default_config_file = "/mnt/storage/internalData/config/qsmysql_config.json"
default_config_url = "http://ec2-54-84-62-45.compute-1.amazonaws.com/qsmysql_config.json"

if os.name == 'nt':
    default_config_file = "T:\config\qsmysql_config.json"
elif sys.platform == 'darwin':
    default_config_file = "/Volumes/Internal Data/config/qsmysql_config.json"
elif "linux" in sys.platform:
    default_config_file = "/mnt/storage/internalData/config/qsmysql_config.json"


def get_config(config_url=default_config_url, config_file=default_config_file):
    config_string = "{}"
    try:
        config_string = urlopen(config_url).read()
        config_string = config_string.decode()
        logging.info("Got db config data from {}".format(config_url))
    except Exception as e:
        logging.warning("Config URL ({}) failed.  Trying file system location.".format(config_url))
        if not os.path.isfile(config_file):
            logging.warning("Config file {} not found.".format(config_file))
            logging.warning(
                "A schema has been provided, but without a config file it won't be successfuly interpreted, so this isn't likely to work.")
        else:
            with open(config_file, 'r') as f:
                config_string = f.read()
            logging.info(
                "Got db config data from the filesystem; this is OK as a fallback for now, but it's deprecated in favor of http (and won't work from EC2).".format(
                    config_url))
    config = json.loads(config_string)
    return config


def get_credentials(credentials_file=None, credentials_section='client'):
    credentials = {}
    if not os.path.isfile(credentials_file):
        logging.warning("MySQL credentials file {} does not exist.".format(credentials_file))
    else:
        with open(credentials_file) as f:
            current_section = None
            for line in f:
                m = re.match(r'\[(.*)\]', line)
                if m:
                    current_section = m.group(1)
                    continue
                else:
                    # get credentials either from the named section, or if there is no section name
                    if current_section == credentials_section:
                        if "=" in line:
                            key, val = line.rstrip().split('=')
                            if key and val:
                                credentials[key] = val
    return credentials


def get_qsmysql(
        schema=None,
        instance=None,
        config_file=default_config_file,
        config_url=default_config_url,
        credentials_file=None,
        credentials_section='client',
        user=None,
        password=None,
        db=None,
        host=None,
        port=None,
        auto_commit=True):
    """ Get a connected qsmysql instance, using the connection information provided.  Connection info comes in two flavors:
    1. host + db + port (DEPRECATED): use this explicit info to make the connection.
    2. schema + instance (PREFERRED): use these values to look up host, db, & port in global config file.

    If BOTH are provided, use schema/instance to get host/db/port if possible, but use any explicit values provided as fallbacks (e.g. if the schema/instance values are invalid, or the config file is incomplete, or the config file can't be found at all.

    """

    # try to read credentials file in default location (~/.my.cnf)
    if credentials_file is None:
        home = os.path.expanduser('~')
        credentials_file = os.path.join(home, '.my.cnf')
    credentials = get_credentials(credentials_file, credentials_section)
    config = {}
    if schema and instance:
        config = get_config()
        if not schema in config:
            logging.warning("No configuration information for database {}".format(schema))
        elif not instance in config[schema]:
            logging.warning("No configuration information for database {} instance {}".format(schema, instance))
    qsms = QSMySQL()
    qsms.db = config.get(schema, {}).get(instance, {}).get('db', None) or db
    qsms.host = config.get(schema, {}).get(instance, {}).get('host', None) or host
    qsms.port = config.get(schema, {}).get(instance, {}).get('port', None) or port
    # complicated defaulting rules for user and password:
    # 1) if a non-None value is passed in use it.
    # 2) If no value is passed, used config file value
    # 3) if in the end both user and password are None, use user='litminer',password='litminer'
    if user is None:
        qsms_user = credentials.get('user', None)
    else:
        qsms_user = user
    if password is None:
        qsms_password = credentials.get('password', None)
    else:
        qsms_password = password
    if qsms_user is None and qsms_password is None:
        qsms_user = 'litminer'
        qsms_password = 'litminer'
    qsms.user = qsms_user
    qsms.password = qsms_password
    qsms.auto_commit = auto_commit
    # writer
    qsms.connect()
    # reader
    logging.info("Connected {}".format(qsms))
    return qsms


class QSMySQL(object):
    def __init__(self):
        # db connection defaults
        self.db = "optodb_dev1"
        self.host = "brubeck.qstatebio.com"
        self.user = "readonly"
        self.password = "readonly"
        self.port = 3306
        self.testing = False
        self.dbh = None
        self.cursor = None
        self.dict_cursor = None
        self.verbose = False
        self.last_error = None
        self.last_executed = None
        self.last_query = None
        self.auto_commit = True
        self.raise_query_method_errors = False
        self.connect_timeout = 120



        logging.basicConfig(level=logging.INFO, format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')
        # raise data truncated warnings as exceptions so they can be logged
        # warnings.filterwarnings('error', category=MySQLdb.Warning,message='.*data truncated.*')
        # warnings.filterwarnings('error', category=mysql.connector.Warning, message='.*data truncated.*')
        # # Doesn't work bc mysql.connector.Warning is not a subclass of Warning?

    def __str__(self):
        return "{}@{}:{}/{}".format(self.user, self.host, self.port, self.db)


    def connect(self, attempts=1, attempt_interval_seconds=10, use_dict_cursor=False):
        """Connect to the database and obtain a cursor object."""
        attempt_count = 0
        try:
            self.port = int(self.port)
        except ValueError:
            logging.warning("The port doesn't look like an integer but let's try it.")

        if use_dict_cursor:
            requested_cursor_type = pymysql.cursors.DictCursor
        else:
            requested_cursor_type = pymysql.cursors.Cursor
        while attempt_count < attempts:
            try:
                dbh = pymysql.connect(
                    host=self.host,
                    user=self.user,
                    password=self.password,
                    port=self.port,
                    db=self.db,
                    charset='utf8mb4',
                    cursorclass=requested_cursor_type,
                    autocommit=True
                )
                attempt_count = attempts
            except pymysql.OperationalError as e:
                attempt_count += 1
                logging.warning(
                    "MySQL Error on connection attempt {} of {}: {}: {}".format(attempt_count, attempts, e.args[0],
                                                                                e.args[1]))
                if attempt_count >= attempts:
                    raise e
                time.sleep(attempt_interval_seconds)
            except Exception as e:
                logging.error("Database connection unsuccessful.")
                pw = self.password
                if pw is not None:
                    pw = "[Some value other than None, but it's a secret]"

                if self.host is None or self.user is None or self.password is None or self.port is None or self.db is None:
                    logging.error(
                        "It looks like there is a None value for one or more of the following: host ({}); port ({}); database ({}); user ({}); password ({})".format(
                            self.host, self.port, self.db, self.user, pw))
                else:
                    logging.error(
                        "Check the value of your connection parameters: host ({}); port ({}); database ({}); user ({}); password ({})".format(
                            self.host, self.port, self.db, self.user, pw))
                logging.error(
                    "If you're using a credentials file (~/.my.cnf), make sure it's formatted correctly; otherwise, make sure the user and password values you're passing are correct. Similarly, if the host, port, or db values are bad, make sure you are able to access the universal config file, or are passing in valid individual values.")
                raise e
        if dbh:
            # disconnect any existing connection
            self.disconnect()
            self.dbh = dbh
            self.cursor = self.dbh.cursor()
            self.cursor.execute("SET SESSION net_read_timeout = 3000")
            self.cursor.execute("SET SESSION net_write_timeout = 3000")


    def disconnect(self):
        if self.dbh is not None:
            try:
                self.cursor.close()
                self.dbh.close()
            except pymysql.MySQLError:
                logging.warning('Attempt to close an already-closed connection')
        else:
            logging.debug('Attempt to close connection when none exists.')

    def retry_connection(self, instance_type, attempt_count, exception_type, sql, e, attempts,
                         attempt_interval_seconds):
        print('exception_type: ' + exception_type)
        """ Retries self.connect() if different exceptions are encountered """
        if exception_type == 'InterfaceError':
            attempt_count += 1
            logging.warning(
                "Query {}: MySQL Error on try {} of {}:  {}: {}".format(sql[:500], attempt_count,
                                                                        attempts,
                                                                        e.args[0], e.args[1]))
            # if all attempts are exhausted, raise error
            if attempt_count == attempts:
                raise e
            # if error code is that of a dropped connection, try reconnecting before next attempt
            if e.args[0] in (2006, 2013, 2055):
                try:
                    if instance_type == 'w':
                        self.connect()
                    else:
                        self.connect_reader()
                # report if reconnect failed
                except pymysql.OperationalError as e:
                    logging.warning(
                        "Attempted reconnection, but no dice. ({}: {})".format(e.args[0], e.args[1]))
            time.sleep(attempt_interval_seconds)

        if exception_type == 'OperationalError':
            # except mysql.connector.OperationalError as e:
            attempt_count += 1
            logging.warning(
                "Query {}: MySQL Error on try {} of {}:  {}: {}".format(sql[:500], attempt_count,
                                                                        attempts, e.args[0], e.args[1]))
            # if all attempts are exhausted, raise error
            if attempt_count == attempts:
                raise e
            # if error code is that of a dropped connection, try reconnecting before next attempt
            if e.args[0] in (2006, 2013, 2055):
                try:
                    if instance_type == 'w':
                        self.connect()
                    else:
                        self.connect_reader()
                # report if reconnect failed
                except pymysql.OperationalError as e:
                    logging.warning(
                        "Attempted reconnection, but no dice. ({}: {})".format(e.args[0], e.args[1]))
            time.sleep(attempt_interval_seconds)

        if exception_type == 'Warning':
            # if it's just a warning, just warn
            if instance_type == 'w':
                logging.warning(
                    "MySQL Warning ({}:{}) for query {}".format(e.args[0], e.args[1], self.cursor._executed[:500]))
            else:
                logging.warning(
                    "MySQL Warning ({}:{}) for query {}".format(e.args[0], e.args[1],
                                                                self.cursor_reader._executed[:500]))

            # but commit anyway if we're doing that
            if self.auto_commit:
                if instance_type == 'w':
                    self.dbh.commit()
                else:
                    self.dbh_reader.commit()

        if exception_type in ('Error', 'ProgrammingError'):
            # except mysql.connector.Error as e:
            attempt_count += 1
            logging.warning(
                "Query {}: MySQL Error on try {} of {}".format(sql[:500], attempt_count, attempts))
            # if all attempts are exhausted, raise error
            if attempt_count == attempts:
                if self.raise_query_method_errors:
                    raise e
                self.last_executed = self.cursor._executed
                try:
                    self.last_error = "MySQL Error {}: {}".format(e.args[0], e.args[1])
                except IndexError:
                    self.last_error = "Mysql Error {}".format(str(e))
                return
            # if error code is that of a dropped connection, try reconnecting before next attempt
            # if e.args[0] in (2006,2013,2055) or isinstance(e, mysql.connector.InterfaceError):
            try:
                if instance_type == 'w':
                    self.connect()
                else:
                    self.connect_reader()
            # report if reconnect failed
            except pymysql.OperationalError as e:
                logging.warning("Attempted reconnection, but no dice. ({}: {})".format(e.args[0], e.args[1]))
            time.sleep(attempt_interval_seconds)
        return attempt_count

    def alter(self, table, columns):
        if self.cursor is None:
            self.connect()
        c = self.cursor
        new_columns = []
        for column in columns:
            sql = "SHOW COLUMNS FROM assay_result_summary_pivot LIKE '{}'".format(column)
            c.execute(sql)
            if self.auto_commit:
                self.dbh.commit()
            rows = c.fetchall()
            if len(rows) == 0:
                # alter table: add column
                sql = "alter table {} add column `{}` DECIMAL(5,3) DEFAULT NULL".format(table, column)
                c.execute(sql)
                new_columns.append(column)

        return new_columns

    def insert(self, table, insert_data, attempts=10, attempt_interval_seconds=2):
        """Do an insert and return the resulting primary key value(s).

        Keyword arguments:
        table -- the name of the table to insert into
        insert_data  -- a dictionary (for single insert) or a list of dictionaries (for bulk insert) where keys are column names and values are values to be inserted
        returns: the value(s) returned by the mysql function last_insert_id(), assuming the table has an auto_incrementing primary key.
        attempts -- the number of times to attempt the query before giving up in case of deadlocks
        """
        global insertString

        if self.cursor is None:
            self.connect()

        # Handle bulk insert if insert_data is a list of dictionaries
        if isinstance(insert_data, list):
            if len(insert_data) == 0:
                return  # Nothing to insert

            # Assuming all dictionaries have the same keys
            fields = list(insert_data[0].keys())
            placeholders = ", ".join(['%s'] * len(fields))
            sql = f"INSERT INTO `{table}` ({', '.join('`' + field + '`' for field in fields)}) VALUES "

            # Generate multiple placeholders for bulk insert
            all_values = []
            for record in insert_data:
                values = [record[field] for field in fields]
                all_values.extend(values)

            # Append the required number of placeholder sets
            sql += ", ".join([f"({placeholders})"] * len(insert_data))

            if self.verbose:
                logging.info(sql)

            attempt_count = 0
            while attempt_count < attempts:
                try:
                    # Execute the bulk insert SQL with the combined values
                    self.cursor.execute(sql, tuple(all_values))

                    if self.auto_commit:
                        self.dbh.commit()

                    attempt_count = attempts

                    if self.verbose:
                        insertString = str(self.cursor._executed)
                        insertString = insertString[0:200]

                    return None  # For bulk inserts, return None or customize as needed

                except pymysql.InterfaceError as e:
                    attempt_count = self.retry_connection('w', attempt_count, 'InterfaceError', sql, e, attempts,
                                                          attempt_interval_seconds)

                except pymysql.OperationalError as e:
                    attempt_count = self.retry_connection('w', attempt_count, 'OperationalError', sql, e, attempts,
                                                          attempt_interval_seconds)

                except pymysql.Warning as e:
                    attempt_count = self.retry_connection('w', attempt_count, 'Warning', sql, e, attempts,
                                                          attempt_interval_seconds)
                    break

                except pymysql.MySQLError as e:
                    attempt_count = self.retry_connection('w', attempt_count, 'Error', sql, e, attempts,
                                                          attempt_interval_seconds)
                except Exception as e:
                    attempt_count = self.retry_connection('w', attempt_count, 'Error', sql, e, attempts,
                                                          attempt_interval_seconds)

        else:
            # Handle single insert (original functionality)
            sql = "INSERT INTO {}".format(table)
            fields = []
            values = []
            placeholders = []
            for k, v in insert_data.items():
                fields.append('`' + k + '`')
                if self.testing:
                    v = str(v)
                    v = v[0:19]
                values.append(v)
                placeholders.append('%s')
            delimiter = ","
            sql += " (" + delimiter.join(fields) + ")"
            sql += " VALUES (" + delimiter.join(placeholders) + ")"

            if self.verbose:
                logging.info(sql)
            if self.testing:
                logging.info("testing: " + sql)
                return 1
            else:
                attempt_count = 0
                while attempt_count < attempts:
                    try:
                        # Execute the single insert SQL
                        values = [item[0] if isinstance(item, list) and len(item) == 1 else item for item in values]

                        self.cursor.execute(sql, tuple(values))
                        if self.auto_commit:
                            self.dbh.commit()
                        attempt_count = attempts
                        if self.verbose:
                            # global insertString
                            insertString = str(self.cursor._executed)
                            insertString = insertString[0:200]

                        self.cursor.execute("SELECT last_insert_id()")
                        id = self.cursor.fetchone()[0]
                        return id

                    except pymysql.InterfaceError as e:
                        attempt_count = self.retry_connection('w', attempt_count, 'InterfaceError', sql, e, attempts,
                                                              attempt_interval_seconds)

                    except pymysql.OperationalError as e:
                        attempt_count = self.retry_connection('w', attempt_count, 'OperationalError', sql, e, attempts,
                                                              attempt_interval_seconds)

                    except pymysql.Warning as e:
                        attempt_count = self.retry_connection('w', attempt_count, 'Warning', sql, e, attempts,
                                                              attempt_interval_seconds)
                        break

                    except pymysql.MySQLError as e:
                        attempt_count = self.retry_connection('w', attempt_count, 'Error', sql, e, attempts,
                                                              attempt_interval_seconds)
                    except Exception as e:
                        attempt_count = self.retry_connection('w', attempt_count, 'Error', sql, e, attempts,
                                                              attempt_interval_seconds)


    def update(self, table, where_data, update_data, attempts=10, attempt_interval_seconds=2):
        """ Do an 'UPDATE' according to provided parameters

        Keyword arguments:
        table: The table in which the update will take place
        where_data: dictionary where keys are columns and values are values, specifying
        rows to be updated
        update_data: dictionary where keys are rows to be updated, and values are values to be used
        attempts:  number of times to attempt execution before giving up (meant to overcome deadlocks)
        """
        if (self.cursor is None):
            self.connect()
        sql = "update {}".format(table)
        parameters = []
        set_info = []
        for k, v in update_data.items():
            set_info.append(k + " = %s ")
            parameters.append(v)
        where_info = []
        for k, v in where_data.items():
            where_info.append(k + " = %s")
            parameters.append(v)
        sql += " set " + ",".join(set_info) + " where " + " and ".join(where_info)
        attempt_count = 0
        while attempt_count < attempts:
            try:
                self.cursor.execute(sql, parameters)
                if self.auto_commit:
                    self.dbh.commit()
                attempt_count = attempts

            # factor
            except pymysql.InterfaceError as e:
                attempt_count = self.retry_connection('w', attempt_count, 'InterfaceError', sql, e, attempts,
                                                      attempt_interval_seconds)

            # if there is an operational error, report it and go to next attempt cycle (if any)
            except pymysql.OperationalError as e:
                attempt_count = self.retry_connection('w', attempt_count, 'OperationalError', sql, e, attempts,
                                                      attempt_interval_seconds)

            except pymysql.Warning as e:
                attempt_count = self.retry_connection('w', attempt_count, 'Warning', sql, e, attempts,
                                                      attempt_interval_seconds)
                break
            # if some other kind of error, report it
            except pymysql.MySQLError as e:
                attempt_count = self.retry_connection('w', attempt_count, 'Error', sql, e, attempts,
                                                      attempt_interval_seconds)
            except Exception as e:
                attempt_count = self.retry_connection('w', attempt_count, 'Error', sql, e, attempts,
                                                      attempt_interval_seconds)
            # end factor


    def select(self, fields, tables, joins=None, where_data=None, order_data=None, attempts=10,
               attempt_interval_seconds=2):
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
            for k, v in where_data.items():
                where_info.append(k + " = %s")
                parameters.append(v)
            sql += " and ".join(where_info)
        if (order_data):
            order_info = []
            for field, direction in order_data.items():
                order_info.append(field + " " + direction)
            sql += " order by " + ",".join(order_info)
        parameters = tuple(parameters)
        if (self.verbose):
            logging.info(sql)
            logging.info(parameters)

        attempt_count = 0
        while attempt_count < attempts:

            try:
                c.execute(sql, tuple(parameters))
                attempt_count = attempts

            except pymysql.InterfaceError as e:
                attempt_count = self.retry_connection('w', attempt_count, 'InterfaceError', sql, e, attempts,
                                                      attempt_interval_seconds)

            # if there is an operational error, report it and go to next attempt cycle (if any)
            except pymysql.OperationalError as e:
                attempt_count = self.retry_connection('w', attempt_count, 'OperationalError', sql, e, attempts,
                                                      attempt_interval_seconds)

            except pymysql.Warning as e:
                attempt_count = self.retry_connection('w', attempt_count, 'Warning', sql, e, attempts,
                                                      attempt_interval_seconds)
                break
            # if some other kind of error, report it
            except pymysql.MySQLError as e:
                attempt_count = self.retry_connection('w', attempt_count, 'Error', sql, e, attempts,
                                                      attempt_interval_seconds)
            # if some Programming Error, report it
            except pymysql.ProgrammingError as e:
                attempt_count = self.retry_connection('w', attempt_count, 'ProgrammingError', sql, e, attempts,
                                                      attempt_interval_seconds)
            except Exception as e:
                attempt_count = self.retry_connection('w', attempt_count, 'Error', sql, e, attempts,
                                                      attempt_interval_seconds)


        return c.fetchall()


    def get_object_id(self, table, value, must_exist=False, attempts=10, attempt_interval_seconds=2):
        """Return primary key for name=value in table, inserting it if necessary and not must_exist"""
        if self.cursor is None:
            self.connect()
        field = table + "_ID"
        query_string = "select {} from {} where name=%s".format(field, table)
        if (self.verbose):
            logging.info(query_string)

        attempt_count = 0
        while attempt_count < attempts:
            try:
                self.cursor.execute(query_string, (value,))
                object_id = None
                if self.auto_commit:
                    self.dbh.commit()
                self.last_error = None
                self.last_executed = self.cursor._executed
                attempt_count = attempts

            except pymysql.InterfaceError as e:
                attempt_count = self.retry_connection('w', attempt_count, 'InterfaceError', query_string, e, attempts,
                                                      attempt_interval_seconds)

            # if there is an operational error, report it and go to next attempt cycle (if any)
            except pymysql.OperationalError as e:
                attempt_count = self.retry_connection('w', attempt_count, 'OperationalError', query_string, e, attempts,
                                                      attempt_interval_seconds)

            except pymysql.Warning as e:
                attempt_count = self.retry_connection('w', attempt_count, 'Warning', query_string, e, attempts,
                                                      attempt_interval_seconds)
                break
            # if some other kind of error, report it
            except pymysql.MySQLError as e:
                attempt_count = self.retry_connection('w', attempt_count, 'Error', query_string, e, attempts,
                                                      attempt_interval_seconds)
            except Exception as e:
                attempt_count = self.retry_connection('w', attempt_count, 'Error', sql, e, attempts,
                                                      attempt_interval_seconds)

        try:
            object_id = self.cursor.fetchone()[0]
        except:
            if (must_exist):
                raise Exception("No existing value for '{}' in table {}.".format(value, table))
            else:
                data = {'name': value}
                object_id = self.insert(table, data)
        return object_id


    def query(self, query_string, attempts=10, parameters=(), attempt_interval_seconds=2, use_dict_cursor=False,
              instance_type='w'):
        """ Perform arbitrary SQL command on subject database.  Default account ('readonly') cannot do any damage, but
        if using an account with write privileges (e.g. INSERT/DELETE/UPDATE/DROP) care should be taken.
        query_string: query string, which can contain %s values (see parameters)
        attempts: number of times to attempt before giving up
        attempt_interval_seconds: number of seconds to pause between attempts
        parameters: tuple containing values for parameterized query (if not empty, query_string should contain
        len(parameters) %s's where the parameters are supposed to go.  NB: If you are doing a parameterized query
        that contains % wildcard characters, you must double ("%%") the %'s that are not part of a format code.
        If you are not passing parameters, this is not necessary.
        use_dict_cursor: if True, use the dictionary-style cursor rather than the standard cursor which returns
        tuples of values without keys.
        """
        self.last_query = query_string
        self.connect(use_dict_cursor=use_dict_cursor)
        attempt_count = 0
        while attempt_count < attempts:
            try:
                if len(parameters) > 0:
                    self.cursor.execute(query_string, parameters)
                else:
                    self.cursor.execute(query_string)
                    
                if self.auto_commit:
                    self.dbh.commit()
                    
                self.last_error = None
                self.last_executed = self.cursor._executed
                attempt_count = attempts

            except pymysql.InterfaceError as e:
                attempt_count = self.retry_connection(instance_type, attempt_count, 'InterfaceError', query_string, e,
                                                      attempts, attempt_interval_seconds)

            # if there is an operational error, report it and go to next attempt cycle (if any)
            except pymysql.OperationalError as e:
                attempt_count = self.retry_connection(instance_type, attempt_count, 'OperationalError', query_string, e,
                                                      attempts, attempt_interval_seconds)

            except pymysql.Warning as e:
                attempt_count = self.retry_connection(instance_type, attempt_count, 'Warning', query_string, e,
                                                      attempts, attempt_interval_seconds)
                break
            # if some other kind of error, report it
            except pymysql.MySQLError as e:
                attempt_count = self.retry_connection(instance_type, attempt_count, 'Error', query_string, e, attempts,
                                                      attempt_interval_seconds)
            except Exception as e:
                attempt_count = self.retry_connection('w', attempt_count, 'Error', sql, e, attempts,
                                                      attempt_interval_seconds)

        all_rows = self.cursor.fetchall()
        return all_rows


    def get_list_from_hex(self, hex, list_type):
        """ Given a hex value and list_type, convert it (back) to a list
        """
        size = {'f': 4,
                'd': 8,
                'i': 4,
                'l': 8}
        output_list = list(struct.unpack('{}{}'.format(int(len(hex) / size[list_type]), list_type), hex))
        output_list = [int(x) if not math.isnan(x) and x == float(int(x)) else x for x in output_list]
        return output_list

    def get_supplemental_image_directory(self, experiment_id):
        root_dir = "/mnt/storage/internalData/supplemental_image"
        try:
            experiment_id = int(experiment_id)
        except TypeError:
            logging.warning("Can't cast experiment ID as int, returning None")
            return None
        sub = ("000000" + str(experiment_id))[-4:]
        sub = os.path.join(root_dir, sub)
        if not os.path.isdir(sub):
            os.mkdir(sub)
        return os.path.join(sub)

    def get_supplemental_images(self, experiment_id):
        directory = self.get_supplemental_image_directory(experiment_id)
        supplemental_images = []
        glob_string = os.path.join(directory, str(experiment_id)) + "*"
        all_files = glob.glob(glob_string)
        p = re.compile('^(\d+)_(.+)_(\d+)_(\d+).bin$')
        all_files = sorted(all_files)
        for si_file in all_files:
            basename = os.path.basename(si_file)
            m = p.match(basename)
            try:
                (ex_id, image_title, width, height) = m.groups()
            except AttributeError:
                logging.warning(
                    "Supplemental image file {} failed to match expected pattern.  Skipping.".format(si_file))
                continue
            assert int(
                ex_id) == experiment_id, "It's troubling that the parsed experimentId {} doesn't match input {} for supplemental image file  {}".format(
                ex_id, experiment_id, basename)
            with open(si_file, 'rb') as f:
                image = f.read()
            image_data = {'image_title': image_title,
                          'height': height,
                          'width': width,
                          'image': image}
            supplemental_images.append(image_data)
        return supplemental_images

    def get_supplemental_image(self, experiment_id, title):
        directory = self.get_supplemental_image_directory(experiment_id)
        image_data = None
        for file_name in os.listdir(directory):
            stub = "{}_{}".format(str(experiment_id), title)
            if stub in file_name:
                with open(os.path.join(directory, file_name)) as f:
                    image_data = f.read()
        return image_data