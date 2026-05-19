import json
import struct
import re
import binascii
import array
import sys
import warnings
import datetime
import math
from qsmysql import QSMySQL
from qsmysql import get_qsmysql
from supplemental_image import SupplementalImage
import pytz
import boto3
import botocore
import os
import ntpath
import time
import hashlib
import traceback
import logging
import subprocess
import gzip
import time
import data_processing as dp

def split_path(path):
    all_parts = []
    while True:
        parts = os.path.split(path)
        if parts[0] == path:
            all_parts.insert(0, parts[0])
            break
        elif parts[1] == path:
            all_parts.insert(0, parts[1])
            break
        else:
            path = parts[0]
            all_parts.insert(0, parts[1])
    return all_parts

def get_supplemental_image_directory(experiment_id):
    root_dir = "/home/ec2-user/supplemental_image"
    sub_dir = ("000000000" + str(experiment_id))[-4:]
    return sub_dir

def ucb_first(name):
    if name == '2017_UCB':
        return -1
    else:
        return 1

def remove_unpaired(input):
    """If a file is pairwise, remove any corresponding non-pairwise file from the dict so it will not be loaded
    """
    p = re.compile('(.*)pairwise(\.json)$')
    for key,val in input.copy().items():
        if "pairwise" in key:
            unpaired = "".join(key.split("pairwise"))
            try:
                del(input[unpaired])
            except KeyError:
                pass
    return input

def get_md5(fname):
    """ Calculate and return an md5 checksum
    """
    hash_md5 = hashlib.md5()
    with open(fname, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def parse_list(input_list, list_type):
    """Convert an list of lists of length 1 to a simple list of scalars

    Keyword arguments:
    input_list: the list to be processed
    list_type: a string indicating the datatype of the input values, where valid values are:
       'f' (float)
       'd' (double)
       'i' (int)
       'l' (long int)

    In some instances, the JSON contains lists of lists of length 1 when a list of scalars is expected.
    - If the input list is None, return an empty list
    - If it is actually a dict, with a key _ArrayData_', that also means
    no items so return an empty list
    - If it is a scalar, then make it a list of that single scalar.

    - If the input list is a list of arrays, concatenate them into a list of scalars
    - After any conversion, try to convert '_NaN_' values into float or int nan values (which
      will be converted to null when inserted into the database

      list_type is necessary because as far as I can tell you have to cast NaN to a particular type, and
      you can't have an nan in an array of integers, so this may need further thought

    Returns: the converted list
    """
    output_list = []
    if input_list is None:
        return output_list
    elif isinstance(input_list, (float, int, str)):
        output_list = [input_list]
    elif isinstance(input_list, dict) and ('_ArrayData_' in input_list):
        return output_list
    elif (len(input_list) > 0 and isinstance(input_list[0], list)):
        for sub_list in input_list:
            output_list += sub_list
    else:
        output_list = input_list

    for index, val in enumerate(output_list):
        if (list_type == 'f' or list_type == 'd'):
            if (val == '_NaN_'):
                output_list[index] = 'nan'
            output_list[index] = float(output_list[index])
        elif (list_type == 'i' or list_type == 'l'):
            if (val == '_NaN_'):
                output_list[index] = int(output_list[index])
    return output_list

def get_hex_from_list(input_list, list_type):
    """Convert an array of list_type to a hex string for insertion as a blob
    """
    # if len(input_list) > 0:
    #     a = array.array(list_type, input_list)
    #     result = a.tobytes()
    # else:
    #     result = None
    a = array.array(list_type, input_list)
    result = a.tobytes()
    return result

def get_list_from_hex(hex,list_type):
    """ Given a hex value and list_type, convert it (back) to a list
    """
    size = {'f':4,
            'd':8,
            'i':4,
            'l':8}
    output_list = list(struct.unpack('{}{}'.format(int(len(hex)/size[list_type]),list_type),hex))
    output_list = [int(x) if not math.isnan(x) and x == float(int(x)) else x for x in output_list]
    return output_list

def un_k_value(input_string):
    """get rid of K's in numeric values, multiplying numeric portion by 1000
    """

    if input_string is None:
        return None
    pat = re.compile(r'([\d\.]+)([kK]?)$')
    m = pat.match(input_string)
    if (m):
        num = m.group(1)
        k = m.group(2)
        if (k):
            num = float(num) * 1000
    else:
        print("WARNING: Failed to match K value ({}).".format(input_string))
        num = input_string
    return num

def get_concentration_from_drug(drug_string):
    """Take a drug string and try to derive concentration information
    """
    if (drug_string is None):
        return None,None
    pat = re.compile(r'(.*?)(_(\d+(uM|mM|X|%)))?$')
    m = pat.match(drug_string)
    if (m):
        drug = m.group(1)
        conc = m.group(3)
    else:
        print(drug_string)
        print("WARNING: failed to match drug string and obtain concentration for {}".format(drug_string))
        drug = drug_string
        con = None
    return drug,conc

def get_concentration_units(concentration_string):
    """Take a concentration string and try to derive concentration and units
    """
    if not isinstance(concentration_string,str):
        return concentration_string,None
    if (concentration_string is None):
        return None,None
    pat = re.compile(r'(\s*[\d\.]+)\s*(.*)')
    m = pat.match(concentration_string)
    if (m):
        conc = m.group(1)
        units = m.group(2)
    else:
        print(concentration_string)
        print("WARNING: failed to match concentration string and obtain units for {}".format(concentration_string))
        conc = concentration_string
        units = None
    return conc,units

def invalid_type(value,data_type_name,parameter_type_name):
    """Test whether provided string can be converted to specified type.  This is a bit dicey as the relevant
    type is the corresponding MySQL type, but give it a go...
    """
    if not isinstance(value,str):
        raise ValueError("Input experiment parameter value should be of type str. It isn't for parameter_type {} value {}".format(parameter_type_name,value))
    if data_type_name == 'int':
        try:
            integer_value = int(value)
            return False
        except ValueError:
            return True
    elif data_type_name =='float' or data_type_name =='double':
        try:
            float_value = float(value)
            return False
        except ValueError:
            return True
    elif data_type_name == 'string':
        # all strings are...strings.
        return False
    elif data_type_name == 'boolean':
        try:
            integer_value = int(value)
            return value in (1,0)
        except ValueError:
            return True
    elif data_type_name == 'datetime':
         try:
             datetime_value = datetime.datetime.strptime(value, '%Y-%m-%d %H:%M:%S.%f')
             return False
         except ValueError:
             try:
                 datetime_value = datetime.datetime.strptime(value, '%Y-%m-%d %H:%M:%S')
                 return False
             except ValueError:
                 return True
    else:
        raise ValueError('Invalid experiment parameter data type {} for parameter type {}, value {}'.format(data_type_name,parameter_type_name,value))


def prepare_numeric(num):
    """For numeric values about to be inserted, convert empty string or _NaN_ to None.
    """
    for k,v in num.items():
        if (v == '_NaN_' or v == ''):
            num[k] = None

def standardize_spike_info(input):
    """Coerce spike data, which comes in a few forms, to a consistent array structure
    """
    output = {}
    times = input.get('times',{})
    if (isinstance(times,dict) and ('_ArrayData_' in times)):
        for key,val in input.items():
            output[key] = []
    elif (not (isinstance(times,list)) or (isinstance(times,dict))):
        for parameter_type,parameter_info in input.items():
            if (isinstance(input[parameter_type],dict)):
                if (not parameter_type in output):
                    output[parameter_type] = {}
                for result_type,result_value in input[parameter_type].items():
                    output[parameter_type][result_type] = [input[parameter_type][result_type]]
            else:
                output[parameter_type] = [input[parameter_type]]
    else:
        output = input
    return output
