#!/usr/bin/env
import os
import logging
import datetime
import time
import pandas as pd
import numpy as np

class data_clean:
    """ Class for cleaning data. contains methods for all sorts of data cleansing.
    """
    def __init__(self,dataframe,cursor=None):
        self.df = dataframe
        # self.column = column
        self.cursor = cursor
        logging.basicConfig(level=logging.INFO, format='%(process)s    %(asctime)s    %(levelname)s    %(message)s')

    # private methods used within the class. This is private because we don't want it called by anyone doing a config
    def __pad_center(self,s,target_length,pad_char,string_pattern):
        """ Pad with characters.
         pad_char = the padding character, usually a "0" in our case
         target_length: final length of string.
         string_pattern is the expected front of string like 'ISO-'
        """
        pad_chars = pad_char * (target_length - len(s))
        if string_pattern:
            the_rest = list(s.replace(string_pattern, ''))
            first = string_pattern
        else:
            first, *the_rest = list(s)
        return '{}{}{}'.format(first, pad_chars, ''.join(the_rest))

    # public methods accessed by caller (the actual cleaning processes)
    # def clean_pad_single_zero(self,column):
    #     """ pad 0 to batch_number if 1 char long """
    #     self.df[column] = self.df[column].apply(str)
    #     self.df[column] = self.df[column].apply(lambda x: '{0:0>2}'.format(x))

    def clean_pad_with_chars(self,column,target_length,pad_char,string_pattern=None):
        """ A fancy pad method. It can pad with a string and other pad characters.
         pad_char = the padding character, usually a "0" in our case
         target_length: final length of string.
         string_pattern is the expected front of string like 'ISO-'
        """
        self.df[column] = self.df[column].apply(lambda x: self.__pad_center(x,target_length,pad_char,string_pattern))

    def clean_remove_spaces(selfcolumn,):
        """ remove empty spaces for entire column """
        self.df[column] = self.df[column].astype(str).str.replace(' ', '') # casting empty cell as string = NaN

    def clean_leading_trailing_whitespace(selfcolumn,):
        """ remove leading and trailing whitespace """
        self.df[column].str.strip()

    def clean_replace_substring(self,column,substring_list,replacement_string):
        """ replace a substring (or really the whole string too if you like) """
        for substring in substring_list:
            self.df.loc[df[column] == substring, column] = replacement_string

    def clean_lowercase_string(self,column):
        """ lowercase that bad boy """
        self.df[column] = self.df[column].str.lower()

    def clean_uppercase_string(self,column):
        """ uppercase that bad girl """
        self.df[column] = self.df[column].str.upper()

